"""env.py — Gymnasium wrapper around the provided env_simulation singleton.

Training only. agent.py never imports this.

What the simulator does not do and this file does:
  - episodes: there is no `done`; we decide terminated / truncated here
  - diversity: Simulator(seed=42) + default_rng(0) make every episode
    identical, so map choice, start pose, friction, LiDAR noise, dead rays,
    action latency and a steering bias are all drawn per episode here
  - reward: see reward.py

Everything the network sees goes through features.build_obs, and every
physical command goes through features.postprocess_action. No local
preprocessing, ever — that is how train/serve drift starts.
"""
import math
import os
import sys

import gymnasium as gym
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SIM_DIR = os.path.join(_HERE, "simulation")
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)
# simulation/gym/ (the f110 engine folder) would otherwise be picked up as an
# empty namespace package named `gym`, and SB3's save() reads gym.__version__
sys.modules.setdefault("gym", None)

import env_simulation as S  # noqa: E402
import features as F  # noqa: E402
import reward as R  # noqa: E402

# Maps that are never used for training. Keep this list stable.
VALIDATION_MAPS = ("Budapest", "Sochi", "Zandvoort")
# "Mexico City" duplicates MexicoCity. IMS is unusable: at the centerline seam
# progress flips 1.0/0.0 for ~80 steps after a lap, so every car (even the
# scripted pure-pursuit) is declared DNF right after its lap.
_ALL_MAPS = tuple(m for m in S.get_available_maps() if m not in ("Mexico City", "IMS"))
TRAIN_MAPS = tuple(m for m in _ALL_MAPS if m not in VALIDATION_MAPS)

_DEFAULT_RANDOM = {
    "start": True,            # random waypoint + lateral / heading jitter
    "mu": (0.55, 1.0),        # friction range; None -> keep 1.0
    "lidar_noise": (0.001, 0.05),
    "dead_rays": (0, 5),      # number of rays stuck at min or max
    "latency_p": 0.05,        # probability of repeating last command on a step
    "steer_bias": 0.02,       # rad, constant per episode, uniform +-
    "spin_p": 0.0,            # probability of starting sideways (recovery curriculum)
}


class RaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, maps=("example",), laps=1, max_steps=3000,
                 randomize=None, reward_version="v1", num_cars=1,
                 opponent_policy=None, seed=None, map_hold=8,
                 opponent_pool=None, num_cars_probs=None):
        super().__init__()
        self.maps = tuple(maps)
        # Part 3: per-episode opponents from a pool, and a random car count.
        # num_cars is re-drawn together with the map (a Simulator rebuild costs
        # the same 200 ms distance-field as a map switch).
        self.opponent_pool = opponent_pool
        self.num_cars_probs = num_cars_probs      # e.g. {1: .2, 2: .3, 3: .2, 4: .3}
        self._opps = []
        # a map switch rebuilds the LiDAR distance field (~200 ms) and stalls
        # every lock-stepped worker; keep a circuit for map_hold episodes
        self.map_hold = int(map_hold)
        self._episodes_on_map = 0
        self.laps = int(laps)
        self.max_steps = int(max_steps)
        self.num_cars = int(num_cars)
        self.opponent_policy = opponent_policy
        self.w = R.WEIGHTS[reward_version]
        self.reward_version = reward_version

        self.rnd = dict(_DEFAULT_RANDOM)
        if randomize is False:
            self.rnd = {"start": False, "mu": None, "lidar_noise": None,
                        "dead_rays": (0, 0), "latency_p": 0.0, "steer_bias": 0.0, "spin_p": 0.0}
        elif isinstance(randomize, dict):
            self.rnd.update(randomize)

        self.observation_space = gym.spaces.Box(-1.0, 1.0, (F.OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        self._rng = np.random.default_rng(seed)
        self._default_pose = {}      # map -> (sx, sy, stheta) as shipped
        self._track_len = 1.0
        self._map = None
        self._steps = 0
        self._prev_raw = np.zeros(2, dtype=np.float32)
        self._prev_cmd = (0.0, 0.0)
        self._last_vec = np.zeros(F.OBS_DIM, dtype=np.float32)
        self._dead_idx = np.zeros(0, dtype=int)
        self._dead_val = np.zeros(0, dtype=np.float32)
        self._steer_bias = 0.0
        self._ep = {}

    # ------------------------------------------------------------------
    def _load_map(self, name):
        S.set_map(name)
        if name not in self._default_pose:
            self._default_pose[name] = (S._MAP_SX, S._MAP_SY, S._MAP_STHETA)
        self._map = name

    def _pick_start_pose(self):
        sx, sy, sth = self._default_pose[self._map]
        if not self.rnd["start"]:
            return sx, sy, sth
        sim = S._get_sim()
        w = sim._waypoints
        k = int(self._rng.integers(0, len(w) - 1))
        dx, dy = w[k + 1] - w[k]
        th = math.atan2(dy, dx) + self._rng.uniform(-0.1, 0.1)
        lat = self._rng.uniform(-0.25, 0.25)
        if self._rng.random() < self.rnd.get("spin_p", 0.0):
            # sideways start: the car has to learn the two-step unwinding move
            th += float(self._rng.choice([-1, 1])) * self._rng.uniform(0.6, 1.3)
            lat = self._rng.uniform(-0.15, 0.15)
        x = float(w[k, 0]) - lat * math.sin(th)
        y = float(w[k, 1]) + lat * math.cos(th)
        return x, y, th

    def _apply_randomization(self):
        r = self.rnd
        mu = 1.0
        if r["mu"] is not None:
            mu = float(self._rng.uniform(*r["mu"]))
        S._FRICTION_HI = mu                     # read by _Sim.reset -> update_params
        noise = S._LIDAR_NOISE
        if r["lidar_noise"] is not None:
            noise = float(self._rng.uniform(*r["lidar_noise"]))
        S._LIDAR_NOISE = noise                  # read by _Sim.simulation_step
        n_dead = int(self._rng.integers(r["dead_rays"][0], r["dead_rays"][1] + 1))
        self._dead_idx = self._rng.choice(F.N_RAYS, size=n_dead, replace=False)
        self._dead_val = self._rng.choice([F.LIDAR_MIN, F.LIDAR_MAX], size=n_dead).astype(np.float32)
        self._steer_bias = float(self._rng.uniform(-r["steer_bias"], r["steer_bias"]))
        return mu, noise, n_dead

    def _observe(self, ego=0):
        obs = S.get_obs(ego)
        if self._dead_idx.size:
            lidar = obs["lidar"].copy()
            lidar[self._dead_idx] = self._dead_val
            obs["lidar"] = lidar
        return obs

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self._map is None or self._episodes_on_map >= self.map_hold:
            name = self.maps[int(self._rng.integers(len(self.maps)))]
            self._episodes_on_map = 0
            if self.num_cars_probs:
                ks, ps = zip(*self.num_cars_probs.items())
                self.num_cars = int(self._rng.choice(ks, p=np.array(ps) / sum(ps)))
            if self.opponent_pool is not None:
                self.opponent_pool.rescan()
        else:
            name = self._map
        if options and "map" in options:
            name = options["map"]
        self._load_map(name)
        self._episodes_on_map += 1

        mu, noise, n_dead = self._apply_randomization()
        S._MAP_SX, S._MAP_SY, S._MAP_STHETA = self._pick_start_pose()
        S.reset(num_cars=self.num_cars)
        if self.opponent_pool is not None and self.num_cars > 1:
            self._opps = self.opponent_pool.sample(self.num_cars - 1)
        # get_start_pose / reset read the module globals; put the shipped pose
        # back so nothing else (eval scripts, recorder) is surprised
        S._MAP_SX, S._MAP_SY, S._MAP_STHETA = self._default_pose[name]

        self._track_len = float(S._get_sim()._total_arc)
        self._steps = 0
        self._prev_raw[:] = 0.0
        self._prev_cmd = (0.0, 0.0)
        self._ep = {"map": name, "mu": mu, "lidar_noise": noise, "dead_rays": n_dead,
                    "wall_steps": 0, "vehicle_steps": 0, "reverse_steps": 0,
                    "sum_dsteer": 0.0, "sum_speed": 0.0, "laps": 0,
                    "dnf": False, "finished": False, "max_progress": 0.0,
                    "num_cars": self.num_cars, "opponents": [getattr(o, "name", "?") for o in self._opps]}

        raw_obs = self._observe()
        self._last_vec = F.build_obs(raw_obs, None, self._prev_raw)
        return self._last_vec.copy(), {"map": name}

    def step(self, action):
        raw = np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)
        speed, steer = F.postprocess_action(raw)
        steer += self._steer_bias
        if self.rnd["latency_p"] > 0 and self._rng.random() < self.rnd["latency_p"]:
            speed, steer = self._prev_cmd
        S.apply_action(0, speed, steer)

        if self.num_cars > 1 and (self.opponent_policy is not None or self._opps):
            info_prev = S.get_step_info()
            for i in range(1, self.num_cars):
                if info_prev["agent_status"][i] != 1:
                    continue
                pol = self._opps[i - 1] if self._opps else self.opponent_policy
                s_i, st_i = pol(i, S.get_obs(i), info_prev)
                S.apply_action(i, float(s_i), float(st_i))

        S.simulation_step()
        info = S.get_step_info()
        self._steps += 1

        status = info["agent_status"][0]
        wall = bool(info["collisions"]["wall"][0])
        vehicle = bool(info["collisions"]["vehicle"][0])
        lap_done = bool(info["lap_complete"][0])
        dnf = status == 0
        raw_obs = self._observe()
        lap_count = int(raw_obs["lap_count"])
        finished = status == 2 or lap_count >= self.laps

        dsteer = steer - self._prev_cmd[1]
        veh_front = False
        if vehicle:
            near = [(v["x_rel"] ** 2 + v["y_rel"] ** 2, v["x_rel"]) for v in raw_obs["opponents"].values() if v["status"] == 1]
            veh_front = bool(near) and min(near)[1] > 0.0
        r, terms = R.compute(
            self.w, progress_delta=float(info["progress_delta"][0]),
            track_len=self._track_len, wall=wall, vehicle=vehicle,
            dsteer_cmd=dsteer, lap_complete=lap_done, dnf=dnf, finished=finished,
            pinned=wall and abs(float(raw_obs["velocity"])) < 0.05, vehicle_front=veh_front,
        )

        terminated = dnf or finished
        truncated = (not terminated) and self._steps >= self.max_steps

        # after DNF / 3-lap finish the car is teleported off-map and the obs is
        # garbage (LiDAR saturated everywhere) — keep the last valid vector
        if status == 1:
            self._last_vec = F.build_obs(raw_obs, info, self._prev_raw)
        vec = self._last_vec.copy()

        self._prev_raw[:] = raw
        self._prev_cmd = (speed, steer)

        ep = self._ep
        ep["wall_steps"] += wall
        ep["vehicle_steps"] += vehicle
        ep["reverse_steps"] += speed < 0
        ep["sum_dsteer"] += abs(dsteer)
        ep["sum_speed"] += float(raw_obs["velocity"]) if status == 1 else 0.0
        ep["laps"] = lap_count
        ep["max_progress"] = max(ep["max_progress"], float(info["max_progress"][0]))

        out = {"terms": terms, "wall": wall, "vehicle": vehicle, "status": status,
               "lap_count": lap_count, "speed_cmd": speed, "steer_cmd": steer}
        if terminated or truncated:
            n = max(1, self._steps)
            ep["dnf"] = dnf
            ep["finished"] = finished
            ep["steps"] = self._steps
            ep["mean_dsteer"] = ep["sum_dsteer"] / n
            ep["mean_speed"] = ep["sum_speed"] / n
            ep["lap_times"] = list(info["lap_times"][0])
            ep["rank"] = int(info["ranks"][0])
            out["ep_stats"] = dict(ep)
        return vec, r, terminated, truncated, out

    def close(self):
        S.close()


def make_env(rank=0, **kwargs):
    """Factory for SubprocVecEnv. Each worker gets its own seed stream."""
    base_seed = kwargs.pop("seed", None)

    def _init():
        seed = None if base_seed is None else base_seed + 1000 * rank
        return RaceEnv(seed=seed, **kwargs)
    return _init
