"""opponents.py — who drives the other cars during Part 3 training.

A pool mixes three kinds of opponents, sampled per episode:
  - ONNX agents loaded exactly like the tournament does (agent_loader), from
    submission/driver*/ and from snapshot folders the trainer drops into
    runs/<run>/pool/ (self-play against frozen copies of itself)
  - a pure-pursuit centerline follower at a random speed (predictable obstacle)
  - a random-walk driver (produces situations self-play never generates)

Every opponent is a callable (car_index, obs, info) -> (speed, steer). ONNX
agents get a fresh Agent() instance per car so their internal prev-action
state is not shared between two cars.
"""
import glob
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "simulation"))
import env_simulation as S  # noqa: E402

sys.dont_write_bytecode = True


def _load_agent_class(folder, uid):
    from agent_loader import validate_and_load_agent
    _, inst = validate_and_load_agent(folder, unique_id=uid)
    return type(inst)


class OnnxOpponent:
    def __init__(self, cls, name):
        self.agent = cls()
        self.name = name

    def __call__(self, i, obs, info):
        return self.agent.predict(obs, info)


class PurePursuit:
    def __init__(self, speed, lookahead=1.0):
        self.speed = float(speed)
        self.lookahead = lookahead
        self.name = f"pp{speed:.1f}"

    def __call__(self, i, obs, info):
        sim = S._get_sim()
        w = sim._waypoints
        st = sim._sim.agents[i].state
        x, y, yaw = float(st[0]), float(st[1]), float(st[4])
        idx = int(np.argmin((w[:, 0] - x) ** 2 + (w[:, 1] - y) ** 2))
        cum, target = 0.0, idx
        for k in range(1, len(w)):
            a, b = (idx + k) % len(w), (idx + k - 1) % len(w)
            cum += math.hypot(w[a, 0] - w[b, 0], w[a, 1] - w[b, 1])
            if cum >= self.lookahead:
                target = a
                break
        ang = math.atan2(w[target, 1] - y, w[target, 0] - x) - yaw
        ang = math.atan2(math.sin(ang), math.cos(ang))
        return self.speed, max(-0.4189, min(0.4189, ang))


class RandomWalk:
    """Slow, noisy driver that follows the centerline badly."""

    def __init__(self, rng):
        self.pp = PurePursuit(float(rng.uniform(1.5, 4.0)))
        self.rng = rng
        self.name = "random"
        self.bias = float(rng.uniform(-0.15, 0.15))

    def __call__(self, i, obs, info):
        s, st = self.pp(i, obs, info)
        return s + float(self.rng.normal(0, 1.0)), st + self.bias + float(self.rng.normal(0, 0.1))


class OpponentPool:
    def __init__(self, folders=(), snapshot_dir=None, p_onnx=0.6, p_pp=0.25, p_random=0.15, seed=None):
        self.rng = np.random.default_rng(seed)
        self.classes = {}
        self.snapshot_dir = snapshot_dir
        self.probs = np.array([p_onnx, p_pp, p_random]) / (p_onnx + p_pp + p_random)
        self._uid = 500
        for f in folders:
            self._add_folder(f)
        self.rescan()

    def _add_folder(self, f):
        f = os.path.abspath(f)
        if f in self.classes or not os.path.isfile(os.path.join(f, "agent.py")):
            return
        try:
            self.classes[f] = _load_agent_class(f, self._uid)
            self._uid += 1
        except Exception:
            pass  # a half-written snapshot: skip, retry at next rescan

    def rescan(self):
        if self.snapshot_dir and os.path.isdir(self.snapshot_dir):
            for f in sorted(glob.glob(os.path.join(self.snapshot_dir, "*"))):
                self._add_folder(f)

    def sample(self, k):
        out = []
        keys = list(self.classes)
        for _ in range(k):
            kind = self.rng.choice(3, p=self.probs) if keys else self.rng.choice([1, 2])
            if kind == 0:
                f = keys[int(self.rng.integers(len(keys)))]
                out.append(OnnxOpponent(self.classes[f], os.path.basename(f)))
            elif kind == 1:
                out.append(PurePursuit(float(self.rng.uniform(2.0, 7.0))))
            else:
                out.append(RandomWalk(np.random.default_rng(int(self.rng.integers(1 << 30)))))
        return out
