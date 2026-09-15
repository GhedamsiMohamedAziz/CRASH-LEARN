import os

import numpy as np
import onnxruntime

# ===== BEGIN INLINED features.py (sha256: 9ddf2da741d2021f57cae54575a34a4a804134e85a3d663c958d33b1b7734bb1) =====
"""features.py — preprocessing shared by env.py (training) and agent.py (tournament).

Pure numpy, nothing else. This file is inlined verbatim into every
submission/*/agent.py by export_onnx.py, so it has to survive whatever the
tournament loader throws at it: the dry-run obs of agent_loader.py uses a
different opponent schema than the real get_obs(), info may be {} or hold
lists instead of dicts, and a NaN must never reach the network.

Layout of the observation vector (OBS_DIM = 48):

    [0:24]   LiDAR, min-pooled by sector, / 15 m           -> [0, 1]
             sector order follows ray order (0 = rear, 50 = front):
               0-1   rear-right   (rays 0..19, 10 rays each)
               2-21  front arc    (rays 20..79, 3 rays each, ~10.8 deg)
               22-23 rear-left    (rays 80..99, 10 rays each)
    [24]     velocity / 10
    [25]     steering angle / 0.4189
    [26:28]  previous network output (speed, steer), already in [-1, 1]
    [28:48]  4 opponent slots x (x_rel, y_rel, yaw_rel, speed, active),
             sorted nearest first, zero-filled when fewer than 4 are active

Things deliberately left out: `progress` (own-start phase, discontinuous at
every lap and useless across circuits), `lap_count`, `rank`.
"""

FEATURE_VERSION = "v1"

# LiDAR geometry (verified against RaceCar.scan_angles: index 0 = -pi, 50 = 0)
N_RAYS = 100
LIDAR_MAX = 15.0
LIDAR_MIN = 0.1
FRONT_LO, FRONT_HI = 20, 80      # rays covering roughly -108 .. +108 deg
FRONT_STEP = 3
REAR_STEP = 10
N_FRONT = (FRONT_HI - FRONT_LO) // FRONT_STEP          # 20
N_REAR = (FRONT_LO + (N_RAYS - FRONT_HI)) // REAR_STEP  # 4
N_LIDAR = N_FRONT + N_REAR                              # 24

N_SCALAR = 4
N_OPP_SLOTS = 4
N_OPP_FEAT = 5
OBS_DIM = N_LIDAR + N_SCALAR + N_OPP_SLOTS * N_OPP_FEAT  # 48

# physical bounds of the simulator (env_simulation module constants)
V_MAX = 10.0
V_MIN = -2.0
STEER_MAX = 0.4189
OPP_RANGE = 10.0                 # metres; beyond that an opponent is "far"

# action mapping: network output a in [-1, 1]^2
_V_MID = 0.5 * (V_MAX + V_MIN)   # 4.0 m/s  -> a0 = 0
_V_HALF = 0.5 * (V_MAX - V_MIN)  # 6.0 m/s


# --------------------------------------------------------------------------
# small tolerant readers
# --------------------------------------------------------------------------
def _scalar(v, default=0.0):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return f


def _opp_field(opp, *names, default=0.0):
    for n in names:
        if n in opp:
            return _scalar(opp[n], default)
    return default


def _lidar_features(lidar):
    l = np.asarray(lidar, dtype=np.float32).reshape(-1)
    if l.shape[0] != N_RAYS:
        fixed = np.full(N_RAYS, LIDAR_MAX, dtype=np.float32)
        n = min(N_RAYS, l.shape[0])
        fixed[:n] = l[:n]
        l = fixed
    l = np.nan_to_num(l, nan=LIDAR_MAX, posinf=LIDAR_MAX, neginf=0.0)
    l = np.clip(l, 0.0, LIDAR_MAX)

    out = np.empty(N_LIDAR, dtype=np.float32)
    out[0] = l[0:10].min()
    out[1] = l[10:20].min()
    out[2:2 + N_FRONT] = l[FRONT_LO:FRONT_HI].reshape(N_FRONT, FRONT_STEP).min(axis=1)
    out[22] = l[80:90].min()
    out[23] = l[90:100].min()
    return out / LIDAR_MAX


def _opponent_features(opps):
    out = np.zeros(N_OPP_SLOTS * N_OPP_FEAT, dtype=np.float32)
    if isinstance(opps, dict):
        items = opps.values()
    elif isinstance(opps, (list, tuple)):
        items = opps
    else:
        return out

    rows = []
    for opp in items:
        if not isinstance(opp, dict):
            continue
        # real sim: "status" (1 = ACTIVE); loader dry-run: "active" (1 = yes)
        act = _opp_field(opp, "status", "active")
        if abs(act - 1.0) > 0.5:
            continue
        x = _opp_field(opp, "x_rel", "rel_x")
        y = _opp_field(opp, "y_rel", "rel_y")
        yaw = _opp_field(opp, "yaw_rel", "rel_yaw")
        spd = _opp_field(opp, "speed", "velocity")
        rows.append((float(np.hypot(x, y)), x, y, yaw, spd))

    rows.sort(key=lambda r: r[0])
    for k, (_, x, y, yaw, spd) in enumerate(rows[:N_OPP_SLOTS]):
        b = k * N_OPP_FEAT
        out[b + 0] = x / OPP_RANGE
        out[b + 1] = y / OPP_RANGE
        out[b + 2] = yaw / np.pi
        out[b + 3] = spd / V_MAX
        out[b + 4] = 1.0
    return out


def _prev_action(prev):
    out = np.zeros(2, dtype=np.float32)
    if prev is None:
        return out
    try:
        p = np.asarray(prev, dtype=np.float32).reshape(-1)
        n = min(2, p.shape[0])
        out[:n] = p[:n]
    except (TypeError, ValueError):
        pass
    return np.nan_to_num(out, nan=0.0)


# --------------------------------------------------------------------------
# public interface
# --------------------------------------------------------------------------
def build_obs(obs, info=None, prev_action=None):
    """Raw get_obs() dict -> float32 vector of shape (OBS_DIM,). Never raises."""
    out = np.zeros(OBS_DIM, dtype=np.float32)
    try:
        if not isinstance(obs, dict):
            obs = {}
        out[0:N_LIDAR] = _lidar_features(obs.get("lidar"))
        out[N_LIDAR] = _scalar(obs.get("velocity")) / V_MAX
        out[N_LIDAR + 1] = _scalar(obs.get("steering")) / STEER_MAX
        out[N_LIDAR + 2:N_LIDAR + 4] = _prev_action(prev_action)
        out[N_LIDAR + N_SCALAR:] = _opponent_features(obs.get("opponents"))
    except Exception:
        # whatever went wrong, a zero vector is better than a crash at load time
        pass
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def postprocess_action(raw):
    """Network output in [-1, 1]^2 -> (target_speed, steering) as Python floats."""
    a0, a1 = 0.0, 0.0
    try:
        a = np.asarray(raw, dtype=np.float64).reshape(-1)
        if a.shape[0] >= 1:
            a0 = _scalar(a[0])
        if a.shape[0] >= 2:
            a1 = _scalar(a[1])
    except (TypeError, ValueError):
        pass
    a0 = min(1.0, max(-1.0, a0))
    a1 = min(1.0, max(-1.0, a1))
    speed = _V_MID + _V_HALF * a0        # [-2, 10], zero output = 4 m/s
    steer = STEER_MAX * a1
    return float(speed), float(steer)
# ===== END INLINED features.py =====


class Agent:
    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.model = onnxruntime.InferenceSession(
            os.path.join(here, "model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._in = self.model.get_inputs()[0].name
        self._prev = np.zeros(2, dtype=np.float32)
        self._buf = np.zeros((1, OBS_DIM), dtype=np.float32)

    def predict(self, obs, info):
        try:
            self._buf[0] = build_obs(obs, info, self._prev)
            raw = self.model.run(None, {self._in: self._buf})[0][0]
            speed, steer = postprocess_action(raw)
            self._prev[0], self._prev[1] = raw[0], raw[1]
            return float(speed), float(steer)
        except Exception:
            return 0.0, 0.0
