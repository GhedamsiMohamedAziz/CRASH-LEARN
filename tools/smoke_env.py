"""Smoke test: reset + N steps + close on two maps, random policy, no exception."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env import RaceEnv, TRAIN_MAPS, VALIDATION_MAPS  # noqa: E402

print("train maps     :", TRAIN_MAPS)
print("validation maps:", VALIDATION_MAPS)

env = RaceEnv(maps=("example", "Spa"), laps=1, max_steps=500, seed=1)
for ep in range(4):
    obs, info = env.reset()
    assert obs.shape == (48,) and obs.dtype == np.float32
    assert np.isfinite(obs).all() and obs.min() >= -1 and obs.max() <= 1
    t0 = time.perf_counter()
    total, n = 0.0, 0
    while True:
        a = env.action_space.sample()
        obs, r, term, trunc, step_info = env.step(a)
        assert np.isfinite(obs).all() and np.isfinite(r)
        total += r
        n += 1
        if term or trunc:
            break
    dt = time.perf_counter() - t0
    st = step_info["ep_stats"]
    print(f"ep{ep} map={st['map']:8s} steps={n:4d} ret={total:8.2f} dnf={st['dnf']} "
          f"wall={st['wall_steps']} mu={st['mu']:.2f} noise={st['lidar_noise']:.3f} "
          f"dead={st['dead_rays']} {n/dt:.0f} steps/s")
env.close()
print("smoke OK")
