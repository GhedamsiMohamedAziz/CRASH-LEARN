"""blindness_test.py — the discriminating Part 2 experiment.

One trained solo policy (car 0) races against three scripted cars driving the
centerline at a fixed slow speed (pure pursuit, same logic as sim_recorder.py).
The opponents are persistent, predictable obstacles. If the solo policy runs
into them the way it never runs into walls, the cause is observational
(opponents are not in the LiDAR, and the solo net never used the opponents
block), not a matter of driving skill.

    python tools/blindness_test.py --ckpt runs/<run>/best.zip --maps example Spa --episodes 3
    python tools/blindness_test.py --submission submission/driver1 --opp-speed 3

Reports per episode: vehicle-contact steps, wall-contact steps, laps, DNF,
and the ego speed at the first vehicle contact.
"""
import argparse
import math
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "simulation"))

from env import RaceEnv  # noqa: E402
import env_simulation as S  # noqa: E402
from tools.evaluate import _policy_from_ckpt, _policy_from_submission  # noqa: E402

_LOOKAHEAD = 1.0


def make_pure_pursuit(speed):
    wb = S._PARAMS["lf"] + S._PARAMS["lr"]  # noqa: F841  (kept for clarity)
    smin, smax = S._PARAMS["s_min"], S._PARAMS["s_max"]

    def policy(i, obs, info):
        sim = S._get_sim()
        w = sim._waypoints
        st = sim._sim.agents[i].state
        x, y, yaw = float(st[0]), float(st[1]), float(st[4])
        idx = int(np.argmin((w[:, 0] - x) ** 2 + (w[:, 1] - y) ** 2))
        cum, target = 0.0, idx
        for k in range(1, len(w)):
            a, b = (idx + k) % len(w), (idx + k - 1) % len(w)
            cum += math.hypot(w[a, 0] - w[b, 0], w[a, 1] - w[b, 1])
            if cum >= _LOOKAHEAD:
                target = a
                break
        ang = math.atan2(w[target, 1] - y, w[target, 0] - x) - yaw
        ang = math.atan2(math.sin(ang), math.cos(ang))
        return speed, max(smin, min(smax, ang))
    return policy


def run(act, maps, episodes, opp_speed, laps=3, max_steps=6000):
    rows = []
    for m in maps:
        env = RaceEnv(maps=(m,), laps=laps, max_steps=max_steps, randomize=False, num_cars=4,
                      opponent_policy=make_pure_pursuit(opp_speed), seed=0)
        for ep in range(episodes):
            vec, _ = env.reset()
            veh, wall, first = 0, 0, None
            while True:
                vec, r, term, trunc, info = env.step(act(vec))
                veh += info["vehicle"]
                wall += info["wall"]
                if info["vehicle"] and first is None:
                    first = (env._steps, round(float(S.get_obs(0)["velocity"]), 2))
                if term or trunc:
                    break
            st = info["ep_stats"]
            opp_status = [S.get_step_info()["agent_status"][i] for i in range(1, 4)]
            row = dict(map=m, ep=ep, steps=st["steps"], laps=st["laps"], dnf=st["dnf"],
                       vehicle_steps=veh, wall_steps=wall, first_vehicle_contact=first,
                       opp_final_status=opp_status)
            rows.append(row)
            print(f"  {m:10s} ep{ep} steps={row['steps']:5d} laps={row['laps']} dnf={row['dnf']!s:5s} "
                  f"vehicle_contact_steps={veh:4d} wall_steps={wall:3d} first_contact(step,v)={first} opp_status={opp_status}")
        env.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--submission")
    ap.add_argument("--maps", nargs="+", default=["example"])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--opp-speed", type=float, default=2.0)
    ap.add_argument("--laps", type=int, default=3)
    a = ap.parse_args()
    act = _policy_from_ckpt(a.ckpt) if a.ckpt else _policy_from_submission(a.submission)
    rows = run(act, a.maps, a.episodes, a.opp_speed, a.laps)
    n = len(rows)
    print(f"\nSUMMARY: episodes={n} mean_vehicle_contact_steps={np.mean([r['vehicle_steps'] for r in rows]):.1f} "
          f"mean_wall_steps={np.mean([r['wall_steps'] for r in rows]):.1f} dnf_rate={np.mean([r['dnf'] for r in rows]):.2f} "
          f"contact_in_first_100_steps={np.mean([r['first_vehicle_contact'] is not None and r['first_vehicle_contact'][0] <= 100 for r in rows]):.2f}")
