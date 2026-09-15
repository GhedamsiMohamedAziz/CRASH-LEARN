"""evaluate.py — deterministic race metrics for a checkpoint or an ONNX submission.

    python tools/evaluate.py --ckpt runs/<run>/best.zip --maps example Spa --episodes 3
    python tools/evaluate.py --submission submission/driver1 --maps Budapest Sochi

Numbers only: per map, laps done, 3-lap completion, DNF, lap times, mean speed,
mean |delta steer|, wall-contact fraction. Randomisation is off and the start
pose is the shipped one, so two policies are compared on identical episodes.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "simulation"))


def _policy_from_ckpt(path):
    from stable_baselines3 import PPO
    model = PPO.load(path, device="cpu")

    def act(vec):
        a, _ = model.predict(vec, deterministic=True)
        return a
    return act


def _policy_from_submission(path):
    import features as F
    spec = importlib.util.spec_from_file_location("eval_agent", os.path.join(path, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agent = mod.Agent()

    def act(vec):
        raw = agent.model.run(None, {agent._in: vec[None].astype(np.float32)})[0][0]
        return np.clip(raw, -1, 1)
    return act


def run(act, maps, episodes=1, laps=3, max_steps=8000, randomize=False, seed=0, verbose=True, env_kwargs=None):
    from env import RaceEnv
    rows = []
    for m in maps:
        env = RaceEnv(maps=(m,), laps=laps, max_steps=max_steps, randomize=randomize, seed=seed, **(env_kwargs or {}))
        for ep in range(episodes):
            vec, _ = env.reset()
            ret = 0.0
            while True:
                vec, r, term, trunc, info = env.step(act(vec))
                ret += r
                if term or trunc:
                    break
            st = info["ep_stats"]
            row = {"map": m, "ep": ep, "laps": st["laps"], "finished": st["laps"] >= laps,
                   "dnf": st["dnf"], "steps": st["steps"], "return": round(ret, 1),
                   "lap_times": [round(t, 1) for t in st["lap_times"]],
                   "mean_speed": round(st["mean_speed"], 2), "mean_dsteer": round(st["mean_dsteer"], 4),
                   "wall_frac": round(st["wall_steps"] / st["steps"], 3),
                   "max_progress": round(st["max_progress"], 3),
                   "rank": st.get("rank", 1), "vehicle_steps": st["vehicle_steps"], "num_cars": st["num_cars"]}
            rows.append(row)
            if verbose:
                print(f"  {m:12s} ep{ep} laps={row['laps']} dnf={row['dnf']!s:5s} steps={row['steps']:5d} "
                      f"lap_times={row['lap_times']} v={row['mean_speed']:.2f} dsteer={row['mean_dsteer']:.4f} "
                      f"wall={row['wall_frac']:.3f} maxprog={row['max_progress']:.2f}")
        env.close()
    return rows


def summary(rows):
    n = len(rows)
    lt = [t for r in rows for t in r["lap_times"]]
    return {"episodes": n,
            "finish_rate": sum(r["finished"] for r in rows) / n,
            "dnf_rate": sum(r["dnf"] for r in rows) / n,
            "laps_mean": float(np.mean([r["laps"] for r in rows])),
            "lap_time_median": float(np.median(lt)) if lt else None,
            "lap_time_best": float(np.min(lt)) if lt else None,
            "mean_speed": float(np.mean([r["mean_speed"] for r in rows])),
            "mean_dsteer": float(np.mean([r["mean_dsteer"] for r in rows])),
            "wall_frac": float(np.mean([r["wall_frac"] for r in rows])),
            "mean_rank": float(np.mean([r["rank"] for r in rows])),
            "vehicle_steps": float(np.mean([r["vehicle_steps"] for r in rows]))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--submission")
    ap.add_argument("--maps", nargs="+", default=["example"])
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--json", help="write rows + summary here")
    a = ap.parse_args()
    act = _policy_from_ckpt(a.ckpt) if a.ckpt else _policy_from_submission(a.submission)
    rows = run(act, a.maps, a.episodes, a.laps, a.max_steps, a.randomize)
    s = summary(rows)
    print(json.dumps(s, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": rows, "summary": s}, f, indent=2)
