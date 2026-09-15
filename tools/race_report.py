"""race_report.py — race metrics from sim_recorder .npz files.

    python tools/race_report.py recordings/*.npz
    python tools/race_report.py --solo runs/solo_*.npz --multi runs/multi_*.npz

Per car and per file: laps, finished (status 2), DNF (status 0), lap times,
mean / max speed, mean |delta steer| of the *command*, reverse fraction,
predict latency median / p99 (compute_time). With --multi, adds vehicle-
contact proxies (min pairwise distance per step, count of steps with a pair
closer than the car diagonal) and the average finishing rank. The recorder
does not dump the collision flags, so contacts are inferred from poses.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

# Two cars touching are 0.31 m apart side by side and 0.58 m nose to tail.
# The grid puts front-row cars 0.6 m apart, so the first steps are ignored.
CONTACT_TH = 0.58
GRID_STEPS = 20


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def per_car(d, cid):
    st = d["status"][:, cid]
    dt = float(d["sim_dt"])
    act = d["actions"][:, cid]                # (T, 2) speed, steer commands
    active = st == 1
    n_active = int(active.sum())
    laps = int(d["lap_count"][-1, cid])
    lap_steps = np.flatnonzero(np.diff(d["lap_count"][:, cid]) > 0) + 1
    starts = np.concatenate([[0], lap_steps[:-1]])
    lap_times = [float((e - s) * dt) for s, e in zip(starts, lap_steps)]
    v = d["velocity"][:, cid][active]
    dsteer = np.abs(np.diff(act[:, 1]))[active[1:]]
    ct = d["compute_time"][:, cid][active]
    ct = ct[ct > 0]
    return {
        "car": cid, "team": str(d["team_names"][cid]),
        "final_status": int(st[-1]), "finished": bool(st[-1] == 2), "dnf": bool(st[-1] == 0),
        "laps": laps, "lap_times": [round(t, 2) for t in lap_times],
        "active_steps": n_active, "active_time_s": round(n_active * dt, 1),
        "mean_speed": round(float(v.mean()), 3) if v.size else 0.0,
        "max_speed": round(float(v.max()), 3) if v.size else 0.0,
        "mean_dsteer": round(float(dsteer.mean()), 4) if dsteer.size else 0.0,
        "reverse_frac": round(float((act[:, 0][active] < 0).mean()), 3) if n_active else 0.0,
        "latency_ms_median": round(float(np.median(ct) * 1e3), 3) if ct.size else None,
        "latency_ms_p99": round(float(np.percentile(ct, 99) * 1e3), 3) if ct.size else None,
        "final_rank": int(d["ranks"][-1, cid]),
        "max_progress": round(float(d["max_prog"][-1, cid]), 3),
    }


def contacts(d):
    """Steps where two active cars are closer than CONTACT_TH, with positions."""
    p = d["poses"][:, :, :2]
    st = d["status"]
    n = p.shape[1]
    hits = []
    for i in range(n):
        for j in range(i + 1, n):
            both = (st[:, i] == 1) & (st[:, j] == 1)
            dist = np.linalg.norm(p[:, i] - p[:, j], axis=1)
            close = both & (dist < CONTACT_TH)
            close[:GRID_STEPS] = False
            for t in np.flatnonzero(close):
                hits.append((int(t), i, j, float(p[t, i, 0]), float(p[t, i, 1])))
    return hits


def report(path):
    d = load(path)
    n = int(d["num_cars"])
    cars = [per_car(d, c) for c in range(n)]
    out = {"file": os.path.basename(path), "map": str(d["map_name"]), "num_cars": n,
           "steps": int(d["status"].shape[0]), "cars": cars}
    if n > 1:
        h = contacts(d)
        laps_total = max(1, sum(c["laps"] for c in cars))
        out["contact_steps"] = len(h)
        out["contact_steps_per_lap"] = round(len(h) / laps_total, 2)
        out["first_contact_step"] = h[0][0] if h else None
        out["contact_xy"] = [(round(x, 2), round(y, 2)) for _, _, _, x, y in h[::max(1, len(h) // 50)]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--json")
    a = ap.parse_args()
    files = [f for pat in a.files for f in sorted(glob.glob(pat))]
    if not files:
        sys.exit("no .npz given")
    reps = [report(f) for f in files]
    for r in reps:
        print(f"\n== {r['file']}  map={r['map']}  cars={r['num_cars']}  steps={r['steps']}")
        for c in r["cars"]:
            print(f"  car{c['car']} {c['team']:10s} status={c['final_status']} laps={c['laps']} "
                  f"lap_times={c['lap_times']} v={c['mean_speed']:.2f} dsteer={c['mean_dsteer']:.4f} "
                  f"rev={c['reverse_frac']:.3f} rank={c['final_rank']} lat_p99={c['latency_ms_p99']}ms")
        if r["num_cars"] > 1:
            print(f"  contacts: {r['contact_steps']} steps ({r['contact_steps_per_lap']}/lap), first at step {r['first_contact_step']}")
    # aggregate
    allcars = [c for r in reps for c in r["cars"]]
    lt = [t for c in allcars for t in c["lap_times"]]
    agg = {"files": len(reps), "cars": len(allcars),
           "finish_rate": round(float(np.mean([c["finished"] for c in allcars])), 3),
           "dnf_rate": round(float(np.mean([c["dnf"] for c in allcars])), 3),
           "lap_time_median": round(float(np.median(lt)), 2) if lt else None,
           "lap_time_best": round(float(np.min(lt)), 2) if lt else None,
           "lap_time_std": round(float(np.std(lt)), 2) if lt else None,
           "mean_dsteer": round(float(np.mean([c["mean_dsteer"] for c in allcars])), 4),
           "latency_ms_p99_max": max([c["latency_ms_p99"] or 0 for c in allcars])}
    print("\nAGGREGATE", json.dumps(agg))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"reports": reps, "aggregate": agg}, f, indent=1)


if __name__ == "__main__":
    main()
