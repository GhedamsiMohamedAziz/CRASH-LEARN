"""league.py — Part 3 evaluation: the champion against the four solos.

    python tools/league.py --champion submission/champion --races 20 --laps 3 --out runs/league

Each race: champion + three of the four solos (rotating which one sits out),
grid slots permuted, through the official recorder (tools/part2_races.py
machinery). Reports the champion's mean rank, finish rate, vehicle-contact
steps per lap, and the same for the solos, plus the champion's solo lap times
on the same map for the non-regression check.
"""
import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
from tools.part2_races import run_recorder, drivers_in  # noqa: E402
from tools.race_report import report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", default=os.path.join(_ROOT, "submission", "champion"))
    ap.add_argument("--submission", default=os.path.join(_ROOT, "submission"))
    ap.add_argument("--races", type=int, default=20)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--map", default=None)
    ap.add_argument("--out", default=os.path.join(_ROOT, "runs", "league"))
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    champ = os.path.abspath(a.champion)
    solos = [os.path.join(os.path.abspath(a.submission), d) for d in drivers_in(a.submission)]

    reps = []
    for k in range(a.races):
        field = [champ] + [s for j, s in enumerate(solos) if j != k % len(solos)][:3]
        order = list(itertools.permutations(range(4)))[k % 24]
        tmp = tempfile.mkdtemp(prefix="league_")
        names = []
        for slot, idx in enumerate(order):
            src = field[idx]
            nm = f"{slot}_{os.path.basename(src)}"
            os.symlink(src, os.path.join(tmp, nm))
            names.append(os.path.basename(src))
        out = os.path.join(a.out, f"race_{k:03d}.npz")
        try:
            errs = run_recorder(tmp, 4, a.laps, a.steps, out, a.map)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        r = report(out)
        r["drivers"] = [names[c["car"]] for c in r["cars"]]
        r["errors"] = errs
        reps.append(r)
        line = " ".join(f"{d}:{c['final_status']}/{c['laps']}L/r{c['final_rank']}" for d, c in zip(r["drivers"], r["cars"]))
        print(f"race {k:03d}  {line}  contacts={r['contact_steps']}")

    agg = {}
    for r in reps:
        for d, c in zip(r["drivers"], r["cars"]):
            g = agg.setdefault(d, {"n": 0, "finished": 0, "dnf": 0, "laps": 0, "ranks": [], "lap_times": []})
            g["n"] += 1; g["finished"] += c["finished"]; g["dnf"] += c["dnf"]; g["laps"] += c["laps"]
            g["ranks"].append(c["final_rank"]); g["lap_times"] += c["lap_times"]
    for d, g in agg.items():
        n = g["n"]
        g.update(finish_rate=g["finished"] / n, dnf_rate=g["dnf"] / n, laps_mean=g["laps"] / n,
                 mean_rank=sum(g["ranks"]) / n,
                 lap_time_median=sorted(g["lap_times"])[len(g["lap_times"]) // 2] if g["lap_times"] else None)
        del g["ranks"], g["lap_times"]
    laps_total = max(1, sum(c["laps"] for r in reps for c in r["cars"]))
    summary = {"races": len(reps), "map": a.map or "example", "per_driver": agg,
               "contact_steps_per_lap": sum(r["contact_steps"] for r in reps) / laps_total,
               "predict_errors": sum(len(r["errors"]) for r in reps)}
    print(json.dumps(summary, indent=1))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"summary": summary, "reports": reps}, f, indent=1)


if __name__ == "__main__":
    main()
