"""part2_races.py — Part 2 protocol: the four solos together, N races, grid permutations.

    python tools/part2_races.py --submission submission --races 20 --laps 3 --out runs/part2
    python tools/part2_races.py --submission submission --solo         # same drivers, alone

Grid slots matter (0 and 1 start on the front row), and sim_recorder assigns
teams to cars in alphabetical folder order, so each race is run through a temp
folder of symlinks named <slot>_<driver>. Recordings and a JSON summary land in
--out. Metrics come from tools/race_report.py.
"""
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
from tools.race_report import report  # noqa: E402

SIM = os.path.join(_ROOT, "simulation")


def drivers_in(root):
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d)) and not d.startswith((".", "_")) and d != "champion")


def run_recorder(sub_path, num_cars, laps, steps, out, map_name=None):
    cmd = [sys.executable, "sim_recorder.py", "--steps", str(steps), "--laps", str(laps),
           "--num-cars", str(num_cars), "--submissions", sub_path, "--out", out]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if map_name:
        env["PART2_MAP"] = map_name  # sim_recorder has no --map; see _map_wrapper below
        cmd = [sys.executable, os.path.join(_ROOT, "tools", "_recorder_on_map.py")] + cmd[2:]
    r = subprocess.run(cmd, cwd=SIM, env=env, capture_output=True, text=True)
    errors = [l for l in r.stdout.splitlines() if "[ERROR]" in l]
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=os.path.join(_ROOT, "submission"))
    ap.add_argument("--races", type=int, default=20)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--map", default=None, help="map name; default = example")
    ap.add_argument("--solo", action="store_true", help="run each driver alone instead")
    ap.add_argument("--out", default=os.path.join(_ROOT, "runs", "part2"))
    a = ap.parse_args()

    root = os.path.abspath(a.submission)
    a.out = os.path.abspath(a.out)  # the recorder runs with cwd=simulation/
    drivers = drivers_in(root)
    os.makedirs(a.out, exist_ok=True)
    reps, all_errors = [], []

    if a.solo:
        for d in drivers:
            out = os.path.join(a.out, f"solo_{d}.npz")
            errs = run_recorder(os.path.join(root, d), 1, a.laps, a.steps, out, a.map)
            all_errors += errs
            r = report(out); r["drivers"] = [d]; reps.append(r)
            c = r["cars"][0]
            print(f"solo {d:10s} status={c['final_status']} laps={c['laps']} lap_times={c['lap_times']} v={c['mean_speed']}")
    else:
        perms = list(itertools.permutations(drivers))
        for k in range(a.races):
            order = perms[k % len(perms)]
            tmp = tempfile.mkdtemp(prefix="part2_")
            for slot, d in enumerate(order):
                os.symlink(os.path.join(root, d), os.path.join(tmp, f"{slot}_{d}"))
            out = os.path.join(a.out, f"race_{k:03d}.npz")
            try:
                errs = run_recorder(tmp, len(order), a.laps, a.steps, out, a.map)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            all_errors += errs
            r = report(out); r["drivers"] = list(order); reps.append(r)
            line = " ".join(f"{d}:{c['final_status']}/{c['laps']}L/r{c['final_rank']}" for d, c in zip(order, r["cars"]))
            print(f"race {k:03d}  {line}  contacts={r['contact_steps']} first@{r['first_contact_step']}")

    # aggregate per driver
    agg = {}
    for r in reps:
        for d, c in zip(r["drivers"], r["cars"]):
            g = agg.setdefault(d, {"n": 0, "finished": 0, "dnf": 0, "laps": 0, "lap_times": [], "ranks": [], "front_row": 0})
            g["n"] += 1; g["finished"] += c["finished"]; g["dnf"] += c["dnf"]; g["laps"] += c["laps"]
            g["lap_times"] += c["lap_times"]; g["ranks"].append(c["final_rank"]); g["front_row"] += c["car"] < 2
    for d, g in agg.items():
        n = g["n"]
        g.update(finish_rate=g["finished"] / n, dnf_rate=g["dnf"] / n, laps_mean=g["laps"] / n,
                 mean_rank=sum(g["ranks"]) / n,
                 lap_time_median=sorted(g["lap_times"])[len(g["lap_times"]) // 2] if g["lap_times"] else None)
        del g["lap_times"], g["ranks"]
    contacts = [r.get("contact_steps", 0) for r in reps]
    laps_total = sum(c["laps"] for r in reps for c in r["cars"])
    summary = {"races": len(reps), "solo": a.solo, "map": a.map or "example", "laps_target": a.laps,
               "predict_errors": len(all_errors), "per_driver": agg,
               "contact_steps_total": sum(contacts), "contact_steps_per_lap": sum(contacts) / max(1, laps_total),
               "first_contact_median_step": sorted(x for x in (r.get("first_contact_step") for r in reps) if x is not None)[len(reps) // 2] if not a.solo and any(r.get("first_contact_step") is not None for r in reps) else None}
    print(json.dumps(summary, indent=1))
    with open(os.path.join(a.out, "summary_solo.json" if a.solo else "summary_multi.json"), "w") as f:
        json.dump({"summary": summary, "reports": reps}, f, indent=1)


if __name__ == "__main__":
    main()
