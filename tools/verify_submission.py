"""verify_submission.py — our own guardian, aligned on agent_loader.py but stricter.

    python tools/verify_submission.py submission            # all drivers + champion
    python tools/verify_submission.py submission/driver1

Checks, in the order the tournament would fail:
  1. tree      : exactly agent.py, model.onnx, model.onnx.data (non-empty), nothing else
  2. imports   : AST walk, only os / numpy / onnxruntime, no print, no sys.path
  3. load      : validate_and_load_agent() from a *different* cwd
  4. load all  : discover_and_load_submissions() on the parent, predict interleaved
  5. robustness: both opponent schemas, info={} / lists, saturated / NaN LiDAR, 10k calls
  6. latency   : 10k predict() calls, p99 < 2 ms
Exit code 1 on any blocking failure.
"""
import ast
import os
import sys
import time
import tracemalloc

import numpy as np

sys.dont_write_bytecode = True

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "simulation"))
from agent_loader import (create_dummy_info, create_dummy_obs,  # noqa: E402
                          discover_and_load_submissions, validate_and_load_agent)

ALLOWED = {"os", "numpy", "onnxruntime"}
REQUIRED = {"agent.py", "model.onnx", "model.onnx.data"}
SPEED_LO, SPEED_HI, STEER_MAX = -2.0, 10.0, 0.4189

blocking, warnings = [], []


def check_tree(d):
    files = set(os.listdir(d))
    missing = REQUIRED - files
    extra = files - REQUIRED
    if missing:
        blocking.append(f"[{os.path.basename(d)}] missing {sorted(missing)}")
    if extra:
        blocking.append(f"[{os.path.basename(d)}] unexpected files {sorted(extra)}")
    p = os.path.join(d, "model.onnx.data")
    if os.path.exists(p) and os.path.getsize(p) == 0:
        blocking.append(f"[{os.path.basename(d)}] model.onnx.data is empty")


def check_imports(d):
    name = os.path.basename(d)
    tree = ast.parse(open(os.path.join(d, "agent.py"), encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED:
                    blocking.append(f"[{name}] import {a.name} (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED:
                blocking.append(f"[{name}] from {node.module} import ... (line {node.lineno})")
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in ("print", "__import__", "exec", "eval", "open"):
                blocking.append(f"[{name}] call to {f.id}() (line {node.lineno})")
            if isinstance(f, ast.Attribute) and f.attr in ("path",) and isinstance(f.value, ast.Name) and f.value.id == "sys":
                blocking.append(f"[{name}] sys.path manipulation (line {node.lineno})")
        elif isinstance(node, ast.Global):
            warnings.append(f"[{name}] `global` statement (line {node.lineno})")


def _as_two_floats(name, res, ctx):
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        blocking.append(f"[{name}] {ctx}: predict returned {type(res).__name__} of len {len(res) if hasattr(res, '__len__') else '?'}")
        return
    s, st = res
    if type(s) is not float or type(st) is not float:
        blocking.append(f"[{name}] {ctx}: types {type(s).__name__}/{type(st).__name__}, need float/float")
        return
    if not (np.isfinite(s) and np.isfinite(st)):
        blocking.append(f"[{name}] {ctx}: non-finite output {res}")
        return
    if not (SPEED_LO <= s <= SPEED_HI) or not (-STEER_MAX <= st <= STEER_MAX):
        warnings.append(f"[{name}] {ctx}: out of bounds {res} (sim clamps silently)")


def check_robustness(name, agent):
    real_opp = {k: {"x_rel": 1.0 * k, "y_rel": -0.5, "yaw_rel": 0.1, "speed": 3.0, "progress": 0.2,
                    "lap_count": 0, "status": 1} for k in range(4)}
    real_info = {"step_count": 5, "collisions": {"wall": {i: False for i in range(4)}, "vehicle": {i: False for i in range(4)}},
                 "agent_status": {0: 1, 1: 1, 2: 1, 3: 1}, "lap_times": {i: [] for i in range(4)}}
    base = create_dummy_obs()
    cases = {
        "dummy": (create_dummy_obs(), create_dummy_info()),
        "info={}": (create_dummy_obs(), {}),
        "real schema": ({**base, "opponents": real_opp, "rank": 4, "lap_count": 3, "agent_id": 0}, real_info),
        "no opponents key": ({k: v for k, v in base.items() if k != "opponents"}, {}),
        "lidar 0.1": ({**base, "lidar": np.full(100, 0.1, np.float32)}, {}),
        "lidar 15": ({**base, "lidar": np.full(100, 15.0, np.float32)}, {}),
        "lidar nan": ({**base, "lidar": np.full(100, np.nan, np.float32)}, {}),
        "neg velocity": ({**base, "velocity": -2.0}, {}),
        "empty obs": ({}, {}),
    }
    for ctx, (o, i) in cases.items():
        try:
            _as_two_floats(name, agent.predict(o, i), ctx)
        except Exception as e:
            blocking.append(f"[{name}] {ctx}: predict raised {e!r}")

    o, i = create_dummy_obs(), create_dummy_info()
    tracemalloc.start()
    for _ in range(2000):
        agent.predict(o, i)
    m0 = tracemalloc.get_traced_memory()[0]
    for _ in range(8000):
        agent.predict(o, i)
    m1 = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    if m1 - m0 > 1_000_000:
        blocking.append(f"[{name}] memory grows by {(m1 - m0) / 1e6:.1f} MB over 8000 calls")


def check_latency(name, agent):
    o, i = create_dummy_obs(), create_dummy_info()
    for _ in range(300):
        agent.predict(o, i)
    t = np.empty(10000)
    for k in range(10000):
        t0 = time.perf_counter()
        agent.predict(o, i)
        t[k] = time.perf_counter() - t0
    med, p99 = np.median(t) * 1e3, np.percentile(t, 99) * 1e3
    if p99 > 10:
        blocking.append(f"[{name}] latency p99 = {p99:.2f} ms (> 10 ms)")
    elif p99 > 2:
        warnings.append(f"[{name}] latency p99 = {p99:.2f} ms (target < 2 ms)")
    return med, p99


def main():
    target = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(_ROOT, "submission"))
    if os.path.isfile(os.path.join(target, "agent.py")):
        dirs = [target]
    else:
        dirs = sorted(os.path.join(target, d) for d in os.listdir(target)
                      if os.path.isdir(os.path.join(target, d)) and not d.startswith((".", "_")))
    os.chdir("/")  # anything relative to the cwd must break here

    print(f"verifying {len(dirs)} submission dir(s) under {target}\n")
    agents = []
    for d in dirs:
        name = os.path.basename(d)
        check_tree(d)
        if not os.path.exists(os.path.join(d, "agent.py")):
            continue
        check_imports(d)
        try:
            _, agent = validate_and_load_agent(d, unique_id=len(agents) + 100)
        except Exception as e:
            blocking.append(f"[{name}] loader: {e}")
            continue
        check_robustness(name, agent)
        med, p99 = check_latency(name, agent)
        agents.append((name, agent))
        print(f"  {name:10s} loaded, latency median {med:.3f} ms  p99 {p99:.3f} ms")

    if len(dirs) > 1:
        try:
            loaded = discover_and_load_submissions(target, max_teams=len(dirs))
            o, i = create_dummy_obs(), create_dummy_info()
            outs = {n: set() for n, _ in loaded}
            for _ in range(200):
                for n, a in loaded:
                    outs[n].add(a.predict(o, i))
            print(f"  simultaneous load of {len(loaded)} OK")
        except Exception as e:
            blocking.append(f"discover_and_load_submissions: {e}")

    print()
    verdict = "PASS" if not blocking else "FAIL"
    print(f"VERDICT : {verdict}")
    if blocking:
        print("\nBLOQUANT")
        for b in blocking:
            print("  " + b)
    if warnings:
        print("\nAVERTISSEMENT")
        for w in warnings:
            print("  " + w)
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
