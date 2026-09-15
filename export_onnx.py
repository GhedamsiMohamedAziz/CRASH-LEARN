"""export_onnx.py — checkpoint -> submission/<driver>/{agent.py, model.onnx, model.onnx.data}

    python export_onnx.py --ckpt runs/<run>/best.zip --out submission/driver1
    python export_onnx.py --random --out submission/driver1     # untrained, for the pipeline check

The actor is extracted from the SB3 PPO policy (deterministic mean action,
clamped to [-1, 1]). Weights are forced into external data because the
subject's tree requires model.onnx.data even for a tiny MLP. features.py is
inlined verbatim into agent.py: the tournament loader imports agent.py by
file path, so a sibling `import features` would fail or, worse, pick up
another team's module from sys.modules.

After writing, a parity test replays 1000 real observations through the
repo's features.py and through the inlined copy (must be bit-identical),
and through torch vs onnxruntime (max |diff| < 1e-5).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

sys.dont_write_bytecode = True  # never leave __pycache__ in submission/
from datetime import datetime, timezone

import numpy as np
import onnx
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "simulation"))

import features as F  # noqa: E402

AGENT_TEMPLATE = '''import os

import numpy as np
import onnxruntime

# ===== BEGIN INLINED features.py (sha256: {sha}) =====
{features_src}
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
            raw = self.model.run(None, {{self._in: self._buf}})[0][0]
            speed, steer = postprocess_action(raw)
            self._prev[0], self._prev[1] = raw[0], raw[1]
            return float(speed), float(steer)
        except Exception:
            return 0.0, 0.0
'''


class Actor(nn.Module):
    """Deterministic PPO actor: obs -> clamp(mean, -1, 1)."""

    def __init__(self, policy):
        super().__init__()
        self.body = policy.mlp_extractor.policy_net
        self.head = policy.action_net

    def forward(self, x):
        return torch.clamp(self.head(self.body(x)), -1.0, 1.0)


def load_actor(ckpt, random_init):
    from stable_baselines3 import PPO
    if random_init:
        from env import RaceEnv
        env = RaceEnv(maps=("example",), randomize=False)
        model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]),
                                                        activation_fn=nn.Tanh), device="cpu", verbose=0)
        env.close()
        meta = {"run": "random-init", "train_steps": 0}
    else:
        model = PPO.load(ckpt, device="cpu")
        meta = {"run": os.path.abspath(ckpt), "train_steps": int(model.num_timesteps)}
    actor = Actor(model.policy).eval()
    return actor, meta


def features_source_and_hash():
    path = os.path.join(_HERE, "features.py")
    src = open(path, encoding="utf-8").read()
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    # agent.py already imports numpy as np; drop the duplicate line
    body = "\n".join(l for l in src.splitlines() if l.strip() != "import numpy as np")
    return body, sha


def export(actor, out_dir, meta):
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "_tmp.onnx")
    dummy = torch.zeros(1, F.OBS_DIM, dtype=torch.float32)
    try:
        prog = torch.onnx.export(actor, (dummy,), input_names=["obs"], output_names=["action"],
                                 opset_version=18, dynamo=True)
        prog.save(tmp)
    except Exception as e:  # older exporter as fallback
        print(f"[export] dynamo exporter failed ({e!r}); using legacy exporter")
        torch.onnx.export(actor, (dummy,), tmp, input_names=["obs"], output_names=["action"],
                          opset_version=18, dynamo=False)

    m = onnx.load(tmp, load_external_data=True)
    for k, v in {
        "feature_version": F.FEATURE_VERSION,
        "features_sha256": meta["features_sha"],
        "obs_dim": str(F.OBS_DIM),
        "run": meta["run"],
        "train_steps": str(meta["train_steps"]),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    onnx.save_model(m, os.path.join(out_dir, "model.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="model.onnx.data", size_threshold=0)
    os.remove(tmp)
    for f in ("model.onnx", "model.onnx.data"):
        os.chmod(os.path.join(out_dir, f), 0o644)


def write_agent(out_dir, features_body, sha):
    src = AGENT_TEMPLATE.format(sha=sha, features_src=features_body)
    with open(os.path.join(out_dir, "agent.py"), "w", encoding="utf-8") as f:
        f.write(src)


def _load_agent_module(out_dir):
    spec = importlib.util.spec_from_file_location("parity_agent", os.path.join(out_dir, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parity_test(actor, out_dir, n_obs=1000, seed=0):
    from env import RaceEnv
    import env_simulation as S
    mod = _load_agent_module(out_dir)
    assert mod.FEATURE_VERSION == F.FEATURE_VERSION and mod.OBS_DIM == F.OBS_DIM

    # collect realistic raw observations with a random policy across maps
    env = RaceEnv(maps=("example", "Spa", "Monza"), laps=3, max_steps=400, seed=seed)
    raws, prevs = [], []
    rng = np.random.default_rng(seed)
    while len(raws) < n_obs:
        env.reset()
        prev = np.zeros(2, dtype=np.float32)
        for _ in range(400):
            a = rng.uniform(-1, 1, 2).astype(np.float32)
            raws.append((env._observe(), S.get_step_info()))
            prevs.append(prev.copy())
            _, _, term, trunc, _ = env.step(a)
            prev = a
            if term or trunc or len(raws) >= n_obs:
                break
    env.close()

    # edge cases the loader / recorder will actually produce
    from agent_loader import create_dummy_obs, create_dummy_info
    edge = [
        (create_dummy_obs(), create_dummy_info()),
        (create_dummy_obs(), {}),
        ({"lidar": np.full(100, 15.0, np.float32), "velocity": -1.5, "steering": 0.4, "opponents": {}}, {}),
        ({"lidar": np.full(100, 0.1, np.float32), "velocity": 9.0, "steering": -0.4}, {}),
        ({"lidar": np.full(100, np.nan, np.float32), "velocity": float("nan")}, {}),
        ({}, {}),
    ]
    raws += edge
    prevs += [np.zeros(2, np.float32)] * len(edge)

    agent = mod.Agent()
    max_obs_diff, max_act_diff = 0.0, 0.0
    with torch.no_grad():
        for (o, i), p in zip(raws, prevs):
            v_repo = F.build_obs(o, i, p)
            v_inl = mod.build_obs(o, i, p)
            max_obs_diff = max(max_obs_diff, float(np.abs(v_repo - v_inl).max()))
            a_t = actor(torch.from_numpy(v_repo[None])).numpy()[0]
            a_o = agent.model.run(None, {agent._in: v_inl[None]})[0][0]
            max_act_diff = max(max_act_diff, float(np.abs(a_t - a_o).max()))
    assert max_obs_diff == 0.0, f"inlined features drift: {max_obs_diff}"
    assert max_act_diff < 1e-5, f"torch/onnx drift: {max_act_diff}"

    # latency, single agent, warm
    o, i = raws[0]
    for _ in range(200):
        agent.predict(o, i)
    t = np.empty(10000)
    for k in range(10000):
        t0 = time.perf_counter()
        r = agent.predict(o, i)
        t[k] = time.perf_counter() - t0
    assert type(r[0]) is float and type(r[1]) is float
    return {"n_obs": len(raws), "max_obs_diff": max_obs_diff, "max_act_diff": max_act_diff,
            "latency_ms_median": float(np.median(t) * 1e3), "latency_ms_p99": float(np.percentile(t, 99) * 1e3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--random", action="store_true", help="export an untrained actor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-parity", action="store_true")
    args = ap.parse_args()
    if not args.random and not args.ckpt:
        ap.error("--ckpt or --random")

    features_body, sha = features_source_and_hash()
    actor, meta = load_actor(args.ckpt, args.random)
    meta["features_sha"] = sha
    export(actor, args.out, meta)
    write_agent(args.out, features_body, sha)

    sizes = {f: os.path.getsize(os.path.join(args.out, f)) for f in ("agent.py", "model.onnx", "model.onnx.data")}
    import shutil
    shutil.rmtree(os.path.join(args.out, "__pycache__"), ignore_errors=True)
    report = {"out": args.out, "feature_version": F.FEATURE_VERSION, "features_sha256": sha,
              "sizes": sizes, "n_params": sum(p.numel() for p in actor.parameters()), **meta}
    if not args.no_parity:
        report["parity"] = parity_test(actor, args.out)
    shutil.rmtree(os.path.join(args.out, "__pycache__"), ignore_errors=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
