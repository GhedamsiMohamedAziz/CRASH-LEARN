"""train.py — PPO on RaceEnv, SubprocVecEnv workers, curriculum by stage.

    python train.py --stage 1 --steps 3e6 --name 20260914_ppo_v1_r1_stage1
    python train.py --stage 3 --steps 2e7 --name ..._stage3 --resume runs/<prev>/last.zip

Stages (each validated before the next):
  1  one map (example), shipped start pose, no randomisation, 1 lap   -> does it loop at all?
  2  one map, random start along the centerline, mild randomisation, 2 laps
  3  all training maps, full randomisation, 3 laps                     -> generalisation

Why PPO: 2-D continuous action, cheap CPU simulator that parallelises by
process, partial observability handled by features (prev action), and
Part 3 will be non-stationary (self-play) where an off-policy replay buffer
ages badly. On-policy + clipped updates is the boring, robust choice here.
"""
import argparse
import os
import sys
import time
from collections import deque

import numpy as np
import torch.nn as nn

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402

from env import TRAIN_MAPS, VALIDATION_MAPS, make_env  # noqa: E402
from opponents import OpponentPool  # noqa: E402

STAGES = {
    1: dict(maps=("example",), laps=1, max_steps=2500, randomize=False),
    2: dict(maps=("example",), laps=2, max_steps=4000,
            randomize={"start": True, "mu": (0.8, 1.0), "lidar_noise": (0.001, 0.02),
                       "dead_rays": (0, 2), "latency_p": 0.02, "steer_bias": 0.01}),
    3: dict(maps=TRAIN_MAPS, laps=3, max_steps=7000, randomize=None),
    # Part 3: 1-4 cars, opponents drawn from the four solos, pure-pursuit,
    # random drivers and frozen snapshots of the policy itself (self-play)
    4: dict(maps=TRAIN_MAPS, laps=3, max_steps=7000, randomize={"spin_p": 0.15},
            num_cars_probs={1: 0.2, 2: 0.3, 3: 0.2, 4: 0.3}),
}
SOLO_DIRS = tuple(os.path.join(_ROOT, "submission", f"driver{i}") for i in range(1, 5))


def make_pool_env(rank, snapshot_dir, **kwargs):
    """SubprocVecEnv factory: the pool must be built inside the worker process."""
    base_seed = kwargs.pop("seed", None)

    def _init():
        from env import RaceEnv
        seed = None if base_seed is None else base_seed + 1000 * rank
        pool = OpponentPool(folders=SOLO_DIRS, snapshot_dir=snapshot_dir, seed=seed)
        return RaceEnv(seed=seed, opponent_pool=pool, **kwargs)
    return _init


class SelfPlaySnapshots(BaseCallback):
    """Every `every` steps, export the current policy as an ONNX agent into
    runs/<run>/pool/snap_<steps>/ so workers can race against frozen copies."""

    def __init__(self, run_dir, every):
        super().__init__()
        self.dir = os.path.join(run_dir, "pool")
        self.every = every
        self.next = None

    def _on_training_start(self):
        self.next = self.num_timesteps + self.every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self._snapshot()
        return True

    def _snapshot(self):
        from export_onnx import Actor, export, write_agent, features_source_and_hash
        out = os.path.join(self.dir, f"snap_{self.num_timesteps // 1000}k")
        tmp = out + "_tmp"
        body, sha = features_source_and_hash()
        export(Actor(self.model.policy).eval(), tmp, {"run": out, "train_steps": self.num_timesteps, "features_sha": sha})
        write_agent(tmp, body, sha)
        os.rename(tmp, out)      # atomic: workers only ever see complete folders
        print(f"[selfplay] snapshot -> {out}", flush=True)


class RaceStats(BaseCallback):
    """Push race metrics (not reward) to TensorBoard, and keep the best checkpoint by laps/lap time."""

    def __init__(self, run_dir, eval_maps, eval_every, laps, multi=False):
        super().__init__()
        self.multi = multi
        self.run_dir = run_dir
        self.eval_maps = eval_maps
        self.eval_every = eval_every
        self.laps = laps
        self.next_eval = eval_every
        self.best_score = -np.inf
        self.buf = deque(maxlen=100)
        self.terms = {}

    def _on_training_start(self):
        # on --resume num_timesteps continues from the checkpoint
        self.next_eval = self.num_timesteps + self.eval_every

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.get("terms", {}).items():
                self.terms[k] = self.terms.get(k, 0.0) + v
            if "ep_stats" in info:
                self.buf.append(info["ep_stats"])
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self._evaluate()
        return True

    def _on_rollout_end(self):
        n = max(1, self.locals["rollout_buffer"].buffer_size * self.training_env.num_envs)
        for k, v in self.terms.items():
            self.logger.record(f"reward/{k}_per_step", v / n)
        self.terms = {}
        if self.buf:
            b = list(self.buf)
            self.logger.record("race/dnf_rate", np.mean([e["dnf"] for e in b]))
            self.logger.record("race/finish_rate", np.mean([e["finished"] for e in b]))
            self.logger.record("race/laps", np.mean([e["laps"] for e in b]))
            self.logger.record("race/max_progress", np.mean([e["max_progress"] for e in b]))
            self.logger.record("race/mean_speed", np.mean([e["mean_speed"] for e in b]))
            self.logger.record("race/mean_dsteer", np.mean([e["mean_dsteer"] for e in b]))
            self.logger.record("race/wall_frac", np.mean([e["wall_steps"] / max(1, e["steps"]) for e in b]))
            self.logger.record("race/reverse_frac", np.mean([e["reverse_steps"] / max(1, e["steps"]) for e in b]))
            lt = [t for e in b for t in e["lap_times"]]
            if lt:
                self.logger.record("race/lap_time_median", float(np.median(lt)))

    def _evaluate(self):
        from tools.evaluate import run, summary
        act = lambda vec: self.model.predict(vec, deterministic=True)[0]  # noqa: E731
        t0 = time.time()
        if self.multi:
            pool = OpponentPool(folders=SOLO_DIRS[:3], p_onnx=1.0, p_pp=0.0, p_random=0.0, seed=7)
            rows = run(act, self.eval_maps, episodes=3, laps=self.laps, max_steps=8000, verbose=False,
                       env_kwargs=dict(num_cars=4, opponent_pool=pool), randomize=True)
        else:
            rows = run(act, self.eval_maps, episodes=1, laps=self.laps, max_steps=8000, verbose=False)
        s = summary(rows)
        # score: laps first, then faster laps; in multi mode, finishing ahead
        score = s["laps_mean"] * 1000 - (s["lap_time_median"] or 1000)
        if self.multi:
            score += 300 * (4 - s["mean_rank"])
            self.logger.record("eval/mean_rank", s["mean_rank"])
            self.logger.record("eval/vehicle_steps", s["vehicle_steps"])
        self.logger.record("eval/laps_mean", s["laps_mean"])
        self.logger.record("eval/finish_rate", s["finish_rate"])
        self.logger.record("eval/dnf_rate", s["dnf_rate"])
        self.logger.record("eval/lap_time_median", s["lap_time_median"] or 0.0)
        self.logger.record("eval/mean_dsteer", s["mean_dsteer"])
        self.logger.record("eval/score", score)
        if score > self.best_score:
            self.best_score = score
            self.model.save(os.path.join(self.run_dir, "best.zip"))
        print(f"[eval @ {self.num_timesteps}] laps={s['laps_mean']:.2f} finish={s['finish_rate']:.2f} "
              f"dnf={s['dnf_rate']:.2f} lap_t={s['lap_time_median']} dsteer={s['mean_dsteer']:.4f} "
              f"score={score:.0f} best={self.best_score:.0f} ({time.time() - t0:.0f}s)", flush=True)


def linear(start, end=0.0):
    return lambda frac: end + (start - end) * frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=STAGES)
    ap.add_argument("--steps", type=float, default=3e6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--name", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=float, default=5e5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--reward", default="v2")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--n-steps", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--snapshot-every", type=float, default=2e6, help="stage 4: self-play snapshot period")
    ap.add_argument("--log-std", type=float, default=-0.85, help="initial log std of the gaussian policy")
    # defaults changed after runs r1/r2: gamma 0.995->0.99 (critic could not fit,
    # explained_variance ~0.15), lr 3e-4->1e-4, rollouts 1024->2048 per worker
    args = ap.parse_args()

    run_dir = os.path.join(_ROOT, "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    cfg = dict(STAGES[args.stage], reward_version=args.reward)
    eval_maps = ("example",) if args.stage < 3 else ("example",) + VALIDATION_MAPS[:2]

    if args.stage == 4:
        snap_dir = os.path.join(run_dir, "pool")
        os.makedirs(snap_dir, exist_ok=True)
        fns = [make_pool_env(i, snap_dir, seed=args.seed, **cfg) for i in range(args.workers)]
    else:
        fns = [make_env(i, seed=args.seed, **cfg) for i in range(args.workers)]
    venv = SubprocVecEnv(fns, start_method="spawn")

    if args.resume:
        model = PPO.load(args.resume, env=venv, device="cpu",
                         custom_objects={"learning_rate": linear(args.lr, 1e-5), "ent_coef": args.ent})
        model.tensorboard_log = os.path.join(_ROOT, "logs")
    else:
        model = PPO(
            "MlpPolicy", venv, device="cpu", verbose=1, seed=args.seed,
            tensorboard_log=os.path.join(_ROOT, "logs"),
            n_steps=args.n_steps, batch_size=args.batch, n_epochs=10,
            gamma=args.gamma, gae_lambda=0.95, clip_range=args.clip,
            ent_coef=args.ent, vf_coef=0.5, max_grad_norm=0.5,
            learning_rate=linear(args.lr, 1e-5),
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]),
                               activation_fn=nn.Tanh, log_std_init=args.log_std),
        )

    cbs = [
        CheckpointCallback(save_freq=max(1, int(1e6 // args.workers)), save_path=run_dir, name_prefix="ckpt"),
        RaceStats(run_dir, eval_maps, int(args.eval_every), cfg["laps"], multi=(args.stage == 4)),
    ]
    if args.stage == 4:
        cbs.append(SelfPlaySnapshots(run_dir, int(args.snapshot_every)))
    t0 = time.time()
    model.learn(total_timesteps=int(args.steps), callback=cbs, tb_log_name=args.name,
                reset_num_timesteps=not args.resume, progress_bar=False)
    model.save(os.path.join(run_dir, "last.zip"))
    dt = time.time() - t0
    print(f"done: {int(args.steps)} steps in {dt / 60:.1f} min  ({int(args.steps) / dt:.0f} steps/s)  -> {run_dir}")
    venv.close()


if __name__ == "__main__":
    main()
