# Crash & Learn — Merguez Tuning Show

Epitech Reinforcement Learning project: teach a F1TENTH car to complete a track on its own, discover that it does not know how to share the track, and then train a champion that can overtake the others. The simulator is provided by the school (`simulation/`, a fork of `f110_gym`); everything else is ours.

![four-car race, camera following the champion](docs/media/race_follow.gif)

## Current Status

|                          | Result                                                                                     | Where to verify                   |
| ------------------------ | ------------------------------------------------------------------------------------------ | --------------------------------- |
| 4 solo drivers           | 3 out of 4 complete 3 laps on the example map in 17.6–18.7 s                               | `runs/part2/summary_solo.json`    |
| Generalization           | `driver1` completes Budapest and Sochi, two unseen tracks, at 9 m/s                        | `runs/eval_stage3_best.json`      |
| Four-car racing (Part 2) | Completion rate drops from 0.75 → 0.33, first contact at step 39                           | `docs/PART2-DIAGNOSIS.md`         |
| Champion                 | Beats all 4 solo drivers (average rank 1.25, 95% completion), completes 5 of 6 tracks solo | `runs/league_r2_45M/summary.json` |
| Tournament contract      | Loads through `agent_loader`, 0.03 ms per `predict`, independent audit PASS                | `tools/verify_submission.py`      |

What remains unsolved: vehicle contacts are not reduced by half (4.6 per lap vs. 4.0 for the solo drivers), and Zandvoort still cannot be completed solo. The full details, failures, and lessons learned are documented in `docs/REPORT.md`.

## Watch a Race

```bash
source .venv/bin/activate
python tools/live_race.py --follow 0 --lidar        # live simulation, track selection menu
python tools/live_race.py --map Spa --num-cars 4    # or directly select a track
```

**Controls:** Space to pause, `F` to toggle camera following, `0`–`3` to follow a car, `+`/`-` to change speed, `Q` to quit.

![live viewer](docs/media/live_viewer.png)

To replay a recording produced by the official recorder:

```bash
cd simulation && python viz_replay.py --npz ../runs/demo_race.npz
```

![official replay viewer](docs/media/viz_replay.png)

![full race](docs/media/race_full.gif)

The same race viewed from above after completion, with one trajectory per car and a cross marking where each car stopped: driver3 dies in the long diagonal, driver1 at the hairpin, while the champion and driver2 complete all three laps.

![demo race trajectories](docs/media/demo_trajectories.png)

## How It Is Built

```text
features.py        pure NumPy preprocessing — THE training/tournament boundary
reward.py          reward function (v1 → v4, each version has a reason)
env.py             Gymnasium wrapper: episodes, randomization, multi-car support
opponents.py       opponent pool (solo ONNX, pure pursuit, random, self-play)
train.py           PPO, 10 workers, 4-stage curriculum
export_onnx.py     checkpoint → agent.py + model.onnx + model.onnx.data, parity test
tools/             submission verification, evaluation, racing, league, visualization
submission/        driver1..4 + champion, exactly what the tournament loads
docs/              MDP.md, PART2-DIAGNOSIS.md, REPORT.md, SIM-FACTS.md
simulation/        provided by the school, never modified
```

The observation vector has **48 dimensions**: 24 min-pooled LiDAR sectors, speed, actual steering, previous action, and 4 opponent slots. It has remained unchanged since day one, allowing checkpoints to be carried from one training stage to the next.

`agent.py` imports only `os`, `numpy`, and `onnxruntime`. `features.py` is inlined into it together with its SHA-256 hash, and the export process runs 1,000 observations through both paths to verify bit-identical outputs.

## Training in Three Snapshots

![training curves](docs/media/training_curves.png)

* **Stage 1:** one track, 3 runs. The first two failed in instructive ways: the car became stuck against the wall without ever reversing, then the critic failed to keep up with `gamma = 0.995`. The third run converged at 3M steps.
* **Stage 3:** 19 tracks, friction, LiDAR noise, dead rays, latency, and randomized starts. 20M steps, 64 min. Two previously unseen tracks were successfully completed.
* **Stage 4:** 1–4 cars, opponents sampled from the solo drivers, one pure-pursuit driver, one noisy driver, and frozen copies of the champion itself. The score oscillates, which is normal in self-play; only the league against frozen opponents provides the final verdict.

## What Part 2 Reveals

![contact points over 20 races](docs/media/part2_contacts.png)

Across the four solo drivers: **496 contact steps over 20 races**, with **274 occurring within the first 60 steps**, during the first braking event.

The discriminating test is even more revealing: a solo driver racing against three slower cars hits its grid neighbor at step 7, then stops at a hairpin that it normally takes at 9 m/s when driving alone. This happens simply because the opponents—even when 30 m away—activate neural-network inputs that never received gradients during training.

The LiDAR does not see the other cars, and the training MDP did not contain other cars.

## Reproduce the Results

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install "numpy>=2" "numba>=0.65" scipy pillow pyyaml matplotlib tensorboard \
    "torch>=2" "onnx>=1.16,<2" onnxscript "onnxruntime>=1.19,<2" "gymnasium>=0.29" "stable-baselines3>=2.3"

python tools/smoke_env.py                                   # simulator is running
python tools/verify_submission.py submission                # submission loads
python train.py --stage 1 --steps 3e6 --name trial          # ~6 min on an M3 Pro
python export_onnx.py --ckpt runs/trial/best.zip --out submission/driver1
python tools/evaluate.py --submission submission/driver1 --maps example Budapest
python tools/part2_races.py --races 20                       # Part 2 protocol
python tools/league.py --races 20                            # champion vs. solo drivers
```

Always use `PYTHONDONTWRITEBYTECODE=1` when touching `submission/`; otherwise a `__pycache__` directory may appear there.

On an 18 GB machine with Chrome open, use **8 workers rather than 10**.

## Pitfalls We Encountered

* `simulation/gym/` is picked up as an empty `gym` package, and SB3 reads `gym.__version__` while saving. `env.py` therefore blocks the import.
* `set_map()` rebuilds the LiDAR distance field (~200 ms). Changing tracks on every `reset()` reduces throughput by a factor of 8. Keep the same track for 8 episodes per worker.
* The opponent schema used by the `agent_loader` dry run (`rel_x`, `active`) differs from the simulator schema (`x_rel`, `status`). `features.py` supports both.
* **IMS:** progression alternates between 1.0 / 0.0 after one lap, guaranteeing a DNF. Excluded.
* `--follow` in `viz_replay.py` crashes with multiple cars (**bug in the provided tool**).

## Third-party code

`simulation/` is the school-provided simulator, a fork of `f110_gym` (MIT, see `simulation/LICENSE`).
The track maps under `simulation/maps/` are distributed under GPL-3.0 (see `simulation/maps/LICENSE`).
