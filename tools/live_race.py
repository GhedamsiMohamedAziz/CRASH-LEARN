"""live_race.py — watch a race while the simulator computes it.

    python tools/live_race.py                                  # submission/, 4 cars, example map
    python tools/live_race.py --map Spa --num-cars 4 --follow 0
    python tools/live_race.py --follow 1 --lidar             # no --map: pick from a numbered list
    python tools/live_race.py --submission submission/champion --num-cars 1 --lidar

Loads the agents exactly like the tournament (agent_loader), steps the
simulator at 20 Hz inside a matplotlib animation, and draws the map, the
cars, an optional LiDAR fan for the followed car, and a live leaderboard.

Keys: Space pause/resume · F toggle follow · 0-3 follow that car · R reset
view · +/- change speed factor · Q quit.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SIM = os.path.join(_ROOT, "simulation")
sys.path.insert(0, _SIM)
sys.dont_write_bytecode = True

import env_simulation as S  # noqa: E402
from agent_loader import discover_and_load_submissions  # noqa: E402

CAR_L, CAR_W = 0.58, 0.31
COLORS = ["#e53935", "#1e88e5", "#43a047", "#fb8c00"]


def load_map_image(name):
    if name in (None, "example"):
        base, stem = os.path.join(_SIM, "maps", "examples"), "example_map"
    else:
        base, stem = os.path.join(_SIM, "maps", name), f"{name}_map"
    cfg = yaml.safe_load(open(os.path.join(base, stem + ".yaml")))
    img = np.array(Image.open(os.path.join(base, stem + ".png")))
    res, (ox, oy, _) = cfg["resolution"], cfg["origin"]
    h, w = img.shape[:2]
    return img, [ox, ox + w * res, oy, oy + h * res]


def choose_map(arg):
    """Resolve --map (name or number) or ask interactively."""
    maps = ["example"] + [m for m in S.get_available_maps() if m != "Mexico City"]
    if arg is not None:
        if arg.isdigit() and 0 <= int(arg) < len(maps):
            return maps[int(arg)]
        if arg in maps:
            return arg
        sys.exit(f"unknown map '{arg}'. Choices: {', '.join(maps)}")
    cols = 3
    print("Circuits disponibles :")
    for i in range(0, len(maps), cols):
        print("   " + "".join(f"{j:2d}. {maps[j]:<16s}" for j in range(i, min(i + cols, len(maps)))))
    while True:
        raw = input(f"Circuit [0 = example] : ").strip()
        if raw == "":
            return maps[0]
        if raw.isdigit() and 0 <= int(raw) < len(maps):
            return maps[int(raw)]
        if raw in maps:
            return raw
        print("  choix invalide")


def car_vertices(x, y, th):
    c, s = math.cos(th), math.sin(th)
    pts = [(CAR_L / 2, CAR_W / 2), (CAR_L / 2, -CAR_W / 2), (-CAR_L / 2, -CAR_W / 2), (-CAR_L / 2, CAR_W / 2)]
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in pts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=os.path.join(_ROOT, "submission"))
    ap.add_argument("--num-cars", type=int, default=4)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--map", default=None, help="circuit name or number; omit to pick from a list")
    ap.add_argument("--follow", type=int, default=-1, help="car index to follow (-1 = whole track)")
    ap.add_argument("--window", type=float, default=12.0, help="follow window half-size (m)")
    ap.add_argument("--lidar", action="store_true", help="draw the followed car's LiDAR")
    ap.add_argument("--speed", type=float, default=1.0, help="speed factor")
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--frames", type=int, default=0, help="headless test: run N frames and exit")
    a = ap.parse_args()

    import matplotlib
    if a.frames:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    a.map = choose_map(a.map)
    if a.map != "example":
        S.set_map(a.map)
    n = max(1, min(a.num_cars, 4))
    loaded = discover_and_load_submissions(a.submission, max_teams=n)
    if len(loaded) == 1 and n > 1:
        cls = type(loaded[0][1])
        loaded = [(f"{loaded[0][0]}_{i}", cls()) for i in range(n)]
    agents = [ag for _, ag in loaded[:n]]
    names = [nm for nm, _ in loaded[:n]]
    n = len(agents)
    S.reset(num_cars=n)
    sim = S._get_sim()

    img, extent = load_map_image(a.map)
    fig = plt.figure(figsize=(14, 8), facecolor="black")
    ax = fig.add_axes([0.28, 0.02, 0.71, 0.96])
    ax.set_facecolor("black")
    ax.imshow(img, cmap="gray", extent=extent, origin="upper")
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    full_lim = (ax.get_xlim(), ax.get_ylim())
    polys, trails, trail_xy = [], [], []
    for i in range(n):
        p = Polygon(car_vertices(0, 0, 0), closed=True, fc=COLORS[i], ec="white", lw=0.8, zorder=5)
        ax.add_patch(p); polys.append(p)
        (t,) = ax.plot([], [], "-", color=COLORS[i], lw=1.0, alpha=0.5, zorder=4)
        trails.append(t); trail_xy.append([])
    lidar_lc = LineCollection([], colors="#00e5ff", linewidths=0.4, alpha=0.5, zorder=3)
    ax.add_collection(lidar_lc)
    hud = fig.text(0.01, 0.98, "", va="top", ha="left", family="monospace", fontsize=9, color="white")

    state = {"step": 0, "playing": True, "follow": a.follow, "speed": a.speed, "done": False,
             "t0": time.perf_counter(), "obs": [S.get_obs(i) for i in range(n)], "info": {},
             "calc": np.zeros(n)}

    def sim_step():
        obs, info = state["obs"], state["info"]
        for i in range(n):
            if info and info["agent_status"][i] != 1:
                continue
            t0 = time.perf_counter()
            try:
                spd, st = agents[i].predict(obs[i], info)
            except Exception:
                spd, st = 0.0, 0.0
            state["calc"][i] = (time.perf_counter() - t0) * 1e3
            S.apply_action(i, float(spd), float(st))
        S.simulation_step()
        state["info"] = S.get_step_info()
        state["obs"] = [S.get_obs(i) for i in range(n)]
        state["step"] += 1
        for i in range(n):
            st_ = sim._sim.agents[i].state
            if state["info"]["agent_status"][i] == 1:
                trail_xy[i].append((st_[0], st_[1]))
        finished = all(state["info"]["agent_status"][i] != 1 or sim._lap_count[i] >= a.laps for i in range(n))
        if finished or state["step"] >= a.max_steps:
            state["done"] = True

    def draw():
        info = state["info"]
        for i in range(n):
            st_ = sim._sim.agents[i].state
            active = bool(info) and info["agent_status"][i] == 1 and st_[0] < 5000
            polys[i].set_visible(active)
            if active:
                polys[i].set_xy(car_vertices(st_[0], st_[1], st_[4]))
            if trail_xy[i]:
                xy = np.array(trail_xy[i][-400:])
                trails[i].set_data(xy[:, 0], xy[:, 1])
        f = state["follow"]
        if 0 <= f < n and info and info["agent_status"][f] == 1:
            st_ = sim._sim.agents[f].state
            ax.set_xlim(st_[0] - a.window, st_[0] + a.window)
            ax.set_ylim(st_[1] - a.window, st_[1] + a.window)
            if a.lidar:
                scan = state["obs"][f]["lidar"]
                angs = st_[4] + np.linspace(-np.pi, np.pi, len(scan), endpoint=False)
                segs = [[(st_[0], st_[1]), (st_[0] + d * math.cos(t), st_[1] + d * math.sin(t))] for d, t in zip(scan, angs)]
                lidar_lc.set_segments(segs)
        else:
            lidar_lc.set_segments([])
        lines = [f"step {state['step']:5d}   t = {state['step'] * 0.05:6.2f} s   x{state['speed']:.1f}"
                 f"{'' if state['playing'] else '   PAUSED'}{'   FINISHED' if state['done'] else ''}", ""]
        if info:
            order = sorted(range(n), key=lambda i: info["ranks"][i])
            lines.append("CLASSEMENT")
            for i in order:
                stt = {0: "DNF", 1: "   ", 2: "FIN"}[info["agent_status"][i]]
                lt = info["lap_times"][i]
                lines.append(f" {info['ranks'][i]}. {names[i]:10s} L{sim._lap_count[i]} {stt}  best {min(lt):5.1f}s" if lt else
                             f" {info['ranks'][i]}. {names[i]:10s} L{sim._lap_count[i]} {stt}")
            lines.append("")
            for i in range(n):
                o = state["obs"][i]
                lines.append(f"{names[i]:10s} v {o['velocity']:+5.2f} m/s  steer {o['steering']:+.3f}  "
                             f"prog {o['progress']:.3f}  calc {state['calc'][i]:.2f} ms")
        hud.set_text("\n".join(lines))
        return polys + trails + [lidar_lc, hud]

    def on_key(ev):
        k = ev.key
        if k == " ":
            state["playing"] = not state["playing"]
        elif k in ("f", "F"):
            state["follow"] = -1 if state["follow"] >= 0 else max(0, a.follow)
            if state["follow"] < 0:
                ax.set_xlim(*full_lim[0]); ax.set_ylim(*full_lim[1])
        elif k in "0123" and int(k) < n:
            state["follow"] = int(k)
        elif k in ("r", "R"):
            state["follow"] = -1; ax.set_xlim(*full_lim[0]); ax.set_ylim(*full_lim[1])
        elif k in ("+", "="):
            state["speed"] = min(8.0, state["speed"] * 2)
        elif k == "-":
            state["speed"] = max(0.125, state["speed"] / 2)
        elif k in ("q", "Q"):
            plt.close(fig)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)

    def frame(_):
        if state["playing"] and not state["done"]:
            for _ in range(max(1, int(round(state["speed"])))):
                sim_step()
                if state["done"]:
                    break
        return draw()

    interval = max(1, int(50 / min(1.0, a.speed)))
    ani = FuncAnimation(fig, frame, interval=interval, blit=False, cache_frame_data=False)  # noqa: F841
    if a.frames:
        for k in range(a.frames):
            frame(k)
        fig.savefig(os.path.join(_ROOT, "runs", "live_race_test.png"), dpi=80)
        print(f"headless: {state['step']} steps simulated, ranks {state['info']['ranks']}")
    else:
        plt.show()
    S.close()


if __name__ == "__main__":
    main()
