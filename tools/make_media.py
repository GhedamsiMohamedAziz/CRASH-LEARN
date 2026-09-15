"""make_media.py — GIFs and screenshots for the README from a recorder .npz.

    python tools/make_media.py runs/demo_race.npz --out docs/media
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SIM = os.path.join(_ROOT, "simulation")
COLORS = ["#e53935", "#1e88e5", "#43a047", "#fb8c00"]


def map_image(name):
    if name in ("None", "example", None):
        base, stem = os.path.join(_SIM, "maps", "examples"), "example_map"
    else:
        base, stem = os.path.join(_SIM, "maps", name), f"{name}_map"
    cfg = yaml.safe_load(open(os.path.join(base, stem + ".yaml")))
    img = np.array(Image.open(os.path.join(base, stem + ".png")))
    res, (ox, oy, _) = cfg["resolution"], cfg["origin"]
    h, w = img.shape[:2]
    return img, [ox, ox + w * res, oy, oy + h * res]


def car(x, y, th, L=0.58, W=0.31):
    c, s = math.cos(th), math.sin(th)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in
            [(L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)]]


def render(d, out, follow, every, fps, size, window, max_frames, xlim=None, ylim=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    P, st, names, lc = d["poses"], d["status"], [str(n) for n in d["team_names"]], d["lap_count"]
    T, n = P.shape[:2]
    img, ext = map_image(str(d["map_name"]))
    fig, ax = plt.subplots(figsize=(size / 100, size / 100), dpi=100, facecolor="black")
    ax.set_position([0, 0, 1, 1]); ax.set_facecolor("black")
    ax.imshow(img, cmap="gray", extent=ext, origin="upper"); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if xlim: ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    polys = [Polygon(car(0, 0, 0), closed=True, fc=COLORS[i], ec="white", lw=0.6, zorder=5) for i in range(n)]
    for p in polys: ax.add_patch(p)
    trails = [ax.plot([], [], "-", color=COLORS[i], lw=1, alpha=0.6)[0] for i in range(n)]
    txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", color="white", family="monospace", fontsize=9,
                  bbox=dict(fc="black", alpha=0.6, ec="none"))
    frames = []
    steps = list(range(0, T, every))[:max_frames]
    for t in steps:
        for i in range(n):
            active = st[t, i] == 1 and P[t, i, 0] < 5000
            polys[i].set_visible(active)
            if active: polys[i].set_xy(car(*P[t, i]))
            a = np.flatnonzero((st[:t + 1, i] == 1) & (P[:t + 1, i, 0] < 5000))[-300:]
            trails[i].set_data(P[a, i, 0], P[a, i, 1])
        if follow >= 0 and st[t, follow] == 1 and P[t, follow, 0] < 5000:
            ax.set_xlim(P[t, follow, 0] - window, P[t, follow, 0] + window)
            ax.set_ylim(P[t, follow, 1] - window, P[t, follow, 1] + window)
        txt.set_text(f"t = {t * 0.05:5.1f} s\n" + "\n".join(
            f"{names[i]:9s} L{lc[t, i]} {'DNF' if st[t, i] == 0 else 'FIN' if st[t, i] == 2 else ''}" for i in range(n)))
        fig.canvas.draw()
        frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("P", palette=Image.ADAPTIVE, colors=64))
    plt.close(fig)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"{out}: {len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", default=os.path.join(_ROOT, "docs", "media"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = np.load(a.npz)
    render(d, os.path.join(a.out, "race_follow.gif"), follow=0, every=3, fps=8, size=480, window=9, max_frames=260)
    render(d, os.path.join(a.out, "race_full.gif"), follow=-1, every=4, fps=8, size=560, window=0, max_frames=300,
           xlim=(-60, 15), ylim=(-25, 35))
