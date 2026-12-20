#!/usr/bin/env python3
"""Plot the 2D cross-section of the blockMesh grid (ASCII polyMesh).

Usage: python3 scripts/plot_mesh.py runs/mesh2d_ascii
(the case must have been meshed with writeFormat ascii; see reproduce.sh)
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _list_body(path):
    txt = open(path).read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = txt[txt.index("}", txt.index("FoamFile")) + 1:]
    m = re.search(r"(\d+)\s*\(", txt)
    return int(m.group(1)), txt[m.end():]


def read_points(path):
    n, body = _list_body(path)
    nums = np.array(body[:body.rindex(")")].replace("(", " ").replace(")", " ").split(), float)
    return nums[:3 * n].reshape(n, 3)


def read_faces(path, start, count):
    n, body = _list_body(path)
    faces = re.findall(r"(\d+)\(([^)]*)\)", body)
    return [list(map(int, f[1].split())) for f in faces[start:start + count]]


def main(case):
    pm = os.path.join(case, "constant/polyMesh")
    pts = read_points(os.path.join(pm, "points"))
    btxt = open(os.path.join(pm, "boundary")).read()
    m = re.search(r"front\s*\{[^}]*nFaces\s+(\d+);\s*startFace\s+(\d+);", btxt)
    nf, sf = int(m.group(1)), int(m.group(2))
    faces = read_faces(os.path.join(pm, "faces"), sf, nf)
    polys = [pts[f, :2] for f in faces]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (xl, yl, lw) in zip(axes, [((-10, 20), (-10, 10), 0.15), ((-1.2, 3.2), (-1.5, 1.5), 0.25)]):
        ax.add_collection(PolyCollection(polys, facecolors="none", edgecolors="#1f3b5c", linewidths=lw))
        ax.add_patch(plt.Circle((0, 0), 0.5, color="#888888", zorder=3))
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_aspect("equal")
        ax.set_xlabel("x/D")
        ax.set_ylabel("y/D")
    for xs in (1.06, 1.54, 2.02):
        axes[1].axvline(xs, color="#c0392b", lw=0.8, ls="--")
    axes[0].set_title(f"Full domain: {nf} cells per x-y plane")
    axes[1].set_title("Near wake (dashed: profile stations x/D = 1.06, 1.54, 2.02)")
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "mesh.png")
    fig.savefig(out, dpi=170)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs/mesh2d_ascii"))
