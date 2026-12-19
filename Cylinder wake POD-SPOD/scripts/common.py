"""Shared paths, analysis window and plotting helpers for the scripts."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "case"))

from openfoam_case import T_TRANSIENT, T_END, DT, SNAPSHOT_STEPS  # noqa: E402,F401 (re-exported)

DZ = 0.1                                   # cell thickness in z (pseudo-2D)
WINDOW = dict(xmin=-1.0, xmax=15.0, ymax=3.0)   # wake window used for POD/SPOD
DT_SNAP = DT * SNAPSHOT_STEPS              # 0.2 time units between snapshots

# figure style (static PNG): recessive axes, text inks, fixed series order
INK, INK2, GRID = "#191919", "#666666", "#dddddd"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3


def run_dir(re):
    return os.path.join(ROOT, "runs", f"Re{re:g}")


def data_dir(re):
    d = os.path.join(ROOT, "data", f"Re{re:g}")
    os.makedirs(d, exist_ok=True)
    return d


def fig_path(name):
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    return os.path.join(ROOT, "figures", name)


def save_json(name, obj):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    p = os.path.join(ROOT, "results", name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)
    print("wrote", p)


def load_snapshots(re):
    """Window cell data written by extract_snapshots.py (float32 on disk)."""
    d = data_dir(re)
    g = np.load(os.path.join(d, "grid.npz"))
    t = np.load(os.path.join(d, "t.npy"))
    u = np.load(os.path.join(d, "u.npy"), mmap_mode="r")
    v = np.load(os.path.join(d, "v.npy"), mmap_mode="r")
    wz = np.load(os.path.join(d, "wz.npy"), mmap_mode="r")
    return g["x"], g["y"], g["area"], t, u, v, wz


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 1.6, "legend.frameon": False,
    })


def diverging_cmap():
    """Blue <-> red with a neutral grey midpoint."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "bgr", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#7a1617"])


class GridInterp:
    """Linear interpolation from cell centres to a uniform plotting grid.

    The Delaunay triangulation and barycentric weights are computed once, so
    many fields can be interpolated cheaply. Points inside the cylinder are
    masked. Used for plots only; the decompositions use the cell data.
    """

    def __init__(self, x, y, xlim=(-1.0, 15.0), ylim=(-3.0, 3.0), h=0.025):
        from scipy.sparse import csr_matrix
        from scipy.spatial import Delaunay
        self.xi = np.arange(xlim[0], xlim[1] + h / 2, h)
        self.yi = np.arange(ylim[0], ylim[1] + h / 2, h)
        XI, YI = np.meshgrid(self.xi, self.yi)
        pts = np.column_stack([XI.ravel(), YI.ravel()])
        tri = Delaunay(np.column_stack([x, y]))
        s = tri.find_simplex(pts)
        ok = (s >= 0) & (np.hypot(pts[:, 0], pts[:, 1]) > 0.5)
        T = tri.transform[s[ok]]
        b = np.einsum("ijk,ik->ij", T[:, :2], pts[ok] - T[:, 2])
        bary = np.column_stack([b, 1 - b.sum(axis=1)])
        rows = np.repeat(np.where(ok)[0], 3)
        self.M = csr_matrix((bary.ravel(), (rows, tri.simplices[s[ok]].ravel())),
                            shape=(pts.shape[0], len(x)))
        self.mask = ~ok.reshape(XI.shape)
        self.shape = XI.shape

    def __call__(self, values):
        out = (self.M @ np.asarray(values, dtype=float)).reshape(self.shape)
        return np.ma.array(out, mask=self.mask)

    def show(self, ax, values, vmax=None, cmap=None, title=None):
        import matplotlib.patches as mp
        f = self(values)
        vmax = vmax or float(np.abs(f).max())
        im = ax.imshow(f, origin="lower", extent=(self.xi[0], self.xi[-1], self.yi[0], self.yi[-1]),
                       cmap=cmap or diverging_cmap(), vmin=-vmax, vmax=vmax,
                       interpolation="bilinear")
        ax.add_patch(mp.Circle((0, 0), 0.5, color="#9c9c9c", zorder=3))
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x / D")
        ax.set_ylabel("y / D")
        if title:
            ax.set_title(title, loc="left")
        return im
