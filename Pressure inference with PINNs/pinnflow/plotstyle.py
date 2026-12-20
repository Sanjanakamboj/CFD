"""Shared figure style: thin marks, recessive axes, a fixed categorical order and
one-hue sequential / two-hue diverging colour maps."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REF_COLOR = "#191919"

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647", "#a51d1e"])


for _cm in (SEQ, DIV):
    if _cm.name not in matplotlib.colormaps:
        matplotlib.colormaps.register(_cm)


def apply():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
    })


def field_axes(ax):
    """Axes for a field map: no grid, equal aspect."""
    ax.grid(False)
    ax.set_aspect("equal")
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
