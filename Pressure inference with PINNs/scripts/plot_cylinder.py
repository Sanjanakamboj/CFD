"""Figures for the cylinder hidden-pressure demo.

    python scripts/plot_cylinder.py --baseline N1000_noise0_seed0 --noisy N1000_noise0.05_seed0
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow import plotstyle as ps  # noqa: E402
from pinnflow.cylinder import R, WINDOW, load_reference, wall_angle_deg  # noqa: E402

plt = ps.plt
FIG = ROOT / "figures"


def tri(x, y):
    t = Triangulation(x, y)
    xm, ym = x[t.triangles].mean(1), y[t.triangles].mean(1)
    t.set_mask(np.hypot(xm, ym) < R * 1.02)  # do not draw across the cylinder
    return t


def fields_figure(res, ref, tag):
    f = np.load(res / f"{tag}_fields.npz")
    m = json.loads((res / f"{tag}.json").read_text())
    T = tri(ref.x, ref.y)
    p_ref = ref.p - ref.p.mean()
    p_pin = f["p"] - f["p"].mean()
    rows = [
        ("pressure p", p_ref, p_pin, ps.DIV, m["rel_l2_p"]),
        ("streamwise velocity u", ref.u, f["u"], ps.DIV, m["rel_l2_u"]),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(14, 5.6), gridspec_kw={"wspace": 0.42, "hspace": 0.34})
    for r, (name, a, b, cmap, err) in enumerate(rows):
        lim = np.abs(a).max()
        e = np.abs(b - a)
        for c, (val, title, cm, vmin, vmax) in enumerate([
            (a, f"Reference {name} (OpenFOAM)", cmap, -lim, lim),
            (b, f"PINN {name}" + (" - never observed" if r == 0 else ""), cmap, -lim, lim),
            (e, f"|error|, relative L2 = {err:.3f}", ps.SEQ, 0, None),
        ]):
            ax = axs[r, c]
            cs = ax.tricontourf(T, val, levels=40, cmap=cm, vmin=vmin, vmax=vmax if vmax else e.max())
            ax.add_patch(Circle((0, 0), R, facecolor="#bdbdbd", edgecolor=ps.TEXT2, lw=0.6))
            ps.field_axes(ax)
            ax.set_xlim(WINDOW[0], WINDOW[1])
            ax.set_ylim(WINDOW[2], WINDOW[3])
            ax.set_title(title, loc="left", fontsize=9)
            if c == 0:
                ax.set_ylabel("y / D")
            if r == 1:
                ax.set_xlabel("x / D")
            cb = fig.colorbar(cs, ax=ax, fraction=0.03, pad=0.03)
            cb.locator = MaxNLocator(5)
            cb.update_ticks()
        if r == 1:
            xy = f["xy_data"]
            axs[1, 1].plot(xy[:, 0], xy[:, 1], ".", ms=1.6, color=ps.TEXT, alpha=0.6, label=f"{len(xy)} velocity samples")
            axs[1, 1].legend(loc="lower right", fontsize=7.5, markerscale=4, frameon=True, framealpha=0.85)
    note = (f"Re = 40, {m['n_data']} velocity samples, noise {100 * m['noise_frac_Uinf']:g} % of U_inf. "
            "Pressure is compared after removing each field's mean over the window (p is defined up to a constant).")
    fig.suptitle("Hidden-pressure inference: PINN trained on velocity samples + steady Navier-Stokes only",
                 x=0.07, ha="left", fontsize=11)
    fig.text(0.07, 0.005, note, fontsize=8, color=ps.TEXT2)
    fig.savefig(FIG / "cylinder_fields.png")
    plt.close(fig)


def cp_figure(res, ref, tags):
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(6.6, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    th = wall_angle_deg(ref.wall_x, ref.wall_y)
    up = ref.wall_y >= 0
    o = np.argsort(th[up])
    first = np.load(res / f"{tags[0]}_fields.npz")
    cp_ref = first["wall_cp_ref"][up][o]
    ax.plot(th[up][o], cp_ref, color=ps.REF_COLOR, lw=2.4, label="OpenFOAM (reference)")
    axd.axhline(0, color=ps.REF_COLOR, lw=1.2)
    for k, tag in enumerate(tags):
        f = np.load(res / f"{tag}_fields.npz")
        m = json.loads((res / f"{tag}.json").read_text())
        lab = f"PINN, {m['n_data']} samples, noise {100 * m['noise_frac_Uinf']:g} %"
        cp = f["wall_cp_pinn"][up][o]
        ax.plot(th[up][o], cp, color=ps.SERIES[k], lw=1.6, ls="--", label=lab)
        axd.plot(th[up][o], cp - cp_ref, color=ps.SERIES[k], lw=1.4)
    axd.set_xlabel("angle from front stagnation point (deg), upper surface")
    ax.set_ylabel("Cp")
    axd.set_ylabel("Cp(PINN) - Cp(ref)")
    ax.set_xlim(0, 180)
    ax.set_title("Wall pressure coefficient (no pressure data used in training)", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    axd.annotate("reference mesh artefact\n(O-grid block corner)", xy=(45, 0), xytext=(60, 0.6 * axd.get_ylim()[1]),
                 fontsize=7.5, color=ps.TEXT2, arrowprops=dict(arrowstyle="-", color=ps.TEXT2, lw=0.6))
    fig.savefig(FIG / "cylinder_wall_cp.png")
    plt.close(fig)


FAIL = 0.05  # a run whose pressure error exceeds 5 % is counted as failed


def sensitivity_figure(res):
    runs = [json.loads(p.read_text()) for p in res.glob("N*_seed*.json") if "learnnu" not in p.name]
    if not runs:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    # left: error vs number of samples (no noise)
    for ax, key, sel, xlabel, title in [
        (axs[0], "n_data", lambda r: r["noise_frac_Uinf"] == 0, "number of velocity samples N",
         "Error vs number of samples (no noise)"),
        (axs[1], "noise_frac_Uinf", lambda r: r["n_data"] == 1000, "noise standard deviation (% of U_inf)",
         "Error vs noise (N = 1000)"),
    ]:
        groups = defaultdict(list)
        for r in filter(sel, runs):
            groups[r[key]].append(r)
        xs = sorted(groups)
        if not xs:
            continue
        for k, (q, lab) in enumerate([("rel_l2_p", "pressure (never observed)"), ("rel_l2_u", "velocity u")]):
            xv = np.array(xs, float) * (100 if key == "noise_frac_Uinf" else 1)
            mean = np.array([np.mean([r[q] for r in groups[x]]) for x in xs])
            ax.plot(xv, mean, color=ps.SERIES[k], marker="o", ms=5, label=lab)
            for x, xx in zip(xs, xv):
                ys = [r[q] for r in groups[x]]
                ax.plot([xx] * len(ys), ys, "o", ms=3.5, mfc="none", color=ps.SERIES[k], alpha=0.8)
        if key == "n_data":
            # mark sample counts where some seeds fail (pressure error above FAIL)
            for x in xs:
                errs = [r["rel_l2_p"] for r in groups[x]]
                n_fail = sum(e > FAIL for e in errs)
                if n_fail:
                    ax.annotate(f"N = {x}: {n_fail} of {len(errs)} seeds fail", (x, max(errs)),
                                xytext=(8, 0), textcoords="offset points", fontsize=7.5, color=ps.TEXT2,
                                va="center")
        if key == "n_data":
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
    # other sample counts at one noise level (single seeds), on the noise panel
    for k, n in enumerate(sorted({r["n_data"] for r in runs if r["noise_frac_Uinf"] > 0 and r["n_data"] != 1000})):
        pts = [r for r in runs if r["n_data"] == n and r["noise_frac_Uinf"] > 0]
        axs[1].plot([100 * r["noise_frac_Uinf"] for r in pts], [r["rel_l2_p"] for r in pts], marker="^", ls="none",
                    ms=7, color=ps.SERIES[2 + k], label=f"N = {n}")
    tri_h = [h for h in axs[1].get_lines() if h.get_marker() == "^"]
    if tri_h:
        axs[1].legend(handles=tri_h, fontsize=8, loc="upper left", title="pressure, single seed",
                      title_fontsize=8)
    mc = ROOT / "results" / "mesh_convergence.json"
    if mc.exists():
        e_ref = json.loads(mc.read_text())["rel_l2_p"]
        for ax in axs:
            ax.axhline(e_ref, color=ps.TEXT2, lw=0.9, ls="--")
        axs[0].text(60, e_ref * 1.1, "OpenFOAM pressure change, mesh M2 to M3",
                    fontsize=7.5, color=ps.TEXT2, va="bottom")
    axs[0].set_ylabel("relative L2 error in the window")
    axs[0].legend(fontsize=8, loc="upper right")
    fig.text(0.07, -0.03, "Filled markers: mean over seeds; open markers: individual seeds.", fontsize=8,
             color=ps.TEXT2)
    fig.savefig(FIG / "cylinder_sensitivity.png")
    plt.close(fig)


def convergence_figure(res, tag):
    h = np.genfromtxt(res / f"{tag}_history.csv", delimiter=",", names=True, dtype=None, encoding=None)
    m = json.loads((res / f"{tag}.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for k, (q, lab) in enumerate([("loss_data", "velocity data misfit"), ("loss_pde", "Navier-Stokes residual"),
                                  ("loss_wall", "no-slip misfit")]):
        axs[0].semilogy(h["iteration"], h[q], color=ps.SERIES[k], label=lab)
    for k, (q, lab) in enumerate([("rel_l2_p", "pressure (never observed)"), ("rel_l2_u", "u"), ("rel_l2_v", "v")]):
        axs[1].semilogy(h["iteration"], h[q], color=ps.SERIES[k], label=lab)
    for ax in axs:
        ax.axvline(m["adam_iters"], color=ps.TEXT2, lw=0.8, ls=":")
        ax.set_xlabel("iteration")
        ax.legend(fontsize=8)
    axs[0].set_title("Training loss terms (Adam, then L-BFGS after the dotted line)", loc="left")
    axs[1].set_title("Relative L2 error vs OpenFOAM in the window", loc="left")
    fig.savefig(FIG / "cylinder_convergence.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(ROOT / "results" / "cylinder"))
    ap.add_argument("--ref", default=str(ROOT / "data" / "cyl_Re40_M3.npz"))
    ap.add_argument("--baseline", default="N1000_noise0_seed0")
    ap.add_argument("--noisy", nargs="*", default=[])
    a = ap.parse_args()
    ps.apply()
    FIG.mkdir(exist_ok=True)
    res = Path(a.res)
    ref = load_reference(a.ref)
    fields_figure(res, ref, a.baseline)
    cp_figure(res, ref, [a.baseline, *a.noisy])
    convergence_figure(res, a.baseline)
    sensitivity_figure(res)


if __name__ == "__main__":
    main()
