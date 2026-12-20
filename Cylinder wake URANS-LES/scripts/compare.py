#!/usr/bin/env python3
"""Comparison table and figures: 2D URANS (k-omega SST) and coarse 3D LES (WALE)
at Re = 3900 against published DNS / LES / experimental reference values.

Inputs : results/{urans2d,les3d}_{forces,fields}.{json,npz}  (from analyse_*.py)
         references/reference_values.json                    (literature values)
         results/laminar_context.json                         (optional)
Outputs: results/comparison_table.md, results/summary.json, figures/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
RUNS = {"urans2d": "2D URANS (k-ω SST)", "les3d": "Coarse 3D LES (WALE)"}
COLORS = {"urans2d": "#d1495b", "les3d": "#00798c"}
STATIONS = (1.06, 1.54, 2.02)



def pct(d):
    """Signed percentage, rounded; '0 %' instead of '-0 %', proper minus sign."""
    r = round(d)
    return "0 %" if r == 0 else f"{r:+d} %".replace("-", "−")

def load_json(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def load_npz(name):
    p = os.path.join(RES, name)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def ours():
    out = {}
    for run in RUNS:
        f, g = load_json(f"{run}_forces.json"), load_json(f"{run}_fields.json")
        if f is None:
            continue
        out[run] = dict(
            St=f["St_spectral"], St_upcrossing=f["St_upcrossing"], Cd=f["Cd_mean"], Cl_rms=f["Cl_rms"],
            n_periods=f["n_shedding_periods"], t_avg=f["averaging_time"],
            Cpb=g["Cpb"] if g else f.get("Cpb_probe"),
            Lr=g["Lr_over_D"] if g else None,
            Umin=g["U_centreline_min"] if g else None,
            theta_sep=g["theta_sep_deg"] if g else None)
    return out


METRICS = [  # key, label, format
    ("St", "Strouhal number St", "{:.3f}"),
    ("Cd", "Mean drag coefficient C_D", "{:.3f}"),
    ("Cl_rms", "RMS lift coefficient C_L'", "{:.3f}"),
    ("Cpb", "Base suction −C_pb", "{:.3f}"),
    ("Lr", "Recirculation length L_r/D", "{:.2f}"),
    ("Umin", "Peak mean reverse flow −U_min/U∞ (centreline)", "{:.3f}"),
    ("theta_sep", "Mean separation angle θ_sep (deg)", "{:.1f}"),
]


def fmt_ref(r, fmt):
    s = fmt.format(r["value"])
    if r.get("pm") is not None:
        s += " ± " + fmt.format(r["pm"])
    return s


NEGATIVE = ("Cpb", "Umin")      # tabulated as magnitudes (-C_pb, -U_min)


def table(res, refs):
    src = refs["sources"]
    sgn = {k: (-1.0 if k in NEGATIVE else 1.0) for k, _, _ in METRICS}
    lines = ["| Metric | " + " | ".join(RUNS[r] for r in res) +
             " | Primary reference | " + " | ".join(f"Δ {RUNS[r].split(' (')[0]}" for r in res) +
             " | Other references |",
             "|---" * (3 + 2 * len(res)) + "|"]
    summary = {}
    for key, label, fmt in METRICS:
        entries = [dict(e, value=sgn[key] * e["value"]) for e in refs["metrics"].get(key, [])]
        prim = next((e for e in entries if e["source"] == refs["primary"].get(key)), entries[0] if entries else None)
        row = [label]
        diffs = []
        for r in res:
            v = res[r].get(key)
            v = None if v is None else sgn[key] * v
            row.append(fmt.format(v) if v is not None else "n/a")
            if v is not None and prim is not None:
                d = 100.0 * (v - prim["value"]) / abs(prim["value"])
                diffs.append(pct(d))
                summary.setdefault(key, {})[r] = dict(value=v, diff_pct=d)
            else:
                diffs.append("n/a")
        row.append(f"{fmt_ref(prim, fmt)} ({src[prim['source']]['short']})" if prim else "—")
        row += diffs
        others = [f"{fmt_ref(e, fmt)} ({src[e['source']]['short']})" for e in entries if e is not prim]
        row.append("; ".join(others) if others else "—")
        lines.append("| " + " | ".join(row) + " |")
        if prim:
            summary.setdefault(key, {})["reference"] = dict(value=prim["value"], source=prim["source"])
    return "\n".join(lines), summary


def stress_table(refs):
    ref = refs.get("peak_stresses_lehmkuhl2013")
    if not ref:
        return ""
    names = {"uu_max": "max <u'u'>/U∞²", "vv_max": "max <v'v'>/U∞²", "uv_min": "−min <u'v'>/U∞² (y > 0)"}
    runs = [r for r in RUNS if load_json(f"{r}_fields.json")]
    lines = ["| Quantity | " + " | ".join(f"{RUNS[r]} (x/D, y/D)" for r in runs) +
             " | Lehmkuhl 2013 DNS (x/D, y/D) | " + " | ".join(f"Δ {RUNS[r].split(' (')[0]}" for r in runs) + " |",
             "|---" * (2 + 2 * len(runs)) + "|"]
    for k, lab in names.items():
        sg = -1.0 if k == "uv_min" else 1.0
        rv = dict(ref[k], value=sg * ref[k]["value"])
        row, diffs = [lab], []
        for r in runs:
            p = load_json(f"{r}_fields.json")["peak_stresses"][k]
            pv = sg * p["value"]
            row.append(f"{pv:.3f} ({p['x']:.2f}, {p['y']:+.2f})")
            diffs.append(pct(100 * (pv - rv['value']) / abs(rv['value'])))
        row.append(f"{rv['value']:.3f} ({rv['x']:.2f}, {rv['y']:+.2f})")
        lines.append("| " + " | ".join(row + diffs) + " |")
    return "\n".join(lines)


def fig_forces(res):
    fig, axes = plt.subplots(len(res), 1, figsize=(10, 2.8 * len(res)), squeeze=False)
    for ax, run in zip(axes[:, 0], res):
        d = load_npz(f"{run}_forces.npz")
        t, cd, cl = d["t"], d["cd"], d["cl"]
        m = t > 1.0
        ax.plot(t[m], cd[m], color=COLORS[run], lw=0.7, label="C_D")
        ax.plot(t[m], cl[m], color="#333333", lw=0.5, label="C_L")
        ax.axvspan(float(d["t0"]), float(d["t1"]), color="#999999", alpha=0.12, label="averaging window")
        ax.set_ylabel("coefficient")
        ax.set_title(RUNS[run], loc="left", fontsize=10)
        ax.legend(loc="upper left", fontsize=8, ncol=3)
        ax.set_ylim(-1.8, 2.4)
    axes[-1, 0].set_xlabel("t U∞ / D")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "force_history.png"), dpi=160)
    plt.close(fig)


def fig_spectrum(res, refs):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for run in res:
        d = load_npz(f"{run}_forces.npz")
        f, P = d["f"], d["P"]
        ax.semilogy(f, P / P.max(), color=COLORS[run], label=f"{RUNS[run]}: St = {res[run]['St']:.3f}")
    for e in refs["metrics"]["St"]:
        if e["source"] == refs["primary"]["St"]:
            ax.axvspan(e["value"] - (e.get("pm") or 0), e["value"] + (e.get("pm") or 0), color="#999999", alpha=0.3,
                       label=f"{refs['sources'][e['source']]['short']}: St = {fmt_ref(e, '{:.3f}')}")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(1e-5, 2)
    ax.set_xlabel("f D / U∞")
    ax.set_ylabel("normalised PSD of C_L")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lift_spectrum.png"), dpi=160)
    plt.close(fig)


def ref_curves(refs, kind):
    """Digitised reference curves, if any were added to references/ (see README)."""
    out = []
    for c in refs.get("curves", {}).get(kind, []):
        p = os.path.join(ROOT, "references", c["file"])
        if not os.path.exists(p):
            continue
        rows = []
        for line in open(p):
            try:
                rows.append([float(v) for v in line.strip().split(",")])
            except ValueError:            # comment or header line
                continue
        d = np.array(rows)
        out.append((c, d[np.argsort(d[:, 0])]))
    return out


def fig_centreline(res, refs):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for run in res:
        g = load_npz(f"{run}_fields.npz")
        if g is None:
            continue
        ax.plot(g["xc"], g["centreline"][:, 0], color=COLORS[run], label=RUNS[run])
    for c, d in ref_curves(refs, "centreline"):
        ax.plot(d[:, 0], d[:, 1], c.get("marker", "o"), mfc="none", color="#444444", ms=4, label=c["label"])
    # range of published recirculation lengths (end of the bubble at x = 0.5 + L_r)
    lrs = [e["value"] for e in refs["metrics"].get("Lr", [])]
    if lrs:
        ax.axvspan(0.5 + min(lrs), 0.5 + max(lrs), color="#999999", alpha=0.18,
                   label=f"published L_r/D range {min(lrs):.2f}–{max(lrs):.2f} (Table I refs)")
        prim = next(e for e in refs["metrics"]["Lr"] if e["source"] == refs["primary"]["Lr"])
        ax.plot(0.5 + prim["value"], 0, "v", color="#333333", ms=7,
                label=f"L_r/D = {prim['value']}, {refs['sources'][prim['source']]['short']}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(0.5, 10)
    ax.set_xlabel("x / D")
    ax.set_ylabel("<U> / U∞ on y = 0")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "centreline_velocity.png"), dpi=160)
    plt.close(fig)


def fig_profiles(res, refs):
    cols = {"U": 0, "V": 1, "uu": 3, "uv": 4, "vv": 6}
    labels = {"U": "<U>/U∞", "V": "<V>/U∞", "uu": "<u'u'>/U∞²", "vv": "<v'v'>/U∞²", "uv": "<u'v'>/U∞²"}
    for name, keys in (("profiles_mean_velocity", ("U", "V")), ("profiles_reynolds_stress", ("uu", "vv", "uv"))):
        fig, axes = plt.subplots(len(keys), 3, figsize=(11, 2.9 * len(keys)), squeeze=False, sharey=True)
        for i, k in enumerate(keys):
            for j, xs in enumerate(STATIONS):
                ax = axes[i, j]
                for run in res:
                    g = load_npz(f"{run}_fields.npz")
                    if g is None:
                        continue
                    pr = g[f"profile_{xs:.2f}"]
                    val = pr[:, cols[k]].copy()
                    if run == "urans2d" and k in ("uu", "vv"):
                        val = val + 2.0 / 3.0 * pr[:, 10]      # + modelled part (isotropic 2k/3)
                    ax.plot(val, g["y"], color=COLORS[run], label=RUNS[run])
                for c, d in ref_curves(refs, f"{k}_{xs:.2f}"):
                    ax.plot(d[:, 1], d[:, 0], "o", mfc="none", color="#444444", ms=3, label=c["label"])
                ax.set_ylim(-2.5, 2.5)
                ax.axvline(0, color="k", lw=0.4)
                if i == 0:
                    ax.set_title(f"x/D = {xs}")
                if j == 0:
                    ax.set_ylabel("y / D")
                ax.set_xlabel(labels[k])
        axes[0, -1].legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=160)
        plt.close(fig)


def fig_cp(res, refs):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for run in res:
        g = load_npz(f"{run}_fields.npz")
        if g is None:
            continue
        ax.plot(g["phi"], g["cp"], color=COLORS[run], label=RUNS[run])
    for c, d in ref_curves(refs, "cp"):
        ax.plot(d[:, 0], d[:, 1], "o", mfc="none", color="#444444", ms=4, label=c["label"])
    cpbs = [e["value"] for e in refs["metrics"].get("Cpb", [])]
    if cpbs:
        lo, hi = min(cpbs), max(cpbs)
        ax.errorbar(178, 0.5 * (lo + hi), yerr=0.5 * (hi - lo), fmt="s", color="#333333", ms=5, capsize=4,
                    label=f"published C_pb range {lo:.2f} to {hi:.2f} ({len(cpbs)} refs)")
    ax.set_xlim(0, 180)
    ax.set_xlabel("angle from front stagnation point φ (deg)")
    ax.set_ylabel("<C_p>")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pressure_coefficient.png"), dpi=160)
    plt.close(fig)


def main():
    refs = json.load(open(os.path.join(ROOT, "references", "reference_values.json")))
    res = ours()
    tab, summary = table(res, refs)
    lam = load_json("laminar_context.json")
    stab = stress_table(refs)
    with open(os.path.join(RES, "comparison_table.md"), "w") as fh:
        fh.write(tab + "\n\n" + stab + "\n")
    print(stab)
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(dict(ours=res, comparison=summary, laminar_context=lam), fh, indent=2)
    print(tab)
    os.makedirs(FIG, exist_ok=True)
    fig_forces(res)
    fig_spectrum(res, refs)
    fig_centreline(res, refs)
    fig_profiles(res, refs)
    fig_cp(res, refs)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
