"""Local (parallel-flow) stability of the time-averaged laminar cylinder wake
at Re_D = 100, station by station: a LOCAL analysis of the mean flow (cf. the
global mean-flow analysis of Barkley 2006).

Input (read-only): an .npz with cell-centre arrays x, y (units of D) and the
time-averaged streamwise velocity Ux (units of U_inf), e.g. written by the
POD/SPOD project.  Optional keys: Re, St (measured shedding Strouhal number).

For each station x0 the mean profile U(y) is extracted, symmetrised and
smoothed (lsr.meanflow), the LNS operator is built at Re_D, and we compute
  * the temporal growth of the least-stable sinuous mode over real alpha;
  * the absolute frequency omega_0(x0) (saddle point of omega(alpha)) with a
    Briggs-Bers pinch check.
Saddles are continued station to station OUTWARD from a seed station
(default: the first station given), optionally from a supplied guess.

Summary quantities (pinching saddles only):
  * x_ca: downstream end of the absolutely unstable region (omega_0,i = 0,
    linear interpolation between stations);
  * St_0 = omega_0,r / 2 pi over the absolutely unstable region;
  * leading-order global-mode frequency omega_g = omega_0(X_s), dw0/dX(X_s) = 0
    (Chomaz, Huerre & Redekopp 1991), from cubic and quartic polynomial fits
    of omega_0(x) analytically continued to complex X.
The measured shedding St is only compared with, never fitted.

Usage: python3 scripts/04_cylinder_mean_flow.py path/to/mean_field.npz --st 0.17063 \
          [--stations ...] [--seed 1.25] [--guess ar,ai,wr,wi] [--N 96] [--Y 8]
          [--grid mapped|interval] [--L 1.0] [--tag T]
Outputs: results/cylinder_mean_flow{_T}.json, figures/fig09_cylinder_mean_flow{_T}.png
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lsr.meanflow import MeanField, lns_at_station, most_unstable_sinuous  # noqa: E402
from lsr.plotstyle import C, TEXT2, plt  # noqa: E402


def local_params(spl, Y):
    """Velocity ratio Lam = (Uc - Uinf)/(Uc + Uinf) and half-width b (where
    U = (Uc + Uinf)/2) of a symmetric wake profile."""
    yy = np.linspace(0, Y, 2001)
    u = spl(yy)
    Uc, Uinf = u[0], u[-1]
    Ubar = 0.5 * (Uc + Uinf)
    k = np.argmax(u >= Ubar) if Uc < Uinf else np.argmax(u <= Ubar)
    return (Uc - Uinf) / (Uc + Uinf), yy[k], Uc, Uinf


def bubble_closure(field, x_lo=0.55, x_hi=6.0):
    """Downstream end of the mean recirculation bubble: centreline U = 0."""
    xs = np.linspace(x_lo, x_hi, 2000)
    uc = field.interp(xs, 0 * xs)
    i = np.where((uc[:-1] < 0) & (uc[1:] >= 0))[0]
    if len(i) == 0:
        return None
    i = i[-1]
    return float(xs[i] - uc[i] * (xs[i + 1] - xs[i]) / (uc[i + 1] - uc[i]))


def station(field, x0, Re, N, Y, guess, grid="mapped", L=1.0):
    l, g, U = lns_at_station(field, x0, Re, N=N, Y=Y, grid=grid, L=L)
    spl = field.profile(x0, Y)
    Lam, b, Uc, Uinf = local_params(spl, Y)
    alphas = np.linspace(0.1, 4.0, 40)
    wt = most_unstable_sinuous(l, alphas)
    k = int(np.argmax(wt.imag))
    row = {"x": x0, "Lam": Lam, "b": b, "Uc": Uc, "Uinf": Uinf,
           "temporal_max_omega_i": float(wt[k].imag), "alpha_at_max": float(alphas[k]),
           "omega_r_at_max": float(wt[k].real)}
    if guess is None:  # Monkewitz-profile scaling as a first guess
        Ub = 0.5 * (Uc + Uinf)
        guess = ((1.0 - 0.8j) / b, (0.98 + 0.05j) * Ub / b)
    new_guess = guess
    try:
        a0, w0 = l.saddle(*guess)
        row.update({"alpha0": [a0.real, a0.imag], "omega0": [w0.real, w0.imag],
                    "St0": w0.real / (2 * np.pi)})
        try:
            top = max(wt.imag.max(), 0.0) + 0.3
            _, ok = l.pinch_check(a0, w0, omega_i_top=top)
            row["is_pinch"] = bool(ok)
        except RuntimeError:
            row["is_pinch"] = None
        new_guess = (a0, w0)
    except RuntimeError as e:
        row["saddle_error"] = str(e)
    print({k_: (np.round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()},
          flush=True)
    yy = np.linspace(-3, 3, 601)  # smooth profile for plotting
    return row, (yy, spl(yy)), new_guess


def summarise(rows):
    ok = [r for r in rows if "omega0" in r and r.get("is_pinch")]
    out = {}
    if not ok:
        return out
    x = np.array([r["x"] for r in ok])
    w = np.array([r["omega0"][0] + 1j * r["omega0"][1] for r in ok])
    au = x[w.imag > 0]
    out["absolutely_unstable_stations"] = au.tolist()
    imax = int(np.argmax(w.imag))
    out["max_absolute_growth"] = {"x": float(x[imax]), "omega0": [w[imax].real, w[imax].imag],
                                  "St0": float(w[imax].real / (2 * np.pi))}
    if len(au):
        out["St0_range_absolutely_unstable"] = [float(w[w.imag > 0].real.min() / (2 * np.pi)),
                                                float(w[w.imag > 0].real.max() / (2 * np.pi))]
    cross = np.where((w.imag[:-1] > 0) & (w.imag[1:] <= 0))[0]
    if len(cross):
        i = cross[-1]
        f = w.imag[i] / (w.imag[i] - w.imag[i + 1])
        out["x_ca"] = float(x[i] + f * (x[i + 1] - x[i]))
        out["St0_at_x_ca"] = float((w.real[i] + f * (w.real[i + 1] - w.real[i])) / (2 * np.pi))
    # complex-X saddle of omega_0(X) from polynomial fits over the stations up
    # to the first convectively unstable one past x_ca (plus one more)
    m = x <= (out.get("x_ca", x.max()) + 0.6)
    fits = []
    for deg in (3, 4):
        if m.sum() > deg + 1:
            p = np.polyfit(x[m], w[m], deg)
            r = np.roots(np.polyder(p))
            Xs = r[np.argmin(np.abs(r - x[imax]))]
            wg = np.polyval(p, Xs)
            fits.append({"deg": deg, "X_s": [Xs.real, Xs.imag], "omega_g": [wg.real, wg.imag],
                         "St_g": float(wg.real / (2 * np.pi))})
    out["global_mode_estimate"] = {"stations_used": x[m].tolist(), "fits": fits}
    return out


def figure(rows, profiles, St_meas, Re, x_r, summ, path):
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 3.8))
    show = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    k_ = 0
    for x0 in show:
        if x0 not in profiles:
            continue
        yy, U = profiles[x0]
        ax[0].plot(U, yy, color=C[k_], lw=2, label=f"x/D = {x0:g}")
        k_ += 1
    ax[0].axvline(0, color=TEXT2, lw=0.8)
    ax[0].set(xlabel=r"$\bar u / U_\infty$", ylabel="y / D", title="(a) time-averaged profiles")
    ax[0].legend(fontsize=8, loc="lower left")

    good = [r for r in rows if "omega0" in r and r.get("is_pinch")]
    bad = [r for r in rows if "omega0" in r and not r.get("is_pinch")]
    # lines are broken (NaN) at stations whose saddle failed the pinch check
    allr = [r for r in rows if "omega0" in r]
    xl = [r["x"] for r in allr]
    wi_l = [r["omega0"][1] if r.get("is_pinch") else np.nan for r in allr]
    st_l = [r["St0"] if r.get("is_pinch") else np.nan for r in allr]
    ax[1].axhline(0, color=TEXT2, lw=0.8)
    ax[1].plot(xl, wi_l, "-", color=C[0], lw=2)
    ax[1].plot([r["x"] for r in good], [r["omega0"][1] for r in good], "o", color=C[0], ms=6,
               label=r"$\omega_{0,i}$ (pinch check passed)")
    if bad:
        ax[1].plot([r["x"] for r in bad], [r["omega0"][1] for r in bad], "o", mfc="none",
                   mec=C[0], ms=7, label="saddle failed pinch check")
    if x_r is not None:
        ax[1].axvline(x_r, color=C[2], lw=1.5, ls="--", label=f"end of mean bubble, x/D = {x_r:.2f}")
    if "x_ca" in summ:
        ax[1].plot([summ["x_ca"]], [0], "D", color=C[1], ms=7,
                   label=f"$\\omega_{{0,i}} = 0$ at x/D = {summ['x_ca']:.2f}")
    ax[1].set(xlabel="x / D", ylabel=r"absolute growth rate $\omega_{0,i}\,D/U_\infty$",
              title=f"(b) local absolute growth, Re = {Re:g}")
    ax[1].legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=1.0, edgecolor="none")

    # panel (c): the stations used for the global-mode fit (near wake only)
    xfit = summ.get("global_mode_estimate", {}).get("stations_used") or xl
    sel = [k for k, x in enumerate(xl) if x <= max(xfit) + 1e-9]
    good = [r for r in good if r["x"] <= max(xfit) + 1e-9]
    au = [r for r in good if r["omega0"][1] > 0]
    cu = [r for r in good if r["omega0"][1] <= 0]
    ax[2].plot([xl[k] for k in sel], [st_l[k] for k in sel], "-", color=C[0], lw=2)
    ax[2].plot([r["x"] for r in au], [r["St0"] for r in au], "o", color=C[0], ms=6,
               label=r"St$_0$, absolutely unstable")
    ax[2].plot([r["x"] for r in cu], [r["St0"] for r in cu], "o", mfc="white", mec=C[0], ms=6,
               label=r"St$_0$, convectively unstable")
    if St_meas is not None:
        ax[2].axhline(St_meas, color=C[1], ls="--", lw=1.5, label=f"shedding St (same DNS) = {St_meas:.4f}")
    fits = summ.get("global_mode_estimate", {}).get("fits", [])
    if fits:
        f3 = fits[0]
        ax[2].plot([f3["X_s"][0]], [f3["St_g"]], "*", color=C[3], ms=13,
                   label=f"global-mode estimate St$_g$ = {f3['St_g']:.4f}")
    ax[2].set(xlabel="x / D", ylabel=r"St$_0 = \omega_{0,r}/2\pi$",
              title="(c) local absolute frequency")
    lo = min([r["St0"] for r in good] + [St_meas or 1]) - 0.004
    hi = max([r["St0"] for r in good] + [St_meas or 0]) + 0.004
    ax[2].set_ylim(lo, hi)
    ax[2].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--st", type=float, default=None, help="measured shedding St")
    ap.add_argument("--re", type=float, default=None)
    ap.add_argument("--stations", type=str,
                    default="0.75,0.875,1.0,1.125,1.25,1.375,1.5,1.625,1.75,1.875,2.0,2.25,2.5,3.0,4.0")
    ap.add_argument("--seed", type=float, default=None, help="station to start continuation from")
    ap.add_argument("--guess", type=str, default=None, help="alpha_r,alpha_i,omega_r,omega_i at seed")
    ap.add_argument("--N", type=int, default=96)
    ap.add_argument("--Y", type=float, default=8.0)
    ap.add_argument("--grid", type=str, default="mapped", choices=["mapped", "interval"])
    ap.add_argument("--L", type=float, default=1.0, help="mapping parameter (grid=mapped)")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figure from the saved JSON (no stability solves)")
    args = ap.parse_args()
    t0 = time.time()
    d = np.load(args.npz)
    Re = args.re if args.re is not None else float(d["Re"]) if "Re" in d else 100.0
    St_meas = args.st if args.st is not None else (float(d["St"]) if "St" in d else None)
    field = MeanField(d["x"], d["y"], d["Ux"])
    stations = sorted(float(s) for s in args.stations.split(","))
    seed = args.seed if args.seed is not None else stations[0]
    if seed not in stations:
        stations = sorted(stations + [seed])
    guess = None
    if args.guess:
        ar, ai, wr, wi = (float(v) for v in args.guess.split(","))
        guess = (ar + 1j * ai, wr + 1j * wi)

    tag = f"_{args.tag}" if args.tag else ""
    if args.replot:
        out = json.loads((ROOT / "results" / f"cylinder_mean_flow{tag}.json").read_text())
        yy = np.linspace(-3, 3, 601)
        prof = {r["x"]: (yy, field.profile(r["x"], out["grid"]["Y"])(yy)) for r in out["stations"]}
        figure(out["stations"], prof, St_meas, Re, out["bubble_closure_x"], out["summary"],
               ROOT / "figures" / f"fig09_cylinder_mean_flow{tag}.png")
        return

    rows, profiles = {}, {}
    gk = {"grid": args.grid, "L": args.L}
    row, prof, g_seed = station(field, seed, Re, args.N, args.Y, guess, **gk)
    rows[seed], profiles[seed] = row, prof
    for branch in ([s for s in stations if s > seed], [s for s in stations if s < seed][::-1]):
        g_ = g_seed
        for x0 in branch:
            row, prof, g_ = station(field, x0, Re, args.N, args.Y, g_, **gk)
            rows[x0], profiles[x0] = row, prof
    rows = [rows[s] for s in stations]

    x_r = bubble_closure(field)
    summ = summarise(rows)
    out = {"input": pathlib.Path(args.npz).name, "Re_D": Re, "St_measured": St_meas,
           "grid": {"N": args.N, "Y": args.Y, "kind": args.grid, "L": args.L}, "seed_station": seed,
           "bubble_closure_x": x_r, "summary": summ, "stations": rows,
           "runtime_s": time.time() - t0}
    (ROOT / "results" / f"cylinder_mean_flow{tag}.json").write_text(json.dumps(out, indent=2))
    figure(rows, profiles, St_meas, Re, x_r, summ,
           ROOT / "figures" / f"fig09_cylinder_mean_flow{tag}.png")
    print(json.dumps({"bubble_closure_x": x_r, **summ}, indent=1))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
