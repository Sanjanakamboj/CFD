"""Model wake (Monkewitz 1988 family): temporal and spatial growth of the
sinuous mode, most unstable frequency, and absolute/convective transition
(saddle point + Briggs-Bers pinch check).

U(y) = 1 - Lam + 2 Lam F(y),  F = 1/(1 + sinh^{2N}(y asinh 1)),
velocities scaled by Ubar = (U_c + U_inf)/2, lengths by the half-width b.
Re = Ubar b / nu (viscous cases).  Frequencies omega in units of Ubar/b;
St_2b = f (2b) / U_inf = omega / (pi (1 - Lam)).

Outputs: results/wake.json, figures/fig04_wake_growth.png,
figures/fig05_wake_absolute.png
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lsr.cheb import Grid  # noqa: E402
from lsr.plotstyle import C, TEXT2, plt  # noqa: E402
from lsr.profiles import monkewitz_wake  # noqa: E402
from lsr.stability import LocalStability  # noqa: E402

NG, LG = 128, 2.0


def solver(Lam, N=1, Re=None, NG=NG, L=LG):
    g = Grid(NG, "infinite", L=L)
    U, _, Upp = monkewitz_wake(g.y_finite, Lam, N)
    return LocalStability(g, U, Upp, Re=Re)


def St(omega, Lam):
    return omega / (np.pi * (1.0 - Lam))


def temporal_curve(s, alphas):
    return np.array([s.least_stable(a, parity="even") for a in alphas])


def temporal_max(s, lo=0.5, hi=1.1):
    r = minimize_scalar(lambda a: -s.least_stable(a, parity="even").imag,
                        bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    return r.x, s.least_stable(r.x, parity="even")


def spatial_branch(s, oms, a_start):
    out = []
    a_prev = s.spatial_newton(oms[0], a_start, omega_ref=s.track(a_start, oms[0]))
    out.append(a_prev)
    a_pp, om_prev = None, oms[0]
    for om in oms[1:]:
        guess = a_prev if a_pp is None else 2 * a_prev - a_pp
        a = s.spatial_newton(om, guess, omega_ref=s.track(guess, om_prev))
        if -a.imag < 0.01:  # stop before the (singular) inviscid neutral point
            break
        out.append(a)
        a_pp, a_prev, om_prev = a_prev, a, om
    return np.array(out)


def spatial_max(s, om_guess, a_guess, half=0.25):
    st = {"a": a_guess}

    def f(om):
        st["a"] = s.spatial_newton(om, st["a"], omega_ref=s.track(st["a"], om))
        return st["a"].imag

    r = minimize_scalar(f, bounds=(om_guess - half, om_guess + half),
                        method="bounded", options={"xatol": 1e-9})
    return r.x, s.spatial_newton(r.x, st["a"], omega_ref=s.track(st["a"], r.x))


def saddle_sweep(Lams, N=1, Re=None, a0=1.09 - 0.75j, w0=0.98 + 0.09j, NG=NG):
    res = []
    a, w = a0, w0
    for Lam in Lams:
        s = solver(Lam, N, Re, NG=NG)
        a, w = s.saddle(a, w)
        res.append((Lam, a, w))
    return res


def critical_Lam(sweep, N=1, Re=None, NG=NG):
    lams = np.array([t[0] for t in sweep])
    wi = np.array([t[2].imag for t in sweep])
    k = np.where(np.sign(wi[:-1]) != np.sign(wi[1:]))[0][0]

    def f(Lam):
        _, a0, w0 = min(sweep, key=lambda t: abs(t[0] - Lam))
        return solver(Lam, N, Re, NG=NG).saddle(a0, w0)[1].imag

    Lc = brentq(f, lams[k], lams[k + 1], xtol=1e-9)
    _, a0, w0 = min(sweep, key=lambda t: abs(t[0] - Lc))
    a_c, w_c = solver(Lc, N, Re, NG=NG).saddle(a0, w0)
    return Lc, a_c, w_c


def main():
    t0 = time.time()
    out = {"grid": {"N": NG, "L": LG}, "profile": "Monkewitz (1988) family",
           "scales": "Ubar=(Uc+Uinf)/2, half-width b; St_2b = f 2b/U_inf"}

    # ---------------- temporal growth (inviscid + viscous) -------------
    alphas = np.linspace(0.02, 1.55, 78)  # inviscid near-neutral end omitted
    temporal = {}
    for Lam in (-0.5, -0.8, -1.0, -1.2):
        s = solver(Lam)
        am, wm = temporal_max(s)
        temporal[Lam] = {"curve": temporal_curve(s, alphas), "alpha_max": am, "omega_max": wm}
    s_vis = solver(-1.0, Re=100.0)
    am_v, wm_v = temporal_max(s_vis)
    curve_vis = temporal_curve(s_vis, alphas)
    out["temporal_sinuous"] = {
        str(L): {"alpha_max": v["alpha_max"], "omega_r": v["omega_max"].real,
                 "omega_i_max": v["omega_max"].imag, "St_2b": St(v["omega_max"].real, L)}
        for L, v in temporal.items()}
    out["temporal_sinuous"]["-1.0_Re100"] = {"alpha_max": am_v, "omega_r": wm_v.real,
                                             "omega_i_max": wm_v.imag}
    s1 = solver(-1.0)
    out["varicose_vs_sinuous_Lam-1"] = {
        "sinuous_omega_i_at_0.8": s1.least_stable(0.8, parity="even").imag,
        "varicose_omega_i_at_0.8": s1.least_stable(0.8, parity="odd").imag}

    # ---------------- spatial growth for convectively unstable wakes ---
    spatial = {}
    for Lam in (-0.5, -0.8):
        s = solver(Lam)
        am, wm = temporal[Lam]["alpha_max"], temporal[Lam]["omega_max"]
        cand = s.spatial_spectrum(wm.real)
        a_start = cand[np.argmin(np.abs(cand - (am - 0.2j)))]
        om_max, a_max = spatial_max(s, wm.real, a_start)
        oms_up = np.linspace(om_max, om_max + 0.7, 71)
        oms_dn = np.linspace(om_max, 0.08, 60)
        b_dn = spatial_branch(s, oms_dn, a_max)
        b_up = spatial_branch(s, oms_up, a_max)
        br = np.concatenate([b_dn[::-1], b_up[1:]])
        oms = np.concatenate([oms_dn[:len(b_dn)][::-1], oms_up[1:len(b_up)]])
        spatial[Lam] = {"omega": oms, "alpha": br, "omega_max": om_max, "alpha_at_max": a_max}
    out["spatial_sinuous"] = {
        str(L): {"omega_max": v["omega_max"], "minus_alpha_i_max": -v["alpha_at_max"].imag,
                 "alpha_r_at_max": v["alpha_at_max"].real, "St_2b": St(v["omega_max"], L)}
        for L, v in spatial.items()}

    # ---------------- absolute / convective (inviscid, N = 1) ----------
    Lams = np.round(np.arange(-1.40, -0.749, 0.05), 3)
    sweep = saddle_sweep(Lams)
    Lc, a_c, w_c = critical_Lam(sweep)
    Lc_96 = critical_Lam(saddle_sweep(Lams, NG=96), NG=96)[0]
    pinch = {}
    for Lp in (-1.0, -0.8):
        _, a0, w0 = min(sweep, key=lambda t: abs(t[0] - Lp))
        s = solver(Lp)
        a0, w0 = s.saddle(a0, w0)
        top = temporal[Lp]["omega_max"].imag + 0.2
        paths, ok = s.pinch_check(a0, w0, omega_i_top=top)
        pinch[Lp] = (a0, w0, paths, ok)
    # profile-shape parameter N and finite Reynolds number
    # Homotopy in N at Lam = -1: follow the pinching N = 1 saddle continuously
    # to N = 2 and 4 (a cold start converges onto a different, non-pinching
    # saddle), then sweep Lam towards weaker wakes.
    shape = []
    _, a_h, w_h = min(sweep, key=lambda t: abs(t[0] + 1.0))
    for Nn in np.arange(1.25, 4.01, 0.25):
        a_h, w_h = solver(-1.0, Nn).saddle(a_h, w_h)
        if abs(Nn - round(Nn)) < 1e-12 and round(Nn) in (2, 4):
            s_N = solver(-1.0, Nn)
            top = s_N.least_stable(1.2, parity="even").imag + 0.4
            _, okN = s_N.pinch_check(a_h, w_h, omega_i_top=top)
            sw = saddle_sweep(np.round(np.arange(-1.0, -0.249, 0.05), 3), N=Nn,
                              a0=a_h, w0=w_h)
            Lc_N = critical_Lam(sw, N=Nn)
            shape.append({"N": int(round(Nn)), "Lam_crit": Lc_N[0],
                          "omega0_r": Lc_N[2].real, "St_2b": St(Lc_N[2].real, Lc_N[0]),
                          "pinch_at_Lam-1": bool(okN)})
    visc = []
    for Re in (50.0, 100.0, 200.0, 400.0):
        sw = saddle_sweep(Lams, Re=Re, NG=96)
        try:
            Lc_R = critical_Lam(sw, Re=Re, NG=96)
            visc.append({"Re": Re, "Lam_crit": Lc_R[0], "omega0_r": Lc_R[2].real})
        except IndexError:
            visc.append({"Re": Re, "Lam_crit": None})
    out["absolute_N1_inviscid"] = {
        "sweep": [{"Lam": L, "alpha0": [a.real, a.imag], "omega0": [w.real, w.imag]}
                  for L, a, w in sweep],
        "Lam_crit": Lc, "Lam_crit_N96": Lc_96,
        "Uc_over_Uinf_at_crit": (1 + Lc) / (1 - Lc),
        "alpha0_at_crit": [a_c.real, a_c.imag], "omega0_r_at_crit": w_c.real,
        "St_2b_at_crit": St(w_c.real, Lc),
        "pinch_checks": {str(L): {"alpha0": [v[0].real, v[0].imag],
                                  "omega0": [v[1].real, v[1].imag], "is_pinch": bool(v[3])}
                         for L, v in pinch.items()},
    }
    out["absolute_shape_parameter"] = shape
    out["absolute_viscous_N1"] = visc
    out["runtime_s"] = time.time() - t0
    (ROOT / "results" / "wake.json").write_text(json.dumps(out, indent=2))

    # ------------------------------ figures ----------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.5), gridspec_kw={"width_ratios": [0.7, 1, 1]})
    g = Grid(200, "infinite", L=LG)
    yy = np.linspace(-4, 4, 400)
    for k, Lam in enumerate((-0.5, -1.0, -1.2)):
        ax[0].plot(monkewitz_wake(yy, Lam)[0], yy, color=C[k], label=f"Λ = {Lam}".replace("-", "−"))
    ax[0].axvline(0, color=TEXT2, lw=0.8)
    ax[0].set(xlabel="U(y)", ylabel="y / b", title="(a) wake profiles, N = 1")
    ax[0].legend(loc="lower left", fontsize=8.5)
    for k, Lam in enumerate((-0.5, -0.8, -1.0, -1.2)):
        ax[1].plot(alphas, temporal[Lam]["curve"].imag, color=C[k], label=f"Λ = {Lam}".replace("-", "−"))
    ax[1].plot(alphas, curve_vis.imag, color=C[2], ls="--", label="Λ = −1, Re = 100")
    ax[1].set(xlabel=r"$\alpha b$", ylabel=r"$\omega_i\, b/\bar U$",
              title="(b) temporal growth, sinuous mode")
    ax[1].set_ylim(0, 0.47)
    ax[1].legend(fontsize=8.5, ncol=2, loc="upper center")
    for k, Lam in enumerate((-0.5, -0.8)):
        v = spatial[Lam]
        ax[2].plot(St(v["omega"], Lam), -v["alpha"].imag, color=C[k], label=f"Λ = {Lam}".replace("-", "−"))
        ax[2].plot(St(v["omega_max"], Lam), -v["alpha_at_max"].imag, "o", color=C[k])
        ax[2].annotate(f"St$_{{2b}}$ = {St(v['omega_max'], Lam):.3f}",
                       (St(v["omega_max"], Lam), -v["alpha_at_max"].imag),
                       xytext=((8, 4) if Lam == -0.5 else (-78, -2)), textcoords="offset points", color=TEXT2, fontsize=9)
    ax[2].set(xlabel=r"St$_{2b}$ = f 2b / U$_\infty$", ylabel=r"$-\alpha_i\, b$",
              title="(c) spatial growth (convectively unstable)")
    ax[2].set_ylim(0, None)
    ax[2].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig04_wake_growth.png")

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax[0].axhline(0, color=TEXT2, lw=0.8)
    ax[0].plot([t[0] for t in sweep], [t[2].imag for t in sweep], "o-", ms=4, color=C[0],
               label="inviscid")
    for k, v in enumerate(visc[:3]):
        if v["Lam_crit"] is not None:
            ax[0].plot(v["Lam_crit"], 0, "s", color=C[k + 1], ms=7,
                       label=f"Λ_crit at Re = {v['Re']:.0f}")
    ax[0].annotate(f"Λ_crit = {Lc:.4f}\n(U_c/U_∞ = {(1 + Lc) / (1 - Lc):.3f})", (Lc, 0),
                   xytext=(-1.39, -0.16), color=TEXT2, fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax[0].set(xlabel="velocity ratio Λ", ylabel=r"$\omega_{0,i}\, b/\bar U$",
              title="(a) absolute growth rate, sinuous mode, N = 1")
    ax[0].legend(loc="upper right", fontsize=8.5)
    a0, w0, paths, ok = pinch[-1.0]
    for p, col, lab in zip(paths, (C[0], C[2]), (r"$\alpha^{+}$ branch", r"$\alpha^{-}$ branch")):
        ax[1].plot(p.real, p.imag, color=col, label=lab)
        ax[1].plot(p[-1].real, p[-1].imag, "o", color=col)
    ax[1].plot(a0.real, a0.imag, "x", color=TEXT2, ms=9, mew=2, label=r"saddle $\alpha_0$")
    ax[1].axhline(0, color=TEXT2, lw=0.8)
    ax[1].set(xlabel=r"$\alpha_r b$", ylabel=r"$\alpha_i b$",
              title="(b) pinch check, Λ = −1")
    ax[1].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig05_wake_absolute.png")

    print(json.dumps({k: out[k] for k in ("temporal_sinuous", "spatial_sinuous",
                                          "absolute_shape_parameter", "absolute_viscous_N1")},
                     indent=1, default=str))
    print("Lam_crit", Lc, "N96:", Lc_96, "omega0_r", w_c.real, "St", St(w_c.real, Lc),
          "pinch", {k: v[3] for k, v in pinch.items()})
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
