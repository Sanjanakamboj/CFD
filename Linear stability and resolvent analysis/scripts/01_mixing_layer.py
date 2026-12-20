"""Hyperbolic-tangent mixing layer: validation of the Rayleigh / Orr-Sommerfeld
solver against the classic inviscid benchmarks, grid convergence, and the
absolute/convective transition.

Profiles
  Michalke (1964, 1965):            U = 0.5 (1 + tanh y)
  Huerre & Monkewitz (1985):        U = 1 + R tanh y,  R = dU / (2 Ubar)

Outputs: results/mixing_layer.json, figures/fig01..fig03.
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
from lsr.profiles import tanh_mixing_layer  # noqa: E402
from lsr.stability import LocalStability  # noqa: E402

# Published benchmark values (see README for provenance / verification status)
LIT = {
    "michalke1964_temporal_alpha_max": 0.4446,
    "michalke1964_temporal_omega_i_max": 0.0949,
    "michalke1965_spatial_beta": 0.2067,
    "michalke1965_spatial_minus_alpha_i": 0.2284,
    "michalke1965_spatial_alpha_r": 0.4031,
    "huerre_monkewitz1985_R_t": 1.315,
}
N0, L0 = 128, 3.0


def solver(N=N0, L=L0, R=1.0, Ubar=0.5, Re=None):
    g = Grid(N, "infinite", L=L)
    U, _, Upp = tanh_mixing_layer(g.y_finite, R=R, Ubar=Ubar)
    return LocalStability(g, U, Upp, Re=Re)


def temporal_max(s, lo=0.3, hi=0.6):
    r = minimize_scalar(lambda a: -s.least_stable(a).imag, bounds=(lo, hi),
                        method="bounded", options={"xatol": 1e-10})
    return r.x, -r.fun


def spatial_max(s, a_guess=0.403 - 0.228j):
    st = {"a": a_guess}

    def f(om):
        st["a"] = s.spatial_newton(om, st["a"], omega_ref=s.track(st["a"], om))
        return st["a"].imag

    r = minimize_scalar(f, bounds=(0.17, 0.25), method="bounded",
                        options={"xatol": 1e-10})
    a = s.spatial_newton(r.x, st["a"], omega_ref=s.track(st["a"], r.x))
    return r.x, a


def continue_spatial(s, oms, a_start):
    """Follow the spatial branch alpha(omega) through the list oms, starting
    from alpha(oms[0]) ~ a_start, with a linear predictor; the branch is
    identified at each step by the temporal eigenvalue equal to the previous
    (converged) frequency."""
    out = {}
    a_prev = s.spatial_newton(oms[0], a_start, omega_ref=s.track(a_start, oms[0]))
    out[oms[0]] = a_prev
    a_pp, om_prev = None, oms[0]
    for om in oms[1:]:
        guess = a_prev if a_pp is None else 2 * a_prev - a_pp
        a = s.spatial_newton(om, guess, omega_ref=s.track(guess, om_prev))
        out[om] = a
        a_pp, a_prev, om_prev = a_prev, a, om
    return out


def main():
    t0 = time.time()
    out = {"literature": LIT, "grid": {"N": N0, "L": L0, "map": "y = L xi/sqrt(1-xi^2)"}}
    s = solver()

    # --- temporal (Michalke 1964) --------------------------------------
    a_max, wi_max = temporal_max(s)
    w_at_lit = s.least_stable(LIT["michalke1964_temporal_alpha_max"])
    out["temporal"] = {"alpha_max": a_max, "omega_i_max": wi_max,
                       "c_r_at_max": s.least_stable(a_max).real / a_max,
                       "omega_i_at_alpha_0.4446": w_at_lit.imag}
    alphas = np.linspace(0.02, 0.95, 94)  # Rayleigh near-neutral (alpha -> 1) is singular
    wi = np.array([s.least_stable(a).imag for a in alphas])

    # --- spatial (Michalke 1965) ----------------------------------------
    a_lit = s.spatial_newton(LIT["michalke1965_spatial_beta"], 0.40 - 0.23j,
                             omega_ref=s.least_stable(0.40))
    al_comp = s.spatial_spectrum(LIT["michalke1965_spatial_beta"])
    comp = al_comp[np.argmin(np.abs(al_comp - a_lit))]
    om_max, a_smax = spatial_max(s, a_lit)
    out["spatial"] = {
        "alpha_at_beta_0.2067": [a_lit.real, a_lit.imag],
        "companion_minus_secant_abs": float(abs(comp - a_lit)),
        "omega_at_max": om_max, "minus_alpha_i_max": -a_smax.imag,
        "alpha_r_at_max": a_smax.real,
        "St_theta_at_max": om_max / (2 * np.pi),  # theta = 1/2 for this profile, Ubar = 1/2
    }
    # spatial curve by continuation
    oms_hi = np.linspace(LIT["michalke1965_spatial_beta"], 0.46, 60)
    oms_lo = np.linspace(LIT["michalke1965_spatial_beta"], 0.02, 60)
    sp = {}
    for oms in (oms_hi, oms_lo):
        sp.update(continue_spatial(s, oms, a_lit))
    oms_sp = np.array(sorted(sp))
    ai_sp = np.array([sp[o].imag for o in oms_sp])

    # --- viscous Orr-Sommerfeld -> Rayleigh limit --------------------------
    visc = []
    for Re in [50, 100, 200, 500, 1000, 1e4, 1e5]:
        sv = solver(N=160, Re=float(Re))
        av, wv = temporal_max(sv, 0.2, 0.6)
        visc.append({"Re": Re, "alpha_max": av, "omega_i_max": wv})
    out["viscous_temporal_max"] = visc

    # --- grid convergence --------------------------------------------------
    ref_s = solver(N=256)
    ref_w = ref_s.least_stable(0.4449).imag
    ref_a = ref_s.spatial_newton(0.2067, a_lit, omega_ref=ref_s.track(a_lit, 0.2067))
    conv = []
    for N in [16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160]:
        sn = solver(N=N)
        e_t = abs(sn.least_stable(0.4449).imag - ref_w)
        an = sn.spatial_newton(0.2067, a_lit, omega_ref=sn.track(a_lit, 0.2067))
        conv.append({"N": N, "err_temporal_omega_i": e_t,
                     "err_spatial_alpha": abs(an - ref_a)})
    out["convergence"] = {"reference_N": 256, "alpha": 0.4449, "omega": 0.2067,
                          "table": conv}
    # mapping-parameter sensitivity at N0
    out["mapping_sensitivity"] = [
        {"L": L, "omega_i_at_0.4449": solver(L=L).least_stable(0.4449).imag}
        for L in [1.5, 2.0, 3.0, 4.0, 6.0]]

    # --- absolute / convective (Huerre & Monkewitz 1985) -----------------
    gabs = dict(N=96)
    Rs = np.round(np.arange(2.0, 0.999, -0.05), 3)
    a, w = 0.367 - 0.33j, None
    sad = []
    for R in Rs:
        sr = solver(R=R, Ubar=1.0, **gabs)
        if w is None:
            w = sr.track(a, 0.42 + 0.21j)
        a, w = sr.saddle(a, w)
        sad.append((R, a, w))

    def w0i(R):
        R0, a0, wr0 = min(sad, key=lambda t: abs(t[0] - R))
        return solver(R=R, Ubar=1.0, **gabs).saddle(a0, wr0)[1].imag

    Rt = brentq(w0i, 1.25, 1.40, xtol=1e-10)
    Rt_conv = []
    for N in [48, 64, 96, 128]:
        def f(R, N=N):
            R0, a0, wr0 = min(sad, key=lambda t: abs(t[0] - R))
            return solver(R=R, Ubar=1.0, N=N).saddle(a0, wr0)[1].imag
        Rt_conv.append({"N": N, "R_t": brentq(f, 1.25, 1.40, xtol=1e-10)})
    pinch = {}
    for Rp in (1.2, 1.5):
        R0, a0, wr0 = min(sad, key=lambda t: abs(t[0] - Rp))
        sr = solver(R=Rp, Ubar=1.0, **gabs)
        a0, wr0 = sr.saddle(a0, wr0)
        paths, ok = sr.pinch_check(a0, wr0, omega_i_top=0.1897 * Rp + 0.2)
        pinch[Rp] = (a0, wr0, paths, ok)
    out["absolute"] = {
        "saddles": [{"R": R, "alpha0": [a.real, a.imag], "omega0": [w.real, w.imag]}
                    for R, a, w in sad],
        "R_t": Rt, "R_t_vs_N": Rt_conv,
        "U2_over_U1_at_R_t": (1 - Rt) / (1 + Rt),
        "pinch_checks": {str(R): {"alpha0": [v[0].real, v[0].imag],
                                  "omega0": [v[1].real, v[1].imag],
                                  "is_pinch": bool(v[3])} for R, v in pinch.items()},
    }
    out["runtime_s"] = time.time() - t0
    (ROOT / "results" / "mixing_layer.json").write_text(json.dumps(out, indent=2))

    # ---------------------------- figures ------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax[0].plot(alphas, wi, color=C[0], label="this code (Rayleigh, N = 128)")
    ax[0].plot(LIT["michalke1964_temporal_alpha_max"], LIT["michalke1964_temporal_omega_i_max"],
               "o", ms=8, mfc="none", mec=C[1], mew=2, label="Michalke (1964) maximum")
    ax[0].set(xlabel=r"wavenumber $\alpha$", ylabel=r"temporal growth rate $\omega_i$",
              title="(a) temporal, U = ½(1 + tanh y)")
    ax[0].annotate(f"max ω_i = {wi_max:.5f}\nat α = {a_max:.4f}", (a_max, wi_max),
                   xytext=(0.62, 0.097), color=TEXT2, fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax[0].legend(loc="lower center")
    ax[0].set_ylim(0, 0.115)
    ax[1].plot(oms_sp, -ai_sp, color=C[0], label="this code (Rayleigh, N = 128)")
    ax[1].plot(LIT["michalke1965_spatial_beta"], LIT["michalke1965_spatial_minus_alpha_i"],
               "o", ms=8, mfc="none", mec=C[1], mew=2, label="Michalke (1965) maximum")
    ax[1].annotate(f"max −α_i = {-a_smax.imag:.5f}\nat ω = {om_max:.4f}",
                   (om_max, -a_smax.imag), xytext=(0.30, 0.212), color=TEXT2, fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax[1].set(xlabel=r"frequency $\omega$", ylabel=r"spatial growth rate $-\alpha_i$",
              title="(b) spatial, U = ½(1 + tanh y)")
    ax[1].legend(loc="lower center")
    ax[1].set_ylim(0, 0.25)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig01_mixing_layer_validation.png")

    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    Ns = [c["N"] for c in conv]
    ax.semilogy(Ns, [max(c["err_temporal_omega_i"], 1e-16) for c in conv], "o-",
                color=C[0], label=r"temporal $\omega_i$ ($\alpha$ = 0.4449)")
    ax.semilogy(Ns, [max(c["err_spatial_alpha"], 1e-16) for c in conv], "s-",
                color=C[1], label=r"spatial $\alpha$ ($\omega$ = 0.2067)")
    ax.set(xlabel="Chebyshev polynomial degree N", ylabel="|error| vs N = 256",
           title="Grid convergence (mapping L = 3)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig02_grid_convergence.png")

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax[0].axhline(0, color=TEXT2, lw=0.8)
    ax[0].plot([r for r, _, _ in sad], [w.imag for _, _, w in sad], "o-", color=C[0],
               ms=4, label=r"absolute growth rate $\omega_{0,i}$")
    ax[0].axvline(LIT["huerre_monkewitz1985_R_t"], color=C[1], ls="--", lw=1.5,
                  label="Huerre & Monkewitz (1985): $R_t$ = 1.315")
    ax[0].annotate(f"this code: $R_t$ = {Rt:.4f}", (Rt, 0), xytext=(1.42, -0.11),
                   color=TEXT2, fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax[0].text(1.68, -0.04, "absolutely unstable", color=TEXT2, fontsize=9)
    ax[0].text(1.02, 0.03, "convectively\nunstable", color=TEXT2, fontsize=9)
    ax[0].set(xlabel=r"velocity ratio $R = \Delta U / 2\bar U$", ylabel=r"$\omega_{0,i}$",
              title="(a) saddle point of ω(α), U = 1 + R tanh y")
    ax[0].legend(loc="upper left", fontsize=8.5)
    a0, wr0, paths, ok = pinch[1.5]
    for p, col, lab in zip(paths, (C[0], C[2]), (r"$\alpha^{+}$ branch", r"$\alpha^{-}$ branch")):
        ax[1].plot(p.real, p.imag, color=col, label=lab)
        ax[1].plot(p[-1].real, p[-1].imag, "o", color=col)
    ax[1].plot(a0.real, a0.imag, "x", color=TEXT2, ms=9, mew=2, label=r"saddle $\alpha_0$")
    ax[1].axhline(0, color=TEXT2, lw=0.8)
    ax[1].set(xlabel=r"$\alpha_r$", ylabel=r"$\alpha_i$",
              title=f"(b) pinch check, R = 1.5 (ω_i raised to {0.1897*1.5+0.2:.2f})")
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig03_mixing_layer_absolute.png")
    print(json.dumps({k: out[k] for k in ("temporal", "spatial")}, indent=1))
    print("R_t =", Rt, Rt_conv, "pinch:", {k: v[3] for k, v in pinch.items()})
    print("viscous:", [(v["Re"], round(v["omega_i_max"], 6)) for v in visc])
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
