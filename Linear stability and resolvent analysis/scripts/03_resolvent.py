"""Local resolvent (input-output) analysis of the linearised Navier-Stokes
operator about the model wake, and its relation to the eigenmodes.

Wake: Monkewitz (1988) family, N = 1, Lam = -0.5, Re = Ubar b / nu = 100.
This profile is temporally unstable, so the resolvent is evaluated at
z = omega + i*beta with a discount beta larger than every growth rate
(Yeh & Taira 2019); beta = 0 is used for the sub-critical plane Poiseuille
flow (Re = 2000), which is linearly stable.

Checks
  * sigma_1(omega) peaks at omega ~ omega_r of the least-stable mode;
  * near a pole, sigma_1 * |z - omega_k| -> kappa_k, the eigenvalue
    condition number ||C q_k|| ||W^-1 B^T y_k|| / |y_k^H E q_k|
    (rank-one resolvent);
  * the optimal response aligns with the eigenmode and the optimal forcing
    with the adjoint ("forcing") mode as z -> omega_k;
  * sigma_1 >= 1 / dist(z, spectrum) (any norm-consistent resolvent).

Outputs: results/resolvent.json, figures/fig06..fig08
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lsr.cheb import Grid  # noqa: E402
from lsr.lns import LNS  # noqa: E402
from lsr.plotstyle import C, TEXT2, plt  # noqa: E402
from lsr.profiles import monkewitz_wake, poiseuille  # noqa: E402

LAM, NSHAPE, RE = -0.5, 1, 100.0
NG, LG = 80, 2.0
BETA = 0.20


def wake_lns(NG=NG):
    g = Grid(NG, "infinite", L=LG)
    U, Up, _ = monkewitz_wake(g.y_finite, LAM, NSHAPE)
    return LNS(g, U, Up, RE)


def v_parity(l, q):
    n = l.n
    v = q[n:2 * n]
    e, o = np.linalg.norm(v + v[::-1]), np.linalg.norm(v - v[::-1])
    return e / (e + o)


def branch_modes(l, alpha):
    """Least-stable sinuous (v even) eigenvalue with its direct and adjoint
    forcing shapes."""
    mu, resp, forc, vr = l.modes(alpha)
    par = np.array([v_parity(l, vr[:, k]) for k in range(vr.shape[1])])
    out = {}
    for name, mask in (("sinuous", par > 0.9),):
        idx = np.where(mask)[0]
        k = idx[np.argmax(mu[idx].imag)]
        out[name] = (mu[k], resp[:, k], forc[:, k])
    return out


def track_sinuous(l, alphas, a_star, w_star, jump=0.05):
    """Follow the discrete sinuous branch omega(alpha) by continuity from
    (a_star, w_star) in both directions; stop where it can no longer be
    followed (merges into the continuous spectrum)."""
    res = {}
    for direction in (+1, -1):
        seq = [a for a in alphas if (a - a_star) * direction >= 0]
        seq = sorted(seq, key=lambda a: abs(a - a_star))
        prev = [(a_star, w_star)]
        for a in seq:
            mu, _, _, vr = l.modes(a)
            par = np.array([v_parity(l, vr[:, k]) for k in range(vr.shape[1])])
            cand = mu[par > 0.9]
            if len(prev) >= 2:
                (a1, w1), (a2, w2) = prev[-2], prev[-1]
                guess = w2 + (w2 - w1) * (a - a2) / (a2 - a1)
            else:
                guess = prev[-1][1]
            w = cand[np.argmin(np.abs(cand - guess))]
            if abs(w - guess) > jump:
                break
            res[a] = w
            prev.append((a, w))
    keys = sorted(res)
    return np.array(keys), np.array([res[k] for k in keys])


def main():
    t0 = time.time()
    out = {"case": {"profile": "Monkewitz wake", "Lam": LAM, "N": NSHAPE, "Re": RE,
                    "grid_N": NG, "L": LG, "discount_beta": BETA}}
    l = wake_lns()
    Uinf = 1.0 - LAM

    # --- eigenvalue branches ------------------------------------------
    alphas = np.linspace(0.05, 2.0, 40)
    r = minimize_scalar(lambda a: -branch_modes(l, a)["sinuous"][0].imag,
                        bounds=(0.3, 1.2), method="bounded", options={"xatol": 1e-8})
    a_star = r.x
    modes_star = branch_modes(l, a_star)
    w_sin = modes_star["sinuous"][0]
    max_growth_all = max(max(np.max(l.eigenvalues(a).imag) for a in alphas), w_sin.imag)
    assert BETA > max_growth_all, "discount must exceed all growth rates"
    a_tr, sin_w = track_sinuous(l, np.linspace(0.05, 2.0, 79), a_star, w_sin)
    out["eigen"] = {"alpha_star": a_star, "omega_sinuous": [w_sin.real, w_sin.imag],
                    "phase_speed_sinuous": w_sin.real / a_star,
                    "free_stream_frequency_alpha_star_Uinf": a_star * Uinf,
                    "sinuous_branch_tracked_alpha_range": [float(a_tr.min()), float(a_tr.max())],
                    "max_growth_rate_all_modes_on_alpha_grid": max_growth_all}

    # --- gain map sigma_1(alpha, omega + i beta) -------------------------
    oms = np.linspace(0.0, 3.2, 81)
    gmap = np.array([[l.gain(a, om, discount=BETA) for om in oms] for a in alphas])

    # --- cut at alpha*: sigma_1, sigma_2, lower bound -----------------------
    oms_f = np.linspace(0.0, 2.2, 221)
    mu_star = l.eigenvalues(a_star)
    s12 = np.array([l.resolvent(a_star, om, k=2, discount=BETA)[0] for om in oms_f])
    lb = np.array([1.0 / np.min(np.abs(om + 1j * BETA - mu_star)) for om in oms_f])
    rp = minimize_scalar(lambda om: -l.gain(a_star, om, discount=BETA),
                         bounds=(w_sin.real - 0.3, w_sin.real + 0.3), method="bounded",
                         options={"xatol": 1e-9})
    om_peak, s_peak = rp.x, -rp.fun
    lb_viol = int(np.sum(s12[:, 0] < lb * (1 - 1e-8)))

    # --- shapes at the peak and near the pole -------------------------------
    _, resp_k, forc_k = modes_star["sinuous"]
    shapes = {}
    for label, beta in (("beta=0.20", BETA), ("beta=omega_i+0.01", w_sin.imag + 0.01)):
        rr = minimize_scalar(lambda om: -l.gain(a_star, om, discount=beta),
                             bounds=(w_sin.real - 0.3, w_sin.real + 0.3), method="bounded",
                             options={"xatol": 1e-9})
        s, f, q = l.resolvent(a_star, rr.x, k=1, discount=beta)
        shapes[label] = {"omega_peak": rr.x, "sigma1": s[0],
                         "response_vs_mode": l.alignment(q[:, 0], resp_k),
                         "forcing_vs_adjoint": l.alignment(f[:, 0], forc_k),
                         "forcing_vs_response": l.alignment(f[:, 0], q[:, 0]),
                         "f": f[:, 0], "q": q[:, 0]}

    # --- pole residue: sigma_1 |z - omega_k| -> kappa_k ---------------------
    mu, R_, F_, vr = l.modes(a_star)
    k = np.argmin(np.abs(mu - w_sin))
    Lm, Em = l.operators(a_star)
    B, Cm = l._BC()
    mu_all, vl_all, vr_all = __import__("scipy.linalg", fromlist=["eig"]).eig(
        Lm, 1j * Em, left=True, right=True)
    j = np.argmin(np.abs(mu_all - w_sin))
    y, qk = vl_all[:, j], vr_all[:, j]
    num = np.sqrt(l.energy_inner(Cm @ qk, Cm @ qk).real)
    fk = (B.T @ y) / l.sqw**2
    num *= np.sqrt(l.energy_inner(fk, fk).real)
    kappa_k = num / abs(np.conj(y) @ (Em @ qk))
    dists = np.logspace(-6, -0.5, 12)
    resid = [l.gain(a_star, w_sin.real, discount=w_sin.imag + d) * d for d in dists]

    # --- grid check at the peak -------------------------------------------
    s_peak_120 = wake_lns(120).gain(a_star, om_peak, discount=BETA)

    # --- stable, non-normal reference: plane Poiseuille Re = 2000 ---------
    gp = Grid(80, "interval")
    Up_, dUp, _ = poiseuille(gp.y)
    lp = LNS(gp, Up_, dUp, 2000.0)
    mup = lp.eigenvalues(1.0)
    oms_p = np.linspace(0.0, 1.0, 201)
    sp = np.array([lp.gain(1.0, om) for om in oms_p])
    lbp = np.array([1.0 / np.min(np.abs(om - mup)) for om in oms_p])
    kp = int(np.argmax(sp))

    out["gain_cut"] = {"alpha": a_star, "omega_peak": om_peak, "sigma1_peak": s_peak,
                       "sigma1_peak_N120": s_peak_120,
                       "omega_r_sinuous": w_sin.real,
                       "lower_bound_violations": lb_viol,
                       "sigma1_over_sigma2_at_peak": float(np.interp(om_peak, oms_f, s12[:, 0] / s12[:, 1]))}
    out["shapes"] = {k_: {kk: vv for kk, vv in v.items() if kk not in ("f", "q")}
                     for k_, v in shapes.items()}
    out["pole_residue"] = {"kappa_sinuous": kappa_k,
                           "sigma1_times_dist": [[d, r_] for d, r_ in zip(dists, resid)]}
    out["poiseuille_Re2000_alpha1"] = {
        "max_omega_i": float(np.max(mup.imag)),
        "sigma1_max": float(sp[kp]), "omega_at_max": float(oms_p[kp]),
        "one_over_dist_at_that_omega": float(lbp[kp]),
        "nonnormal_ratio": float(sp[kp] / lbp[kp]),
        "lower_bound_violations": int(np.sum(sp < lbp * (1 - 1e-8)))}
    out["runtime_s"] = time.time() - t0
    (ROOT / "results" / "resolvent.json").write_text(json.dumps(out, indent=2))

    # ------------------------------ figures ----------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
    A, O = np.meshgrid(alphas, oms, indexing="ij")
    cs = ax[0].contourf(A, O, np.log10(gmap), levels=24, cmap="Blues")
    cb = fig.colorbar(cs, ax=ax[0])
    cb.set_label(r"$\log_{10}\sigma_1$")
    ax[0].plot(a_tr, sin_w.real, color=C[1], label=r"sinuous eigenmode $\omega_r(\alpha)$")
    ax[0].plot(alphas, alphas * Uinf, color=TEXT2, lw=1.2, ls=":",
               label=r"free stream $\omega = \alpha U_\infty$")
    ax[0].set(xlabel=r"$\alpha b$", ylabel=r"$\omega\, b/\bar U$", ylim=(0, 3.2),
              title=f"(a) discounted gain σ₁(α, ω + iβ), β = {BETA}")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].grid(False)
    ax[1].semilogy(oms_f, s12[:, 0], color=C[0], label=r"$\sigma_1$")
    ax[1].semilogy(oms_f, s12[:, 1], color=C[2], label=r"$\sigma_2$")
    ax[1].semilogy(oms_f, lb, color=TEXT2, ls=":", lw=1.5, label=r"$1/\mathrm{dist}(z,\Lambda)$")
    ax[1].axvline(w_sin.real, color=C[1], lw=1.2, label="sinuous ω_r")
    ax[1].axvline(a_star * Uinf, color=TEXT2, lw=1.2, ls="--",
                  label=r"free stream $\alpha U_\infty$")
    ax[1].set(xlabel=r"$\omega\, b/\bar U$", ylabel="gain",
              title=f"(b) cut at α* = {a_star:.3f} (most unstable)")
    ax[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig06_resolvent_gain.png")

    yi = l.g.y[1:-1]
    n = len(yi)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    sh = shapes["beta=0.20"]

    def unit(x):
        return x / np.sqrt(l.energy_inner(x, x).real)

    q, qm = unit(sh["q"]), unit(resp_k)
    f, fm = unit(sh["f"]), unit(forc_k)
    msk = np.abs(yi) < 6
    for comp, col, nm in ((slice(0, n), C[0], "u"), (slice(n, 2 * n), C[2], "v")):
        ax[0].plot(np.abs(q[comp])[msk], yi[msk], color=col, label=f"|{nm}| optimal response")
        ax[0].plot(np.abs(qm[comp])[msk], yi[msk], "o", ms=3.5, color=col, mfc="none",
                   label=f"|{nm}| sinuous eigenmode")
        ax[1].plot(np.abs(f[comp])[msk], yi[msk], color=col, label=f"|f_{nm}| optimal forcing")
        ax[1].plot(np.abs(fm[comp])[msk], yi[msk], "o", ms=3.5, color=col, mfc="none",
                   label=f"|f_{nm}| adjoint mode")
    ax[0].set(xlabel="amplitude (unit energy)", ylabel="y / b",
              title=f"(a) response, alignment {sh['response_vs_mode']:.3f}")
    ax[1].set(xlabel="amplitude (unit energy)", ylabel="y / b",
              title=f"(b) forcing, alignment {sh['forcing_vs_adjoint']:.3f}")
    for a_ in ax:
        a_.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig07_resolvent_modes.png")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
    ax[0].semilogx(dists, resid, "o-", color=C[0], label=r"$\sigma_1\,|z-\omega_k|$")
    ax[0].axhline(kappa_k, color=C[1], ls="--", lw=1.5,
                  label=f"eigenvalue condition number κ = {kappa_k:.3f}")
    ax[0].set(xlabel=r"distance $|z-\omega_k|$ (z = ω_r,k + i(ω_i,k + d))",
              ylabel="residue", title="(a) resolvent pole at the sinuous eigenvalue")
    ax[0].legend(fontsize=8.5)
    ax[1].semilogy(oms_p, sp, color=C[0], label=r"$\sigma_1(\omega)$")
    ax[1].semilogy(oms_p, lbp, color=TEXT2, ls=":", lw=1.5, label=r"$1/\mathrm{dist}(\omega,\Lambda)$")
    ax[1].set(xlabel=r"$\omega$", ylabel="gain",
              title="(b) stable reference: Poiseuille, Re = 2000, α = 1")
    ax[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig08_resolvent_pole_nonnormal.png")

    print(json.dumps({k_: out[k_] for k_ in ("eigen", "gain_cut", "shapes", "pole_residue",
                                             "poiseuille_Re2000_alpha1")}, indent=1, default=str))
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
