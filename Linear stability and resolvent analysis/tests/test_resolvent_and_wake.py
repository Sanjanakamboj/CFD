"""Resolvent-eigenvalue consistency and the wake absolute-instability result."""
import numpy as np
import pytest
import scipy.linalg as sla
from scipy.optimize import minimize_scalar

from lsr.cheb import Grid
from lsr.lns import LNS
from lsr.profiles import monkewitz_wake, poiseuille
from lsr.stability import LocalStability


@pytest.fixture(scope="module")
def wake():
    g = Grid(64, "infinite", L=2.0)
    U, Up, Upp = monkewitz_wake(g.y_finite, -0.5, 1)
    return g, U, Up, Upp, LNS(g, U, Up, 100.0)


def _sinuous(l, alpha):
    w = l.eigenvalues(alpha)
    return w[np.argmax(w.imag)]


def test_lns_matches_orr_sommerfeld(wake):
    g, U, Up, Upp, l = wake
    os_ = LocalStability(g, U, Upp, Re=100.0)
    for a in (0.5, 1.0):
        assert abs(_sinuous(l, a) - os_.least_stable(a)) < 1e-9


def test_eigenvalue_is_resolvent_pole(wake):
    """sigma_1 |z - omega_k| tends to a finite non-zero constant (simple pole)."""
    _, _, _, _, l = wake
    a = 0.75
    wk = _sinuous(l, a)
    r = [l.gain(a, wk.real, discount=wk.imag + d) * d for d in (1e-5, 1e-6)]
    assert r[0] > 0.5 and abs(r[0] - r[1]) / r[1] < 1e-4


def test_pole_residue_equals_condition_number(wake):
    _, _, _, _, l = wake
    a = 0.75
    L, E = l.operators(a)
    mu, vl, vr = sla.eig(L, 1j * E, left=True, right=True)
    ok = np.isfinite(mu) & (np.abs(mu) < 1e3)
    j = np.where(ok)[0][np.argmax(mu[ok].imag)]
    B, C = l._BC()
    q, y = C @ vr[:, j], (B.T @ vl[:, j]) / l.sqw**2
    kappa = np.sqrt(l.energy_inner(q, q).real * l.energy_inner(y, y).real) / abs(
        np.conj(vl[:, j]) @ (E @ vr[:, j]))
    d = 1e-6
    res = l.gain(a, mu[j].real, discount=mu[j].imag + d) * d
    assert abs(res - kappa) / kappa < 1e-4


def test_gain_peak_at_eigenfrequency_and_shapes_align(wake):
    _, _, _, _, l = wake
    a = 0.75
    wk = _sinuous(l, a)
    beta = wk.imag + 0.01
    r = minimize_scalar(lambda om: -l.gain(a, om, discount=beta),
                        bounds=(wk.real - 0.2, wk.real + 0.2), method="bounded")
    assert abs(r.x - wk.real) < 2e-3
    mu, resp, forc, _ = l.modes(a)
    k = np.argmin(np.abs(mu - wk))
    s, f, q = l.resolvent(a, r.x, k=1, discount=beta)
    assert l.alignment(q[:, 0], resp[:, k]) > 0.999
    assert l.alignment(f[:, 0], forc[:, k]) > 0.999


def test_resolvent_lower_bound_stable_poiseuille():
    """sigma_1(omega) >= 1/dist(omega, spectrum) for real omega (stable flow)."""
    g = Grid(64, "interval")
    U, Up, _ = poiseuille(g.y)
    l = LNS(g, U, Up, 2000.0)
    mu = l.eigenvalues(1.0)
    assert np.max(mu.imag) < 0  # sub-critical
    for om in np.linspace(0.0, 1.0, 21):
        assert l.gain(1.0, om) >= (1 - 1e-8) / np.min(np.abs(om - mu))


def test_wake_absolute_instability_threshold_and_pinch():
    g = Grid(96, "infinite", L=2.0)

    def saddle(Lam, a0=0.995 - 1.005j, w0=0.988 - 0.004j):
        U, _, Upp = monkewitz_wake(g.y_finite, Lam)
        s = LocalStability(g, U, Upp)
        return s, s.saddle(a0, w0)

    _, (_, w_au) = saddle(-0.95)
    _, (_, w_cu) = saddle(-0.85)
    assert w_au.imag > 0 > w_cu.imag
    s, (a0, w0) = saddle(-1.0, 1.09 - 0.75j, 0.98 + 0.09j)
    _, is_pinch = s.pinch_check(a0, w0, omega_i_top=0.5)
    assert is_pinch
    from scipy.optimize import brentq
    Lc = brentq(lambda L: saddle(L)[1][1].imag, -0.95, -0.85, xtol=1e-8)
    assert abs(Lc - (-0.90383)) < 1e-4  # regression on this code's converged value
