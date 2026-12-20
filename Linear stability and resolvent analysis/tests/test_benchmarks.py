"""Published benchmarks.  Tolerances reflect the number of digits the
reference values are published with (see README for provenance)."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from lsr.cheb import Grid
from lsr.lns import LNS
from lsr.profiles import poiseuille, tanh_mixing_layer
from lsr.stability import LocalStability

ORSZAG_C = 0.23752649 + 0.00373967j  # Orszag (1971), Re = 1e4, alpha = 1


def test_orszag_poiseuille_orr_sommerfeld():
    g = Grid(96, "interval")
    U, Up, Upp = poiseuille(g.y)
    c = LocalStability(g, U, Upp, Re=1e4).least_stable(1.0)  # omega = c for alpha = 1
    assert abs(c - ORSZAG_C) < 1e-8


def test_orszag_poiseuille_primitive_lns():
    g = Grid(96, "interval")
    U, Up, _ = poiseuille(g.y)
    w = LNS(g, U, Up, 1e4).eigenvalues(1.0)
    c = w[np.argmax(w.imag)]
    assert abs(c - ORSZAG_C) < 1e-8


def _michalke(N=96):
    g = Grid(N, "infinite", L=3.0)
    U, _, Upp = tanh_mixing_layer(g.y_finite, R=1.0, Ubar=0.5)
    return LocalStability(g, U, Upp)


def test_michalke_1964_temporal_maximum():
    s = _michalke()
    r = minimize_scalar(lambda a: -s.least_stable(a).imag, bounds=(0.3, 0.6),
                        method="bounded", options={"xatol": 1e-9})
    # published: (alpha c_i)_max = 0.0949 at alpha = 0.4446
    assert abs(-r.fun - 0.0949) < 5e-5
    assert abs(r.x - 0.4446) < 5e-4
    # regression on the converged value of this code
    assert abs(-r.fun - 0.0948510502) < 1e-9


def test_michalke_1965_spatial_point():
    s = _michalke()
    a = s.spatial_newton(0.2067, 0.40 - 0.23j, omega_ref=s.least_stable(0.40))
    # published: beta = 0.2067 -> alpha_r = 0.4031, -alpha_i = 0.2284.
    # This code: 0.403152 - 0.228424i, i.e. alpha_r differs by 5e-5
    # (0.403152 would round to 0.4032); -alpha_i agrees to all 4 digits.
    assert abs(a.real - 0.4031) < 1e-4
    assert abs(-a.imag - 0.2284) < 5e-5
    # regression on the converged value of this code
    assert abs(a - (0.4031519 - 0.2284241j)) < 1e-6


def test_huerre_monkewitz_1985_threshold():
    g = Grid(64, "infinite", L=3.0)

    def w0i(R, a0=0.2589 - 0.4789j, w0=0.3846 + 0.0015j):
        U, _, Upp = tanh_mixing_layer(g.y_finite, R=R, Ubar=1.0)
        s = LocalStability(g, U, Upp)
        return s.saddle(a0, w0)[1].imag

    Rt = brentq(w0i, 1.30, 1.33, xtol=1e-8)
    assert abs(Rt - 1.315) < 1e-3  # published: R_t = 1.315


def test_viscous_tends_to_inviscid():
    g = Grid(128, "infinite", L=3.0)
    U, _, Upp = tanh_mixing_layer(g.y_finite, R=1.0, Ubar=0.5)
    inv = LocalStability(g, U, Upp).least_stable(0.4449).imag
    errs = [abs(LocalStability(g, U, Upp, Re=Re).least_stable(0.4449).imag - inv)
            for Re in (1e3, 1e4, 1e5)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 5e-5
