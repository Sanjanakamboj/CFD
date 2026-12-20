"""Discretisation sanity checks: Chebyshev differentiation and quadrature on
the mapped infinite domain, exact symmetries of the Rayleigh problem, and
grid convergence."""
import numpy as np
import pytest

from lsr.cheb import Grid
from lsr.profiles import monkewitz_wake, tanh_mixing_layer
from lsr.stability import LocalStability


def test_mapped_derivatives_and_quadrature():
    g = Grid(80, "infinite", L=3.0)
    y = g.y_finite
    U, Up, Upp = tanh_mixing_layer(y, R=1.0, Ubar=1.0)
    # spectral derivatives of the analytic profile agree with the formulae
    assert np.max(np.abs(g.D1 @ U - Up)) < 1e-9
    assert np.max(np.abs(g.D2 @ U - Upp)) < 1e-7
    # integral of sech^2 over the real line is 2
    assert abs(g.integrate(Up) - 2.0) < 1e-10


def test_wake_profile_derivatives_general_N():
    # analytic derivatives vs central finite differences (grid independent)
    y = np.linspace(-3.0, 3.0, 61) + 0.0123
    for N in (1, 2, 4):
        h = 1e-5
        U, Up, Upp = monkewitz_wake(y, -0.7, N)
        fd1 = (monkewitz_wake(y + h, -0.7, N)[0] - monkewitz_wake(y - h, -0.7, N)[0]) / (2 * h)
        fd2 = (monkewitz_wake(y + h, -0.7, N)[1] - monkewitz_wake(y - h, -0.7, N)[1]) / (2 * h)
        assert np.max(np.abs(fd1 - Up)) < 1e-8
        assert np.max(np.abs(fd2 - Upp)) < 1e-7
        # U(+-1) = mean velocity 1 by construction
        assert abs(monkewitz_wake(np.array([1.0]), -0.7, N)[0][0] - 1.0) < 1e-14
    # spectral derivatives on the mapped grid for the smooth N = 1, 2 profiles
    g = Grid(128, "infinite", L=2.0)
    for N in (1, 2):
        U, Up, Upp = monkewitz_wake(g.y_finite, -0.7, N)
        assert np.max(np.abs(g.D1 @ U - Up)) < 1e-10
        assert np.max(np.abs(g.D2 @ U - Upp)) < 1e-8


def _ml(N=96, R=1.0, Ubar=0.5, L=3.0):
    g = Grid(N, "infinite", L=L)
    U, _, Upp = tanh_mixing_layer(g.y_finite, R=R, Ubar=Ubar)
    return LocalStability(g, U, Upp)


def test_galilean_shift_and_symmetry():
    """Rayleigh: U -> U + c0 shifts omega by alpha*c0 (exact); for
    U = 0.5(1 + tanh y) the unstable mode has c_r = 0.5 by symmetry."""
    a = 0.4449
    w_half = _ml(Ubar=0.5).least_stable(a)
    assert abs(w_half.real / a - 0.5) < 1e-10
    w_tanh = _ml(R=1.0, Ubar=1.0).least_stable(a)  # U = 1 + tanh y = 2 * (0.5(1+tanh))
    assert abs(w_tanh - 2 * w_half) < 1e-10


def test_grid_convergence_is_spectral():
    ref = _ml(N=160).least_stable(0.4449).imag
    e48 = abs(_ml(N=48).least_stable(0.4449).imag - ref)
    e64 = abs(_ml(N=64).least_stable(0.4449).imag - ref)
    e96 = abs(_ml(N=96).least_stable(0.4449).imag - ref)
    assert e48 < 1e-5 and e64 < 1e-8 and e96 < 1e-11
    assert e64 < e48 / 20 and e96 < e64 / 100


@pytest.mark.parametrize("L", [2.0, 4.0])
def test_mapping_parameter_insensitive(L):
    assert abs(_ml(N=128, L=L).least_stable(0.4449).imag
               - _ml(N=128, L=3.0).least_stable(0.4449).imag) < 1e-10


def test_companion_matches_secant_spatial():
    s = _ml(N=80)
    a_newton = s.spatial_newton(0.2067, 0.40 - 0.23j, omega_ref=s.least_stable(0.40))
    al = s.spatial_spectrum(0.2067)
    assert np.min(np.abs(al - a_newton)) < 1e-10


def test_wake_linear_scaling_with_lambda():
    """Inviscid wake: U - U_inf = 2 Lam F(y), so omega_i scales with |Lam|."""
    g = Grid(96, "infinite", L=2.0)
    out = []
    for Lam in (-0.5, -1.0):
        U, _, Upp = monkewitz_wake(g.y_finite, Lam)
        out.append(LocalStability(g, U, Upp).least_stable(0.8, parity="even").imag)
    assert abs(out[1] - 2 * out[0]) < 1e-10


def test_mapped_interval_grid():
    """Finite algebraic map: endpoints at +-Y, spectral derivative and
    quadrature of a function with thin layers at y = +-0.5."""
    from lsr.cheb import Grid
    g = Grid(128, "mapped", L=1.0, b=8.0)
    assert abs(g.y[0] - 8.0) < 1e-12 and abs(g.y[-1] + 8.0) < 1e-12
    f = np.tanh((g.y - 0.5) / 0.1) - np.tanh((g.y + 0.5) / 0.1)
    fp = (1 - np.tanh((g.y - 0.5) / 0.1) ** 2 - 1 + np.tanh((g.y + 0.5) / 0.1) ** 2) / 0.1
    assert np.max(np.abs(g.D1 @ f - fp)) < 1e-4  # interval grid: O(1) error here
    assert abs(g.integrate(f) - (-2.0)) < 1e-8  # integral of f over [-8, 8] = -2 * 2 * 0.5
