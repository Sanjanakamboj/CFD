"""Parallel base-flow profiles U(y) with analytic first and second derivatives.

Every function returns (U, dU/dy, d2U/dy2) evaluated on an array y
(+-inf is allowed: values at infinity are the far-field limits).
"""
from __future__ import annotations

import numpy as np

ASINH1 = np.arcsinh(1.0)  # = ln(1 + sqrt 2) = 0.8813735870...


def _clip(y):
    return np.clip(np.asarray(y, dtype=float), -60.0, 60.0)


def tanh_mixing_layer(y, R: float = 1.0, Ubar: float = 1.0):
    """U = Ubar (1 + R tanh y).

    Ubar = 0.5, R = 1 gives Michalke's profile U = 0.5 (1 + tanh y)
    (Michalke 1964, 1965); Ubar = 1 with R = (U1-U2)/(U1+U2) is the
    Monkewitz & Huerre (1982) / Huerre & Monkewitz (1985) form.
    """
    yc = _clip(y)
    t = np.tanh(yc)
    s2 = 1.0 - t**2  # sech^2
    U = Ubar * (1.0 + R * t)
    Up = Ubar * R * s2
    Upp = -2.0 * Ubar * R * s2 * t
    return U, Up, Upp


def monkewitz_wake(y, Lam: float, N: float = 1.0):
    """Wake family of Monkewitz (1988, Phys. Fluids 31, 999):

        U(y) = 1 - Lam + 2 Lam F(y),
        F(y) = 1 / (1 + sinh^{2N}(y * asinh(1))).

    Velocities are scaled by the mean velocity (U_c + U_inf)/2 and y by the
    half-width b where U = mean velocity (F(1) = 1/2).  Lam = (U_c - U_inf) /
    (U_c + U_inf) < 0 for a wake; Lam = -1 is zero centre-line velocity and
    Lam < -1 is reverse flow.  N = 1 gives F = sech^2(asinh(1) y).
    """
    if N < 1:
        raise ValueError("N >= 1 required for a smooth profile")
    a = ASINH1
    yc = _clip(y)
    # sinh^{2N} grows fast; clip harder for large N to avoid overflow
    lim = min(60.0, 300.0 / (2.0 * N * a))
    yc = np.clip(yc, -lim, lim)
    s = np.sinh(a * yc)
    c = np.cosh(a * yc)
    abs_s = np.abs(s)
    sgn = np.sign(s)
    G = abs_s ** (2 * N)
    Gp = 2 * N * a * sgn * abs_s ** (2 * N - 1) * c
    Gpp = 2 * N * a**2 * ((2 * N - 1) * abs_s ** (2 * N - 2) * c**2 + G)
    F = 1.0 / (1.0 + G)
    Fp = -Gp * F**2
    Fpp = -Gpp * F**2 + 2.0 * Gp**2 * F**3
    U = 1.0 - Lam + 2.0 * Lam * F
    return U, 2.0 * Lam * Fp, 2.0 * Lam * Fpp


def poiseuille(y):
    """Plane Poiseuille flow U = 1 - y^2 on y in [-1, 1]."""
    y = np.asarray(y, dtype=float)
    return 1.0 - y**2, -2.0 * y, -2.0 * np.ones_like(y)
