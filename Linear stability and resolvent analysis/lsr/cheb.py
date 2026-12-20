"""Chebyshev collocation: Gauss-Lobatto points, differentiation matrices,
Clenshaw-Curtis weights, and coordinate mappings.

References
----------
L. N. Trefethen, *Spectral Methods in MATLAB*, SIAM (2000): `cheb`, `clencurt`.
C. E. Grosch & S. A. Orszag, J. Comput. Phys. 25, 273-296 (1977): algebraic
mapping of the Chebyshev interval onto an infinite domain.
"""
from __future__ import annotations

import numpy as np


def cheb(N: int):
    """Chebyshev-Gauss-Lobatto points x_j = cos(pi j / N), j = 0..N, and the
    first-derivative collocation matrix (Trefethen 2000, program cheb.m)."""
    if N < 1:
        raise ValueError("N must be >= 1")
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))  # negative-sum trick
    return x, D


def clencurt(N: int):
    """Clenshaw-Curtis quadrature weights on the Gauss-Lobatto points
    (Trefethen 2000, program clencurt.m)."""
    theta = np.pi * np.arange(N + 1) / N
    x = np.cos(theta)
    w = np.zeros(N + 1)
    ii = np.arange(1, N)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N**2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
        v -= np.cos(N * theta[ii]) / (N**2 - 1)
    else:
        w[0] = w[N] = 1.0 / N**2
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[ii]) / (4 * k**2 - 1)
    w[ii] = 2.0 * v / N
    return x, w


class Grid:
    """Collocation grid in the physical coordinate y.

    kind = "infinite": algebraic map y = L xi / sqrt(1 - xi^2), xi in [-1, 1],
        so y in (-inf, inf); half of the points lie in |y| < L.
    kind = "interval": linear map of xi in [-1, 1] onto [a, b].
    kind = "mapped": finite-interval version of the algebraic map,
        y = L xi / sqrt(1 - xi^2 + (L/Y)^2), xi in [-1, 1] -> y in [-Y, Y]
        (b = Y); points cluster in |y| < ~L, where the shear layers are.

    Attributes: y, xi, D1..D4 (d^k/dy^k), Dxi (d/dxi), w (quadrature
    weights for integrals over y; zero at y = +-inf).
    """

    def __init__(self, N: int, kind: str = "infinite", L: float = 3.0,
                 a: float = -1.0, b: float = 1.0):
        self.N, self.kind = N, kind
        xi, Dxi = cheb(N)
        _, wxi = clencurt(N)
        self.xi, self.Dxi = xi, Dxi
        if kind == "infinite":
            self.L = L
            one_m = 1.0 - xi**2
            with np.errstate(divide="ignore"):
                y = L * xi / np.sqrt(one_m)
            y[0], y[-1] = np.inf, -np.inf
            dxidy = one_m**1.5 / L
            w = np.zeros_like(xi)
            w[1:-1] = wxi[1:-1] * L / one_m[1:-1] ** 1.5
        elif kind == "mapped":
            Y = b
            c2 = (L / Y) ** 2
            q = 1.0 - xi**2 + c2
            y = L * xi / np.sqrt(q)
            dydxi = L * (1.0 + c2) / q**1.5
            dxidy = 1.0 / dydxi
            w = wxi * dydxi
            self.L = L
        elif kind == "interval":
            y = 0.5 * (b - a) * xi + 0.5 * (b + a)
            dxidy = np.full_like(xi, 2.0 / (b - a))
            w = wxi * 0.5 * (b - a)
        else:
            raise ValueError(kind)
        self.y, self.w = y, w
        D1 = dxidy[:, None] * Dxi
        self.D1 = D1
        self.D2 = D1 @ D1
        self.D3 = D1 @ self.D2
        self.D4 = self.D2 @ self.D2

    @property
    def y_finite(self):
        """y with the two points at infinity clipped (for evaluating profiles)."""
        return np.clip(self.y, -60.0, 60.0)

    def integrate(self, f):
        return np.sum(self.w * f)
