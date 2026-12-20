"""Local stability of a computed time-averaged wake (parallel-flow
approximation at each streamwise station x0).

Pipeline per station:
  1. interpolate the mean streamwise velocity from unstructured cell centres
     onto a fine uniform line x = x0 (linear Delaunay interpolation);
  2. optionally symmetrise, U(y) <- (U(y) + U(-y))/2 (the time-mean cylinder
     wake is symmetric; this removes sampling noise);
  3. smooth with a penalised cubic spline (GCV-chosen smoothing,
     scipy.interpolate.make_smoothing_spline) and evaluate U, U' on a
     Chebyshev grid on [-Y, Y], mapped to cluster points near the shear layers;
  4. build the primitive-variable LNS operator (needs U and U' only, never
     U'' of noisy data) with u = v = 0 at y = +-Y.

The parallel-flow assumption is poor where the mean flow changes quickly in
x (near wake / recirculation bubble); results there are indicative only.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator, make_smoothing_spline

from .cheb import Grid
from .lns import LNS


class MeanField:
    def __init__(self, x, y, U):
        self.interp = LinearNDInterpolator(np.column_stack([x, y]), U)
        self.ymax = float(np.max(np.abs(y)))

    def profile(self, x0, Y, n_line=801, symmetrise=True, lam=None):
        yl = np.linspace(-Y, Y, n_line)
        u = self.interp(np.full_like(yl, x0), yl)
        if np.any(np.isnan(u)):
            raise ValueError(f"line x = {x0} leaves the data region")
        if symmetrise:
            u = 0.5 * (u + u[::-1])
        spl = make_smoothing_spline(yl, u, lam=lam)
        return spl


def lns_at_station(field: MeanField, x0, Re, N=96, Y=8.0, grid="mapped", L=1.0, **kw):
    """grid = "mapped" clusters collocation points in |y| < ~L (thin shear
    layers of the near wake); "interval" is the plain Chebyshev grid on [-Y, Y],
    whose points cluster at y = +-Y instead."""
    g = Grid(N, "mapped", L=L, b=Y) if grid == "mapped" else Grid(N, "interval", a=-Y, b=Y)
    spl = field.profile(x0, Y, **kw)
    U = spl(g.y)
    Up = spl.derivative(1)(g.y)
    return LNS(g, U, Up, Re), g, U


def sinuous_parity(l, q):
    n = l.n
    v = q[n:2 * n]
    e, o = np.linalg.norm(v + v[::-1]), np.linalg.norm(v - v[::-1])
    return e / (e + o)


def most_unstable_sinuous(l, alphas):
    """Temporal growth of the least-stable sinuous mode over real alpha."""
    out = []
    for a in alphas:
        L, E = l.operators(a)
        import scipy.linalg as sla
        mu, V = sla.eig(L, 1j * E)
        ok = np.isfinite(mu) & (np.abs(mu) < 1e3)
        mu, V = mu[ok], V[:, ok]
        par = np.array([sinuous_parity(l, V[:, k]) for k in range(V.shape[1])])
        cand = mu[par > 0.9]
        out.append(cand[np.argmax(cand.imag)])
    return np.array(out)
