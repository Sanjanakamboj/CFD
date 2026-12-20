"""Linearised Navier-Stokes (primitive variables) about a parallel flow U(y):
temporal eigenvalues and the local resolvent (input-output) operator.

Perturbation q = (u, v, p)(y) exp(i(alpha x - omega t)), forcing f = (f_u, f_v):

    -i omega u + i alpha U u + U' v + i alpha p - nu (D^2 - alpha^2) u = f_u
    -i omega v + i alpha U v        + D p       - nu (D^2 - alpha^2) v = f_v
                 i alpha u + D v = 0

i.e.  (-i omega E + L) q = B f,  E = diag(I, I, 0).
Eigenvalues: L q = i omega E q.  Resolvent: q_uv = R(omega) f with
R = C (-i omega E + L)^{-1} B.  Gains are measured in the kinetic-energy
norm  ||q||^2 = int (|u|^2 + |v|^2) dy  (Clenshaw-Curtis quadrature), so

    sigma_1(omega) = max_f ||R f|| / ||f||
                   = largest singular value of W^{1/2} R W^{-1/2}.

A "discounted" resolvent (Jovanovic 2004; Yeh & Taira 2019, JFM 867, 572)
evaluates R at omega + i*beta, beta > max growth rate, so that the
input-output gain is defined for unstable profiles too.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .cheb import Grid
from .dispersion import DispersionRelation


class LNS(DispersionRelation):
    def __init__(self, grid: Grid, U, Up, Re: float):
        self.g = grid
        self.U = np.asarray(U, float)
        self.Up = np.asarray(Up, float)
        self.Re = Re
        n = grid.N + 1
        self.n = n
        self.inner = np.arange(1, n - 1)
        w = grid.w[self.inner]
        self.sqw = np.sqrt(np.concatenate([w, w]))

    def operators(self, alpha):
        g, n, nu = self.g, self.n, 1.0 / self.Re
        I, Z = np.eye(n), np.zeros((n, n))
        lap = g.D2 - alpha**2 * I
        A = 1j * alpha * np.diag(self.U) - nu * lap
        L = np.block([[A, np.diag(self.Up), 1j * alpha * I],
                      [Z, A, g.D1],
                      [1j * alpha * I, g.D1, Z]]).astype(complex)
        E = sla.block_diag(I, I, Z).astype(complex)
        # boundary conditions u = v = 0 at both ends (far field or walls)
        for r in (0, n - 1, n, 2 * n - 1):
            L[r, :] = 0.0
            L[r, r] = 1.0
            E[r, :] = 0.0
        if g.kind == "infinite":
            # At y = +-inf the mapped D1 rows vanish, so continuity would
            # reduce to u = 0 (a duplicate BC, singular pencil).  Use the
            # far-field condition p -> 0 instead.
            for r in (2 * n, 3 * n - 1):
                L[r, :] = 0.0
                L[r, r] = 1.0
        return L, E

    def eigenvalues(self, alpha, vectors=False, omega_max=1e3):
        L, E = self.operators(alpha)
        if vectors:
            mu, V = sla.eig(L, 1j * E)
        else:
            mu = sla.eig(L, 1j * E, right=False)
        ok = np.isfinite(mu) & (np.abs(mu) < omega_max)
        return (mu[ok], V[:, ok]) if vectors else mu[ok]

    def track(self, alpha, omega_ref):
        """Temporal eigenvalue at (complex) alpha nearest omega_ref."""
        w = self.eigenvalues(alpha)
        return w[np.argmin(np.abs(w - omega_ref))]

    def _BC(self):
        n, ii = self.n, self.inner
        m = len(ii)
        B = np.zeros((3 * n, 2 * m))
        B[ii, np.arange(m)] = 1.0
        B[n + ii, m + np.arange(m)] = 1.0
        C = B.T.copy()  # select interior u, v
        return B, C

    def resolvent(self, alpha, omega, k=1, discount=0.0):
        """Leading k gains and (forcing, response) shapes at frequency omega
        (+ i*discount).  Shapes are returned on the interior grid as stacked
        (u, v) vectors, normalised to unit energy."""
        L, E = self.operators(alpha)
        B, C = self._BC()
        z = omega + 1j * discount
        M = -1j * z * E + L
        H = C @ np.linalg.solve(M, B)
        Hw = self.sqw[:, None] * H / self.sqw[None, :]
        Us, s, Vh = np.linalg.svd(Hw)
        resp = Us[:, :k] / self.sqw[:, None]
        forc = Vh.conj().T[:, :k] / self.sqw[:, None]
        return s[:k], forc, resp

    def gain(self, alpha, omega, discount=0.0):
        L, E = self.operators(alpha)
        B, C = self._BC()
        z = omega + 1j * discount
        H = C @ np.linalg.solve(-1j * z * E + L, B)
        Hw = self.sqw[:, None] * H / self.sqw[None, :]
        return np.linalg.svd(Hw, compute_uv=False)[0]

    def modes(self, alpha):
        """Eigenvalues omega_k, direct modes C q_k and 'adjoint forcing'
        shapes W^{-1} B^T y_k (interior stacked (u, v)), where y_k are left
        eigenvectors.  Near a pole the resolvent is rank one:
        R(z) ~ (C q_k)(y_k^H B . ) / (-i (z - omega_k) y_k^H E q_k),
        so the optimal response -> C q_k and the optimal forcing
        -> W^{-1} B^T y_k."""
        L, E = self.operators(alpha)
        mu, vl, vr = sla.eig(L, 1j * E, left=True, right=True)
        ok = np.isfinite(mu) & (np.abs(mu) < 1e3)
        mu, vl, vr = mu[ok], vl[:, ok], vr[:, ok]
        B, C = self._BC()
        resp = C @ vr
        forc = (B.T @ vl) / (self.sqw[:, None] ** 2)
        return mu, resp, forc, vr

    def alignment(self, a, b):
        """|<a, b>_W| / (||a||_W ||b||_W) in the energy norm (1 = parallel)."""
        return abs(self.energy_inner(a, b)) / np.sqrt(
            self.energy_inner(a, a).real * self.energy_inner(b, b).real)

    def energy_inner(self, a, b):
        """Energy inner product of two stacked interior (u, v) vectors."""
        w2 = self.sqw**2
        return np.sum(w2 * np.conj(a) * b)

    def uv_interior(self, q):
        """Extract stacked interior (u, v) from a full state vector."""
        n, ii = self.n, self.inner
        return np.concatenate([q[ii], q[n + ii]])
