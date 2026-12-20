"""Local (parallel-flow) linear stability: Orr-Sommerfeld and Rayleigh.

Normal modes: psi'(x, y, t) = phi(y) exp(i(alpha x - omega t)), so
omega_i > 0 is temporal growth and alpha_i < 0 is spatial growth (x > 0).

Orr-Sommerfeld, multiplied by alpha (omega = alpha c):

    (alpha U - omega)(D^2 - alpha^2) phi - alpha U'' phi
        = (1 / (i Re)) (D^2 - alpha^2)^2 phi,

with phi, phi' -> 0 as |y| -> inf (or at walls).  Rayleigh: Re -> inf,
phi -> 0 only.

Temporal problem (alpha given): generalized eigenproblem A phi = omega B phi.
Spatial problem (omega given): polynomial eigenproblem in alpha (cubic for
Rayleigh, quartic for Orr-Sommerfeld), solved by companion linearisation
(e.g. Bridges & Morris 1984, J. Comput. Phys. 55, 437) and, independently,
by secant iteration on the temporal dispersion relation omega(alpha).
Absolute instability: saddle point d omega / d alpha = 0 of the analytically
continued temporal branch (Briggs-Bers; Huerre & Monkewitz 1990).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .cheb import Grid
from .dispersion import DispersionRelation


class LocalStability(DispersionRelation):
    """Orr-Sommerfeld (Re given) or Rayleigh (Re=None) stability of U(y)."""

    def __init__(self, grid: Grid, U, Upp, Re: float | None = None):
        self.g = grid
        self.U = np.asarray(U, dtype=float)
        self.Upp = np.asarray(Upp, dtype=float)
        self.Re = Re
        self.viscous = Re is not None
        n = grid.N + 1
        self.I = np.eye(n)
        if self.viscous:
            self.idx = np.arange(n)  # full grid, BC rows replaced
        else:
            self.idx = np.arange(1, n - 1)  # Dirichlet phi = 0 built in

    # ------------------------------------------------------------------
    # temporal problem
    # ------------------------------------------------------------------
    def temporal_matrices(self, alpha):
        g, U, Upp, I = self.g, np.diag(self.U), np.diag(self.Upp), self.I
        a2 = alpha * alpha
        lap = g.D2 - a2 * I
        A = alpha * (U @ lap) - alpha * Upp
        B = lap.astype(complex)
        if not self.viscous:
            ix = np.ix_(self.idx, self.idx)
            return A[ix].astype(complex), B[ix]
        c = 1.0 / (1j * self.Re)
        A = A - c * (g.D4 - 2 * a2 * g.D2 + a2 * a2 * I)
        A = A.astype(complex)
        n = g.N + 1
        for r, row in ((0, I[0]), (n - 1, I[n - 1]),
                       (1, g.Dxi[0]), (n - 2, g.Dxi[n - 1])):
            A[r, :] = row
            B[r, :] = 0.0
        return A, B

    def temporal_spectrum(self, alpha, vectors=False, omega_max=1e4):
        A, B = self.temporal_matrices(alpha)
        if self.viscous:
            if vectors:
                w, V = sla.eig(A, B)
            else:
                w = sla.eig(A, B, right=False)
        else:
            M = np.linalg.solve(B, A)
            if vectors:
                w, V = np.linalg.eig(M)
            else:
                w = np.linalg.eigvals(M)
        ok = np.isfinite(w) & (np.abs(w) < omega_max)
        if not vectors:
            return w[ok]
        return w[ok], self._full(V[:, ok])

    def _full(self, V):
        """Return eigenvectors on the full grid (zeros at Dirichlet ends)."""
        if self.viscous:
            return V
        n = self.g.N + 1
        out = np.zeros((n, V.shape[1]), dtype=complex)
        out[self.idx, :] = V
        return out

    def parity(self, phi):
        """1 for even phi(y) (sinuous mode of a symmetric wake), 0 for odd."""
        e = np.linalg.norm(phi + phi[::-1])
        o = np.linalg.norm(phi - phi[::-1])
        return e / (e + o)

    def least_stable(self, alpha, parity: str | None = None, vectors=False):
        """Eigenvalue with largest omega_i, optionally restricted to even
        ('even' = sinuous for symmetric wakes) or odd eigenfunctions."""
        w, V = self.temporal_spectrum(alpha, vectors=True)
        if parity is not None:
            p = np.array([self.parity(V[:, k]) for k in range(V.shape[1])])
            keep = p > 0.9 if parity == "even" else p < 0.1
            w, V = w[keep], V[:, keep]
        k = np.argmax(w.imag)
        return (w[k], V[:, k]) if vectors else w[k]

    def track(self, alpha, omega_ref):
        """Temporal eigenvalue at (complex) alpha nearest to omega_ref."""
        w = self.temporal_spectrum(alpha)
        return w[np.argmin(np.abs(w - omega_ref))]

    # ------------------------------------------------------------------
    # spatial problem
    # ------------------------------------------------------------------
    def spatial_spectrum(self, omega, alpha_max=50.0):
        """All alpha for real or complex omega via companion linearisation."""
        g = self.g
        U, Upp, I = np.diag(self.U), np.diag(self.Upp), self.I
        D2 = g.D2
        if not self.viscous:
            ix = np.ix_(self.idx, self.idx)
            A0 = (-omega * D2)[ix]
            A1 = (U @ D2 - Upp)[ix]
            A2 = (omega * I)[ix]
            A3 = (-U)[ix]
            mats = [A0, A1, A2, A3]
        else:
            c = 1.0 / (1j * self.Re)
            A0 = -omega * D2 - c * g.D4
            A1 = U @ D2 - Upp
            A2 = omega * I + 2 * c * D2
            A3 = -U
            A4 = -c * I
            mats = [m.astype(complex) for m in (A0, A1, A2, A3, A4)]
            n = g.N + 1
            for r, row in ((0, I[0]), (n - 1, I[n - 1]),
                           (1, g.Dxi[0]), (n - 2, g.Dxi[n - 1])):
                for k, m in enumerate(mats):
                    m[r, :] = row if k == 0 else 0.0
        p = len(mats) - 1
        m = mats[0].shape[0]
        Z = np.zeros((m, m), dtype=complex)
        Id = np.eye(m)
        Lc = np.block([[Id if j == i + 1 else Z for j in range(p)]
                       for i in range(p - 1)]
                      + [[-mats[j] for j in range(p)]])
        Mc = sla.block_diag(*([Id] * (p - 1) + [mats[p]]))
        a = sla.eig(Lc, Mc, right=False)
        ok = np.isfinite(a) & (np.abs(a) < alpha_max)
        return a[ok]
