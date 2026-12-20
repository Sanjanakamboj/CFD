"""Operator-independent dispersion-relation tools.

Any class providing ``track(alpha, omega_ref)`` -- the temporal eigenvalue
omega at (complex) alpha nearest omega_ref -- gets spatial roots, saddle
points (absolute instability) and the Briggs-Bers pinch check.  Used by the
Orr-Sommerfeld/Rayleigh solver and by the primitive-variable LNS operator.
"""
from __future__ import annotations

import numpy as np


class DispersionRelation:
    def track(self, alpha, omega_ref):  # pragma: no cover - interface
        raise NotImplementedError

    def spatial_newton(self, omega, alpha0, omega_ref=None, tol=1e-12,
                       maxit=60):
        """Complex alpha with omega(alpha) = omega (real) on the temporal
        branch nearest omega_ref, by secant iteration."""
        ref = self.track(alpha0, omega if omega_ref is None else omega_ref)
        a0, f0 = alpha0, ref - omega
        a1 = alpha0 + 1e-3 * (1 + 1j)
        w1 = self.track(a1, ref)
        f1 = w1 - omega
        for _ in range(maxit):
            a2 = a1 - f1 * (a1 - a0) / (f1 - f0)
            w2 = self.track(a2, w1)
            a0, f0, a1, f1, w1 = a1, f1, a2, w2 - omega, w2
            if abs(a1 - a0) < tol:
                return a1
        raise RuntimeError("spatial_newton did not converge")

    # ------------------------------------------------------------------
    # absolute instability: saddle point of omega(alpha)
    # ------------------------------------------------------------------
    def _derivs(self, a, ref, h):
        f = {k: self.track(a + k * h, ref) for k in (-2, -1, 0, 1, 2)}
        d1 = (-f[2] + 8 * f[1] - 8 * f[-1] + f[-2]) / (12 * h)
        d2 = (-f[2] + 16 * f[1] - 30 * f[0] + 16 * f[-1] - f[-2]) / (12 * h * h)
        return f[0], d1, d2

    def saddle(self, alpha0, omega_ref, h=1e-2, tol=1e-9, maxit=60):
        """Newton iteration for d omega/d alpha = 0 with 5-point complex-
        analytic finite differences.  Returns (alpha_0, omega_0)."""
        a = complex(alpha0)
        ref = self.track(a, omega_ref)
        for _ in range(maxit):
            ref, d1, d2 = self._derivs(a, ref, h)
            da = -d1 / d2
            if abs(da) > 0.2:  # damp large steps
                da *= 0.2 / abs(da)
            a += da
            if abs(da) < tol:
                break
        else:
            raise RuntimeError("saddle search did not converge")
        return a, self.track(a, ref)

    def pinch_check(self, alpha0, omega0, omega_i_top, n_steps=40, h=1e-2):
        """Follow the two spatial roots alpha_+-(omega) that coalesce at the
        saddle (alpha0, omega0) as omega moves up the vertical line
        omega = omega0_r + i s, s from omega0_i to omega_i_top (chosen above
        the maximum temporal growth rate).  Briggs-Bers: the saddle is a
        pinch point if, at the top, the two roots lie in opposite half
        alpha-planes (one k+ branch with alpha_i > 0, one k- with
        alpha_i < 0).  Returns (paths, is_pinch)."""
        _, _, d2 = self._derivs(alpha0, omega0, h)
        ds = 1e-3
        dom = 1j * ds
        root = np.sqrt(2 * dom / d2)
        paths = []
        for sign in (+1, -1):
            a = alpha0 + sign * root
            w_target = omega0 + dom
            a = self.spatial_newton(w_target, a, omega_ref=w_target)
            path = [a]
            for s in np.linspace(omega0.imag + ds, omega_i_top, n_steps)[1:]:
                w_target = omega0.real + 1j * s
                a = self.spatial_newton(w_target, a, omega_ref=w_target)
                path.append(a)
            paths.append(np.array(path))
        top = [p[-1].imag for p in paths]
        return paths, (min(top) < 0.0 < max(top))
