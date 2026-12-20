"""The PDE residuals must vanish on exact solutions and must not vanish on wrong ones."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pinnflow.physics import burgers_residual, kovasznay, ns_steady_residual, rel_l2, rel_l2_gauge  # noqa: E402

torch.set_default_dtype(torch.float64)


def _pts(n, lo, hi, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(lo[i] + (hi[i] - lo[i]) * torch.rand(n, 1, generator=g)).requires_grad_(True) for i in range(len(lo))]


def test_burgers_residual_zero_on_viscous_shock():
    # exact travelling-wave solution u = c - a tanh(a (x - c t) / (2 nu))
    nu, a, c = 0.05, 0.8, 0.3
    x, t = _pts(2000, [-1, 0], [1, 1])

    def u_fn(x, t):
        return c - a * torch.tanh(a * (x - c * t) / (2 * nu))

    r = burgers_residual(u_fn, x, t, nu)
    assert r.abs().max().item() < 1e-10


def test_burgers_residual_detects_wrong_viscosity():
    nu, a, c = 0.05, 0.8, 0.3
    x, t = _pts(2000, [-1, 0], [1, 1])

    def u_fn(x, t):
        return c - a * torch.tanh(a * (x - c * t) / (2 * nu))

    r = burgers_residual(u_fn, x, t, 2 * nu)
    assert r.abs().max().item() > 1e-2


def test_ns_residual_zero_on_kovasznay():
    re = 40.0
    x, y = _pts(3000, [-0.5, -0.5], [1.0, 1.5])
    rx, ry, rc = ns_steady_residual(lambda x, y: kovasznay(x, y, re), x, y, 1.0 / re)
    for r in (rx, ry, rc):
        assert r.abs().max().item() < 1e-10


def test_ns_residual_detects_wrong_pressure():
    re = 40.0
    x, y = _pts(3000, [-0.5, -0.5], [1.0, 1.5])

    def wrong(x, y):
        u, v, p = kovasznay(x, y, re)
        return u, v, p + 0.1 * torch.sin(math.pi * x)  # non-constant pressure perturbation

    rx, ry, rc = ns_steady_residual(wrong, x, y, 1.0 / re)
    assert rx.abs().max().item() > 0.1
    assert rc.abs().max().item() < 1e-10  # continuity does not involve p


def test_ns_residual_blind_to_constant_pressure_shift():
    # the reason pressure is only recoverable up to a constant
    re = 40.0
    x, y = _pts(1000, [-0.5, -0.5], [1.0, 1.5])

    def shifted(x, y):
        u, v, p = kovasznay(x, y, re)
        return u, v, p + 3.7

    rx, ry, _ = ns_steady_residual(shifted, x, y, 1.0 / re)
    assert max(rx.abs().max().item(), ry.abs().max().item()) < 1e-10


def test_gauge_invariant_error():
    rng = np.random.default_rng(0)
    p = rng.standard_normal(500)
    assert rel_l2_gauge(p + 12.3, p) < 1e-12
    assert abs(rel_l2(2 * p, p) - 1.0) < 1e-12
