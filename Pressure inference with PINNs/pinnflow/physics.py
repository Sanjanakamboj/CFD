"""PDE residuals computed with automatic differentiation.

Each residual takes a callable that maps coordinate tensors to the solution, so the
same code is applied to a neural network and to analytical fields in the tests.
"""
import torch


def d(y, x):
    """dy/dx for a batch of pointwise outputs y(x) (keeps the graph for higher derivatives).

    Returns zeros when y does not depend on x (possible for analytical test fields,
    never for a network, whose outputs depend on every input)."""
    if not y.requires_grad:
        return torch.zeros_like(x)
    g = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if g is None else g


def burgers_residual(u_fn, x, t, nu):
    """r = u_t + u u_x - nu u_xx for the 1D viscous Burgers equation.

    u_fn(x, t) -> u, with x and t column tensors that require grad.
    """
    u = u_fn(x, t)
    u_t = d(u, t)
    u_x = d(u, x)
    u_xx = d(u_x, x)
    return u_t + u * u_x - nu * u_xx


def ns_steady_residual(uvp_fn, x, y, nu):
    """Residuals of the steady, incompressible 2D Navier-Stokes equations (rho = 1):

        r_x = u u_x + v u_y + p_x - nu (u_xx + u_yy)
        r_y = u v_x + v v_y + p_y - nu (v_xx + v_yy)
        r_c = u_x + v_y

    uvp_fn(x, y) -> (u, v, p), with x and y column tensors that require grad.
    nu may be a float or a (trainable) tensor.
    """
    u, v, p = uvp_fn(x, y)
    u_x, u_y = d(u, x), d(u, y)
    v_x, v_y = d(v, x), d(v, y)
    p_x, p_y = d(p, x), d(p, y)
    u_xx, u_yy = d(u_x, x), d(u_y, y)
    v_xx, v_yy = d(v_x, x), d(v_y, y)
    r_x = u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    r_y = u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)
    r_c = u_x + v_y
    return r_x, r_y, r_c


def kovasznay(x, y, re):
    """Kovasznay (1948) exact steady Navier-Stokes solution (works on tensors or arrays)."""
    import math

    lam = re / 2.0 - math.sqrt(re**2 / 4.0 + 4.0 * math.pi**2)
    lib = torch if isinstance(x, torch.Tensor) else __import__("numpy")
    e = lib.exp(lam * x)
    u = 1.0 - e * lib.cos(2.0 * math.pi * y)
    v = lam / (2.0 * math.pi) * e * lib.sin(2.0 * math.pi * y)
    p = 0.5 * (1.0 - lib.exp(2.0 * lam * x))
    return u, v, p


def rel_l2(pred, ref):
    """Relative L2 error ||pred - ref|| / ||ref|| (NumPy arrays)."""
    import numpy as np

    pred, ref = np.asarray(pred, float).ravel(), np.asarray(ref, float).ravel()
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def rel_l2_gauge(pred, ref):
    """Relative L2 error of a field defined only up to an additive constant (pressure).

    Both fields have their mean removed first: ||(pred - mean) - (ref - mean)|| / ||ref - mean||.
    This equals the error after shifting pred by the least-squares optimal constant.
    """
    import numpy as np

    pred, ref = np.asarray(pred, float).ravel(), np.asarray(ref, float).ravel()
    return rel_l2(pred - pred.mean(), ref - ref.mean())
