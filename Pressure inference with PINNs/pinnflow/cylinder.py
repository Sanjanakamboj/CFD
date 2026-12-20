"""Data handling for the cylinder hidden-pressure problem (sampling, collocation, metrics)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

R = 0.5
WINDOW = (-1.5, 5.0, -2.0, 2.0)  # x0, x1, y0, y1 (in diameters)


@dataclass
class Reference:
    x: np.ndarray
    y: np.ndarray
    area: np.ndarray
    u: np.ndarray
    v: np.ndarray
    p: np.ndarray
    wall_x: np.ndarray
    wall_y: np.ndarray
    wall_p: np.ndarray
    p_ref: float
    nu: float


def load_reference(path, window=WINDOW) -> Reference:
    """Load data/<case>.npz and keep only the cells whose centres lie inside the window."""
    z = np.load(Path(path))
    x0, x1, y0, y1 = window
    m = (z["x"] > x0) & (z["x"] < x1) & (z["y"] > y0) & (z["y"] < y1)
    return Reference(
        x=z["x"][m], y=z["y"][m], area=z["area"][m], u=z["u"][m], v=z["v"][m], p=z["p"][m],
        wall_x=z["wall_x"], wall_y=z["wall_y"], wall_p=z["wall_p"],
        p_ref=float(z["p_ref"]), nu=float(z["nu"]),
    )


def sample_velocity(ref: Reference, n, noise, rng):
    """n velocity 'sensors' at cell centres drawn with probability proportional to cell area
    (i.e. uniformly in space), without replacement. Gaussian noise with standard deviation
    noise * U_inf (U_inf = 1) is added independently to u and v.
    Returns (xy, uv_noisy, uv_clean, idx)."""
    prob = ref.area / ref.area.sum()
    idx = rng.choice(ref.x.size, size=n, replace=False, p=prob)
    xy = np.column_stack([ref.x[idx], ref.y[idx]])
    clean = np.column_stack([ref.u[idx], ref.v[idx]])
    noisy = clean + noise * rng.standard_normal(clean.shape)
    return xy, noisy, clean, idx


def collocation(n_domain, n_annulus, n_wall, rng, window=WINDOW, r_annulus=1.0):
    """Residual points: uniform in the window outside the cylinder, extra points in the
    annulus R < r < r_annulus (boundary layer), and points on the wall for no-slip."""
    x0, x1, y0, y1 = window
    pts = np.empty((0, 2))
    while len(pts) < n_domain:
        c = rng.uniform([x0, y0], [x1, y1], size=(2 * n_domain, 2))
        c = c[np.hypot(c[:, 0], c[:, 1]) > R]
        pts = np.concatenate([pts, c])[:n_domain]
    # uniform in area inside the annulus
    rr = np.sqrt(rng.uniform(R**2, r_annulus**2, n_annulus))
    th = rng.uniform(-np.pi, np.pi, n_annulus)
    ann = np.column_stack([rr * np.cos(th), rr * np.sin(th)])
    thw = np.linspace(-np.pi, np.pi, n_wall, endpoint=False)
    wall = np.column_stack([R * np.cos(thw), R * np.sin(thw)])
    return np.concatenate([pts, ann]), wall


def wall_angle_deg(x, y):
    """Angle measured from the front stagnation point (0 deg) through the upper side to the rear (180 deg)."""
    return np.degrees(np.pi - np.abs(np.arctan2(y, x)))


def pressure_drag(x, y, p):
    """Pressure-drag coefficient Cd_p = -(1/(0.5 U^2 D)) * closed integral of p n_x ds (rho = U = D = 1),
    from samples around the cylinder (trapezoidal rule in angle). Independent of the pressure gauge."""
    th = np.arctan2(y, x)
    o = np.argsort(th)
    th, p = th[o], p[o]
    th_c = np.concatenate([th, th[:1] + 2 * np.pi])
    f = np.concatenate([p * np.cos(th), (p * np.cos(th))[:1]])
    integral = np.trapezoid(f, th_c) * R
    return float(-integral / 0.5)
