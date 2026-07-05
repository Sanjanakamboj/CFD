"""Load airfoil geometry as (x, y) coordinates, normalized to chord = 1.

Primary path: read a Selig-format .dat file (header line + x,y pairs running
from the trailing edge over the upper surface, through the leading edge, and
back along the lower surface to the trailing edge). Falls back to generating
a NACA 4-digit airfoil analytically if no .dat file is given for that code.
"""
import numpy as np


def load_selig_dat(path):
    """Read a Selig-format airfoil .dat file.

    Returns an (N, 2) array of (x, y) coordinates, chord-normalized, ordered
    trailing edge -> upper surface -> leading edge -> lower surface ->
    trailing edge. NACA 4-digit airfoils have a small finite trailing-edge
    thickness (the first and last points do not coincide) -- the mesh
    builder closes this gap with a short trailing-edge segment.
    """
    pts = np.loadtxt(path, skiprows=1)
    return pts


def naca4_coordinates(code, n_points=200):
    """Generate NACA 4-digit airfoil coordinates analytically (fallback for
    codes without a database .dat file). `code` e.g. '0012', '2412'.

    Returns coordinates in the same trailing-edge -> upper -> LE -> lower ->
    trailing-edge order as load_selig_dat, chord-normalized.
    """
    code = code.strip()
    m = int(code[0]) / 100.0        # max camber
    p = int(code[1]) / 10.0         # location of max camber
    t = int(code[2:4]) / 100.0      # max thickness

    beta = np.linspace(0, np.pi, n_points)
    x = (1 - np.cos(beta)) / 2  # cosine spacing, clusters points near LE/TE

    yt = 5 * t * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
        + 0.2843 * x**3 - 0.1015 * x**4
    )

    if m == 0 and p == 0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        yc = np.where(
            x < p,
            m / p**2 * (2 * p * x - x**2),
            m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2),
        )
        dyc_dx = np.where(
            x < p,
            2 * m / p**2 * (p - x),
            2 * m / (1 - p) ** 2 * (p - x),
        )

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Trailing edge -> upper surface (LE-to-TE order reversed) -> LE ->
    # lower surface (LE-to-TE) -> trailing edge, matching Selig convention.
    upper = np.column_stack([xu, yu])[::-1]
    lower = np.column_stack([xl, yl])[1:]
    return np.vstack([upper, lower])


def get_airfoil_coordinates(code_or_path):
    """Load coordinates either from a .dat file path or a NACA 4-digit code."""
    if str(code_or_path).lower().endswith(".dat"):
        return load_selig_dat(code_or_path)
    return naca4_coordinates(code_or_path)
