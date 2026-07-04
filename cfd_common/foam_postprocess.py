"""Generic OpenFOAM log/postProcessing parsing -- convergence residuals and
forceCoeffs history. Not case-specific; used by both the cylinder and
airfoil projects' postprocessing steps.
"""
import re
import numpy as np

RESIDUAL_RE = re.compile(
    r"Solving for (\w+), Initial residual = ([\d.eE+-]+), Final residual = ([\d.eE+-]+)"
)

FORCE_COEFF_COLUMNS = ["time", "Cd", "Cd_f", "Cd_r", "Cl", "Cl_f", "Cl_r",
                       "CmPitch", "CmRoll", "CmYaw", "Cs", "Cs_f", "Cs_r"]


def parse_residuals(log_path):
    """Returns dict field -> list of initial residuals, one per solver iteration."""
    residuals = {}
    with open(log_path) as f:
        for line in f:
            m = RESIDUAL_RE.search(line)
            if m:
                field, init_res, _ = m.groups()
                residuals.setdefault(field, []).append(float(init_res))
    return residuals


def load_force_coeffs(coeff_dat_path):
    """Loads an OpenFOAM forceCoeffs postProcessing coefficient.dat file.
    Returns dict of column name -> array. Column meaning: Cd/Cl total, then
    (f)/(r) = front-half/rear-half split (see the file's own header comment
    for the exact geometric split), not a pressure/viscous breakdown -- that
    breakdown is only printed to the solver's own console log, not this file.
    """
    data = np.loadtxt(coeff_dat_path, comments="#")
    n = min(len(FORCE_COEFF_COLUMNS), data.shape[1])
    return {FORCE_COEFF_COLUMNS[i]: data[:, i] for i in range(n)}


def is_converged(residuals, tol=1e-5, fields=("p", "Ux", "Uy")):
    """True if the most recent residual for every requested field is below tol."""
    for field in fields:
        vals = residuals.get(field)
        if not vals or vals[-1] > tol:
            return False
    return True


def force_coeff_tail_stats(coeff_dat_path, tail_fraction=0.1):
    """Mean/std of Cd and Cl over the last `tail_fraction` of the run --
    the steady-state (or statistically-steady, for unsteady cases) result."""
    fc = load_force_coeffs(coeff_dat_path)
    n = len(fc["time"])
    k = max(1, int(n * tail_fraction))
    return dict(
        Cd_mean=fc["Cd"][-k:].mean(), Cd_std=fc["Cd"][-k:].std(),
        Cl_mean=fc["Cl"][-k:].mean(), Cl_std=fc["Cl"][-k:].std(),
    )


def summarize(log_path, coeff_dat_path=None, tail_fraction=0.1,
              converged_fields=("p", "Ux", "Uy"), converged_tol=1e-5):
    residuals = parse_residuals(log_path)
    print(f"Iterations logged: {len(next(iter(residuals.values()), []))}")
    for field, vals in residuals.items():
        print(f"  {field:8s} last residual: {vals[-1]:.3e}")
    converged = is_converged(residuals, tol=converged_tol, fields=converged_fields)
    print(f"Converged ({','.join(converged_fields)} < {converged_tol:g}): {converged}")

    if coeff_dat_path:
        stats = force_coeff_tail_stats(coeff_dat_path, tail_fraction)
        print(f"  Cd (last {tail_fraction:.0%}): mean={stats['Cd_mean']:.5f} std={stats['Cd_std']:.2e}")
        print(f"  Cl (last {tail_fraction:.0%}): mean={stats['Cl_mean']:.5f} std={stats['Cl_std']:.2e}")
