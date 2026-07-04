"""Reusable Cd/Cl/Strouhal-number extraction from an OpenFOAM cylinder case's
forceCoeffs postProcessing output. Used by validation.py and any future
Reynolds-sweep automation.
"""
import numpy as np


def load_case_coefficients(case_path, steady, transient_skip_frac=0.3):
    """`case_path`: path to a case directory (containing postProcessing/).
    `steady`: True for steady-state cases (simpleFoam) -- returns the final
    converged Cd, no Strouhal number. False for unsteady vortex-shedding
    cases (icoFoam/pimpleFoam) -- returns tail-averaged Cd, Cl amplitude, and
    the dominant shedding frequency (Strouhal number, since D=1, U=1 here).
    """
    path = f"{case_path}/postProcessing/forceCoeffs1/0/coefficient.dat"
    data = np.loadtxt(path, comments="#")
    t, Cd, Cl = data[:, 0], data[:, 1], data[:, 4]

    if steady:
        return dict(Cd_mean=Cd[-1], Cl_amplitude=0.0, St=None)

    mask = t > transient_skip_frac * t.max()
    t_s, Cd_s, Cl_s = t[mask], Cd[mask], Cl[mask]
    dt = t_s[1] - t_s[0]
    Cl_detrend = Cl_s - Cl_s.mean()
    fft = np.fft.rfft(Cl_detrend)
    freqs = np.fft.rfftfreq(len(Cl_detrend), d=dt)
    f_shed = freqs[np.argmax(np.abs(fft[1:])) + 1]

    return dict(
        Cd_mean=Cd_s.mean(),
        Cl_amplitude=(Cl_s.max() - Cl_s.min()) / 2,
        St=f_shed,  # D=1, U=1 -> St = f*D/U = f
    )
