#!/usr/bin/env python3
"""St and C_D of the laminar Re = 100 and 200 runs from the earlier 2D study
(github.com/Sanjanakamboj/CFD, folder 'Flow past cylinder/03_openfoam_study/cases').

These are 2D laminar (icoFoam) runs, used here only as resolved laminar
context; they are NOT simulations of turbulence.

Usage: python3 scripts/laminar_context.py "<path to CFD repo>/Flow past cylinder"
"""
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# averaging windows chosen after the lift amplitude has saturated
CASES = {"Re100_icoFoam": 60.0, "Re200_icoFoam": 40.0}


def main(repo):
    out = {}
    for case, t0 in CASES.items():
        path = os.path.join(repo, "03_openfoam_study/cases", case)
        name = f"laminar_{case}"
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts/analyse_forces.py"), path,
                        "--t0", str(t0), "--name", name], check=True, capture_output=True)
        with open(os.path.join(ROOT, "results", f"{name}_forces.json")) as fh:
            r = json.load(fh)
        out[case] = {k: r[k] for k in ("t_start", "t_end", "n_shedding_periods", "St_upcrossing",
                                       "St_spectral", "Cd_mean", "Cl_rms")}
        os.remove(os.path.join(ROOT, "results", f"{name}_forces.npz"))
        os.remove(os.path.join(ROOT, "results", f"{name}_forces.json"))
    with open(os.path.join(ROOT, "results", "laminar_context.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
