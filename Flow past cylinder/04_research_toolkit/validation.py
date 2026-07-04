import sys
import numpy as np
import matplotlib.pyplot as plt
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "automation"))
from postprocess import load_case_coefficients

literature = {
    10:   dict(Cd=(2.5, 3.0),   St=None),
    40:   dict(Cd=(1.5, 1.7),   St=None),
    100:  dict(Cd=(1.3, 1.4),   St=(0.164, 0.167)),
    200:  dict(Cd=(1.2, 1.4),   St=(0.19, 0.20)),
    1000: dict(Cd=(1.0, 1.2),   St=(0.21, 0.24)),
}

OPENFOAM_DIR = "../03_openfoam_study/cases"

def load_openfoam_case(name, steady, transient_skip_frac=0.3):
    return load_case_coefficients(f"{OPENFOAM_DIR}/{name}", steady, transient_skip_frac)

OPENFOAM_CASES = {
    10:   ("Re10_simpleFoam", True),
    40:   ("Re40_simpleFoam", True),
    100:  ("Re100_icoFoam", False),
    200:  ("Re200_icoFoam", False),
    1000: ("Re1000_pimpleFoam_kOmegaSST", False),
}

openfoam_results = {}
for re, (name, steady) in OPENFOAM_CASES.items():
    try:
        openfoam_results[re] = load_openfoam_case(name, steady)
    except (FileNotFoundError, OSError) as e:
        print(f"Re={re} ({name}): not available yet -- {e}")

for re, r in openfoam_results.items():
    st_str = f"{r['St']:.4f}" if r["St"] is not None else "n/a (steady)"
    print(f"Re={re:<5} Cd_mean={r['Cd_mean']:.4f}  Cl_amplitude={r['Cl_amplitude']:.4f}  St={st_str}")

rows = []
for re in [10, 40, 100, 200, 1000]:
    lit = literature[re]
    of = openfoam_results.get(re)
    row = {"Re": re, "lit_Cd": lit["Cd"], "lit_St": lit["St"]}
    if of is not None:
        row["OpenFOAM_Cd"] = round(of["Cd_mean"], 3)
        row["OpenFOAM_St"] = round(of["St"], 4) if of["St"] is not None else None
    rows.append(row)

import pprint
pprint.pprint(rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

re_vals = [10, 40, 100, 200, 1000]

ax = axes[0]
lit_lo = [literature[r]["Cd"][0] for r in re_vals]
lit_hi = [literature[r]["Cd"][1] for r in re_vals]
lit_mid = [(a + b) / 2 for a, b in zip(lit_lo, lit_hi)]
lit_err = [(b - a) / 2 for a, b in zip(lit_lo, lit_hi)]
ax.errorbar(re_vals, lit_mid, yerr=lit_err, fmt="s", capsize=4, label="Literature range", color="gray", alpha=0.7)

of_re = [r for r in re_vals if r in openfoam_results]
of_cd = [openfoam_results[r]["Cd_mean"] for r in of_re]
ax.plot(of_re, of_cd, "o-", label="OpenFOAM", color="#3182bd")

ax.set_xscale("log")
ax.set_xlabel("Re")
ax.set_ylabel("$C_D$")
ax.set_title("Drag coefficient: OpenFOAM vs literature")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
st_re = [r for r in re_vals if literature[r]["St"] is not None]
st_lo = [literature[r]["St"][0] for r in st_re]
st_hi = [literature[r]["St"][1] for r in st_re]
st_mid = [(a + b) / 2 for a, b in zip(st_lo, st_hi)]
st_err = [(b - a) / 2 for a, b in zip(st_lo, st_hi)]
ax.errorbar(st_re, st_mid, yerr=st_err, fmt="s", capsize=4, label="Literature range", color="gray", alpha=0.7)

of_st_re = [r for r in st_re if r in openfoam_results and openfoam_results[r]["St"] is not None]
of_st = [openfoam_results[r]["St"] for r in of_st_re]
ax.plot(of_st_re, of_st, "o-", label="OpenFOAM", color="#3182bd")

ax.set_xscale("log")
ax.set_xlabel("Re")
ax.set_ylabel("$St$")
ax.set_title("Strouhal number: OpenFOAM vs literature")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("validation_comparison.png", dpi=140)
plt.show()
