"""Single source of truth for parameters shared across the mesh builder,
case templates, and the main.py pipeline. Centralizing these avoids the
kind of parameter-mismatch bugs (e.g. `dz` needing to agree between the mesh
extrusion and the force-coefficient `Aref` calculation) that come from
hand-copying defaults between files.
"""

D = 1.0
U_INF = 1.0
DZ = 0.1  # pseudo-2D extrusion thickness

DOMAIN = dict(xUp=8.0, xDown=25.0, yHalf=10.0)  # multiples of D

RE_LIST = [10, 40, 100, 200, 1000]

MESH_DIR = "01_cfd_fundamentals/04_domain_and_mesh"
CASES_DIR = "03_openfoam_study/cases"
MESH_SHARED_DIR = "03_openfoam_study/mesh_shared"
