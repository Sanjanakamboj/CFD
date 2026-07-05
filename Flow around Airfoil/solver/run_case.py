"""Orchestrate: gmshToFoam -> topoSet -> createPatch -> checkMesh -> simpleFoam.

Uses the shared cfd_common library (docker_runner, patch_splitter) -- see
cfd_common/patch_splitter.py for why the merged-`allBoundary`-then-split
approach is needed (gmshToFoam crashes on >1 named physical surface group)
and why wall-type patch selectors must exclude z-normal faces.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cfd_common"))
from docker_runner import run_in_container, print_result
from patch_splitter import box_patch, normal_patch, build_toposet_dict, build_create_patch_dict

PLACEHOLDER_CONTROL = """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1;
writeControl timeStep; writeInterval 1; purgeWrite 0; writeFormat ascii; writePrecision 6;
writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
"""
PLACEHOLDER_SCHEMES = """FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss upwind; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
"""
PLACEHOLDER_SOLUTION = """FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers { p { solver GAMG; tolerance 1e-6; relTol 0.1; } U { solver smoothSolver; tolerance 1e-6; relTol 0.1; } }
SIMPLE { residualControl { p 1e-3; U 1e-3; } }
"""


def airfoil_patches(domain, chord=1.0, dz=0.1, airfoil_margin=0.3):
    xmin, xmax = domain["xmin"], domain["xmax"]
    ymin, ymax = domain["ymin"], domain["ymax"]
    eps = 0.01 * chord
    return [
        dict(**box_patch("inlet", xmin - eps, ymin - 1, -1, xmin + eps, ymax + 1, dz + 1), patch_type="patch"),
        dict(**box_patch("outlet", xmax - eps, ymin - 1, -1, xmax + eps, ymax + 1, dz + 1), patch_type="patch"),
        dict(**box_patch("bottom", xmin - 1, ymin - eps, -1, xmax + 1, ymin + eps, dz + 1), patch_type="patch"),
        dict(**box_patch("top", xmin - 1, ymax - eps, -1, xmax + 1, ymax + eps, dz + 1), patch_type="patch"),
        dict(**box_patch("airfoil", -airfoil_margin * chord, -airfoil_margin * chord, -1,
                          (1 + airfoil_margin) * chord, airfoil_margin * chord, dz + 1,
                          exclude_normal=True), patch_type="wall"),
        dict(**normal_patch("frontAndBack"), patch_type="empty"),
    ]


def convert_mesh(mesh_dir, msh_filename, domain, chord=1.0, dz=0.1):
    """One-time step: gmshToFoam -> topoSet -> createPatch -> checkMesh.
    `mesh_dir` must already contain the .msh file."""
    patches = airfoil_patches(domain, chord, dz)

    os.makedirs(f"{mesh_dir}/system", exist_ok=True)
    os.makedirs(f"{mesh_dir}/constant", exist_ok=True)
    with open(f"{mesh_dir}/system/topoSetDict", "w") as f:
        f.write(build_toposet_dict(patches))
    with open(f"{mesh_dir}/system/createPatchDict", "w") as f:
        f.write(build_create_patch_dict(patches))
    with open(f"{mesh_dir}/system/controlDict", "w") as f:
        f.write(PLACEHOLDER_CONTROL)
    with open(f"{mesh_dir}/system/fvSchemes", "w") as f:
        f.write(PLACEHOLDER_SCHEMES)
    with open(f"{mesh_dir}/system/fvSolution", "w") as f:
        f.write(PLACEHOLDER_SOLUTION)

    script = f"""
gmshToFoam -case /work {msh_filename}
topoSet -dict system/topoSetDict
createPatch -overwrite
checkMesh
"""
    result = run_in_container(os.path.abspath(mesh_dir), script, timeout=600)
    return result


def run_case(case_dir, solver="simpleFoam", timeout=3600):
    script = f"""
checkMesh > log.checkMesh 2>&1
tail -30 log.checkMesh
{solver} > log.{solver} 2>&1
tail -60 log.{solver}
"""
    result = run_in_container(os.path.abspath(case_dir), script, timeout=timeout)
    return result
