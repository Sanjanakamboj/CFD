#!/usr/bin/env python3
"""Flow Past a Cylinder -- pipeline driver.

    python3 main.py

Runs the full pipeline, unconditionally, top to bottom: build mesh -> convert
to OpenFOAM (merged-boundary workaround + topoSet/createPatch patch split) ->
write case files -> run each Reynolds-number case -> summarize convergence.

Reynolds cases run sequentially, not in parallel -- concurrent Docker runs
caused real CPU contention and multiplied wall-clock time earlier in this
project, so simplicity/reliability wins over throughput here.

Theory material (01_cfd_fundamentals/*.py physics & equations,
02_numerical_methods/01_fvm_theory.py) is reference material, not part of
this pipeline -- run those standalone if you want to regenerate their plots.
"""
import os
import sys
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cfd_common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "01_cfd_fundamentals", "04_domain_and_mesh"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "03_openfoam_study"))

import gmsh
from mesh_builder import build_mesh
import case_templates
from docker_runner import run_in_container, print_result
from patch_splitter import box_patch, normal_patch, build_toposet_dict, build_create_patch_dict
from foam_postprocess import summarize

import config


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


def build_and_convert_mesh():
    print("=== 1. Building mesh ===")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    info = build_mesh(D=config.D, dz=config.DZ, merge_boundary=True,
                       model_name="cylinder_main", **config.DOMAIN)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    os.makedirs(config.MESH_SHARED_DIR, exist_ok=True)
    msh_path = f"{config.MESH_SHARED_DIR}/cylinder.msh"
    gmsh.write(msh_path)
    domain = info["params"]
    gmsh.finalize()
    print(f"wrote {msh_path}, domain={domain}")

    print("=== 2. Converting mesh (gmshToFoam -> topoSet -> createPatch) ===")
    D, dz = config.D, config.DZ
    xmin, xmax = domain["xmin"], domain["xmax"]
    ymin, ymax = domain["ymin"], domain["ymax"]
    eps = 0.01 * D
    patches = [
        dict(**box_patch("inlet", xmin - eps, ymin - 1, -1, xmin + eps, ymax + 1, dz + 1), patch_type="patch"),
        dict(**box_patch("outlet", xmax - eps, ymin - 1, -1, xmax + eps, ymax + 1, dz + 1), patch_type="patch"),
        dict(**box_patch("bottom", xmin - 1, ymin - eps, -1, xmax + 1, ymin + eps, dz + 1), patch_type="patch"),
        dict(**box_patch("top", xmin - 1, ymax - eps, -1, xmax + 1, ymax + eps, dz + 1), patch_type="patch"),
        dict(**box_patch("cylinder", -0.6 * D, -0.6 * D, -1, 0.6 * D, 0.6 * D, dz + 1, exclude_normal=True), patch_type="wall"),
        dict(**normal_patch("frontAndBack"), patch_type="empty"),
    ]

    os.makedirs(f"{config.MESH_SHARED_DIR}/system", exist_ok=True)
    os.makedirs(f"{config.MESH_SHARED_DIR}/constant", exist_ok=True)
    with open(f"{config.MESH_SHARED_DIR}/system/topoSetDict", "w") as f:
        f.write(build_toposet_dict(patches))
    with open(f"{config.MESH_SHARED_DIR}/system/createPatchDict", "w") as f:
        f.write(build_create_patch_dict(patches))
    with open(f"{config.MESH_SHARED_DIR}/system/controlDict", "w") as f:
        f.write(PLACEHOLDER_CONTROL)
    with open(f"{config.MESH_SHARED_DIR}/system/fvSchemes", "w") as f:
        f.write(PLACEHOLDER_SCHEMES)
    with open(f"{config.MESH_SHARED_DIR}/system/fvSolution", "w") as f:
        f.write(PLACEHOLDER_SOLUTION)

    script = f"""
gmshToFoam -case /work cylinder.msh
topoSet -dict system/topoSetDict
createPatch -overwrite
checkMesh
"""
    result = run_in_container(os.path.abspath(config.MESH_SHARED_DIR), script, timeout=600)
    print_result(result, tail=40)
    assert result.returncode == 0, "mesh conversion failed"
    assert os.path.isdir(f"{config.MESH_SHARED_DIR}/constant/polyMesh"), "polyMesh missing after conversion"


def write_and_run_case(name, params):
    case_dir = f"{config.CASES_DIR}/{name}"
    print(f"=== 3. Writing case {name} ===")
    case_templates.write_case(case_dir, **params)

    polymesh_dst = f"{case_dir}/constant/polyMesh"
    if os.path.exists(polymesh_dst):
        shutil.rmtree(polymesh_dst)
    shutil.copytree(f"{config.MESH_SHARED_DIR}/constant/polyMesh", polymesh_dst)

    print(f"=== 4. Running case {name} ===")
    solver = params["solver"]
    script = f"""
checkMesh > log.checkMesh 2>&1
tail -20 log.checkMesh
{solver} > log.{solver} 2>&1
tail -40 log.{solver}
"""
    result = run_in_container(os.path.abspath(case_dir), script, timeout=3600)
    print_result(result, tail=60)

    print(f"=== 5. Convergence summary for {name} ===")
    log_path = f"{case_dir}/log.{solver}"
    coeff_path = f"{case_dir}/postProcessing/forceCoeffs1/0/coefficient.dat"
    if os.path.exists(log_path):
        summarize(log_path, coeff_path if os.path.exists(coeff_path) else None)


def main():
    build_and_convert_mesh()
    for name, params in case_templates.CASES.items():
        write_and_run_case(name, params)
    print("=== Done. See 04_research_toolkit/validation.py to compare against literature. ===")


if __name__ == "__main__":
    main()
