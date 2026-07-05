#!/usr/bin/env python3
"""Flow Around an Airfoil -- pipeline driver.

    python3 main.py

Runs the full pipeline, unconditionally, top to bottom: build mesh (airfoil
spline + y+-targeted boundary layer + wake refinement) -> convert to
OpenFOAM (merged-boundary workaround + topoSet/createPatch patch split) ->
write case files -> run each case -> summarize convergence.
"""
import os
import sys
import shutil

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "mesh"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "geometry"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "cases"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "solver"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cfd_common"))

import gmsh
from mesh_generator import build_mesh
import case_templates
from run_case import convert_mesh, run_case
from docker_runner import print_result
from foam_postprocess import summarize

import config


def build_and_convert_mesh():
    print("=== 1. Building mesh ===")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    info = build_mesh(
        config.AIRFOIL_DAT, Re=config.CASES[next(iter(config.CASES))]["Re"],
        chord=config.CHORD, U_inf=config.U_INF, y_plus=config.Y_PLUS_TARGET,
        dz=config.DZ, merge_boundary=True, model_name="airfoil_main",
        **config.DOMAIN_MARGINS,
    )
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    os.makedirs(config.MESH_SHARED_DIR, exist_ok=True)
    msh_path = f"{config.MESH_SHARED_DIR}/airfoil.msh"
    gmsh.write(msh_path)
    domain = info["domain"]
    gmsh.finalize()
    print(f"wrote {msh_path}, domain={domain}")

    print("=== 2. Converting mesh (gmshToFoam -> topoSet -> createPatch) ===")
    result = convert_mesh(config.MESH_SHARED_DIR, "airfoil.msh", domain,
                          chord=config.CHORD, dz=config.DZ)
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
    result = run_case(case_dir, solver="simpleFoam", timeout=3600)
    print_result(result, tail=60)

    print(f"=== 5. Convergence summary for {name} ===")
    log_path = f"{case_dir}/log.simpleFoam"
    coeff_path = f"{case_dir}/postProcessing/forceCoeffs1/0/coefficient.dat"
    if os.path.exists(log_path):
        summarize(log_path, coeff_path if os.path.exists(coeff_path) else None)


def main():
    build_and_convert_mesh()
    for name, params in config.CASES.items():
        write_and_run_case(name, params)
    print("=== Done. See validation/validate_naca0012.py to compare against XFOIL. ===")


if __name__ == "__main__":
    main()
