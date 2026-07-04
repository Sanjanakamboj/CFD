"""Mesh independence study: Re=100 vortex-shedding case at three mesh
resolutions (coarse/medium/fine), comparing Cd and cell count.

'medium' reuses the already-run 03_openfoam_study/cases/Re100_icoFoam case
directly (that's the resolution every other Reynolds case in this project
uses) rather than re-running it -- only coarse and fine are built fresh here.
"""
import os
import sys
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "01_cfd_fundamentals", "04_domain_and_mesh"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "cfd_common"))

import gmsh
from mesh_builder import build_mesh
import case_templates
from docker_runner import run_in_container, print_result
from patch_splitter import box_patch, normal_patch, build_toposet_dict, build_create_patch_dict

D = 1.0
DZ = 0.1
DOMAIN = dict(xUp=8.0, xDown=25.0, yHalf=10.0)

# Resolution levels: sizeWall/sizeWake/sizeFar in multiples of D.
# "medium" (D/40, D/12, 1.0*D) matches the existing Re100_icoFoam case.
LEVELS = {
    "coarse": dict(sizeWall=D / 20, sizeWake=D / 6, sizeFar=1.5 * D),
    "fine": dict(sizeWall=D / 80, sizeWake=D / 24, sizeFar=0.75 * D),
}

HERE = os.path.dirname(__file__)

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


def build_and_convert(level_name, params):
    level_dir = os.path.join(HERE, level_name)
    mesh_dir = os.path.join(level_dir, "mesh_shared")
    case_dir = os.path.join(level_dir, "Re100_icoFoam")

    print(f"=== [{level_name}] building mesh (sizeWall={params['sizeWall']:.4f}) ===")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    info = build_mesh(D=D, dz=DZ, merge_boundary=True, model_name=f"cylinder_{level_name}",
                       **DOMAIN, **params)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    os.makedirs(mesh_dir, exist_ok=True)
    gmsh.write(f"{mesh_dir}/cylinder.msh")
    domain = info["params"]
    gmsh.finalize()

    print(f"=== [{level_name}] converting mesh ===")
    xmin, xmax, ymin, ymax = domain["xmin"], domain["xmax"], domain["ymin"], domain["ymax"]
    eps = 0.01 * D
    patches = [
        dict(**box_patch("inlet", xmin - eps, ymin - 1, -1, xmin + eps, ymax + 1, DZ + 1), patch_type="patch"),
        dict(**box_patch("outlet", xmax - eps, ymin - 1, -1, xmax + eps, ymax + 1, DZ + 1), patch_type="patch"),
        dict(**box_patch("bottom", xmin - 1, ymin - eps, -1, xmax + 1, ymin + eps, DZ + 1), patch_type="patch"),
        dict(**box_patch("top", xmin - 1, ymax - eps, -1, xmax + 1, ymax + eps, DZ + 1), patch_type="patch"),
        dict(**box_patch("cylinder", -0.6 * D, -0.6 * D, -1, 0.6 * D, 0.6 * D, DZ + 1, exclude_normal=True), patch_type="wall"),
        dict(**normal_patch("frontAndBack"), patch_type="empty"),
    ]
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

    script = "gmshToFoam -case /work cylinder.msh\ntopoSet -dict system/topoSetDict\ncreatePatch -overwrite\ncheckMesh\n"
    result = run_in_container(os.path.abspath(mesh_dir), script, timeout=600)
    print_result(result, tail=25)
    assert result.returncode == 0, f"[{level_name}] mesh conversion failed"

    print(f"=== [{level_name}] writing + running Re=100 icoFoam case ===")
    case_templates.write_case(case_dir, Re=100, solver="icoFoam", steady=False,
                               turbulence="laminar", dt=0.005, endTime=80)
    polymesh_dst = f"{case_dir}/constant/polyMesh"
    if os.path.exists(polymesh_dst):
        shutil.rmtree(polymesh_dst)
    shutil.copytree(f"{mesh_dir}/constant/polyMesh", polymesh_dst)

    run_script = "checkMesh > log.checkMesh 2>&1\ntail -20 log.checkMesh\nicoFoam > log.icoFoam 2>&1\ntail -40 log.icoFoam\n"
    result = run_in_container(os.path.abspath(case_dir), run_script, timeout=3600)
    print_result(result, tail=60)
    return case_dir


if __name__ == "__main__":
    for level_name, params in LEVELS.items():
        build_and_convert(level_name, params)
    print("=== Done. Run compare_results.py to see the Cd convergence table. ===")
