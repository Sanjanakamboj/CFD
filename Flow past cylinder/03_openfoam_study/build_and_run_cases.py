#!/usr/bin/env python
# coding: utf-8

# # Build and Run the OpenFOAM Case Matrix
# 
# Converts the Module 1 gmsh mesh into an OpenFOAM `polyMesh`, generates the 5
# Reynolds-number cases, and runs them via Docker
# (`opencfd/openfoam-default:latest`, OpenFOAM v2512).
# 
# **Known issue and workaround** (see `docker_runner.py`): `gmshToFoam` crashes
# with a nullptr dereference when run directly against a macOS Docker Desktop
# bind-mounted volume -- confirmed reproducible even on a trivial test cube,
# and confirmed fixed by running inside the container's own filesystem and
# copying results back out. All Docker calls in this script go through
# `docker_runner.run_in_container`, which implements that workaround
# automatically.
# 
# **Second issue and workaround**: this OpenFOAM build's `gmshToFoam` also
# crashes whenever the mesh has more than one named physical surface group
# (confirmed with 1 group -> works, 2 groups -> crashes, independent of the
# bind-mount issue above). So the mesh is exported with every boundary face in
# a single merged `allBoundary` group, converted, and then split into the 6
# named patches (`inlet/outlet/top/bottom/cylinder/frontAndBack`) using
# `topoSet` (geometric face selectors) + `createPatch` -- both confirmed
# working correctly on a test mesh before being applied here.
import os
import sys
import shutil

sys.path.insert(0, os.path.abspath("../01_cfd_fundamentals/04_domain_and_mesh"))
sys.path.insert(0, os.path.abspath("."))

import gmsh
from mesh_builder import build_mesh
import case_templates
from docker_runner import run_in_container, print_result

MESH_SHARED = "mesh_shared"
os.makedirs(MESH_SHARED, exist_ok=True)


# ## 1. Build the merged-boundary mesh for OpenFOAM
# 
# Same geometry/resolution as `../01_cfd_fundamentals/04_domain_and_mesh/cylinder_mesh.py`,
# just exported with a single `allBoundary` physical group instead of 6, to
# work around the gmshToFoam multi-patch crash.
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
info = build_mesh(D=1.0, merge_boundary=True, model_name="cylinder_openfoam")
gmsh.model.mesh.generate(3)
gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
mesh_path = os.path.join(MESH_SHARED, "cylinder.msh")
gmsh.write(mesh_path)
params = info["params"]
print("wrote", mesh_path)
print("params:", params)
gmsh.finalize()


# ## 2. Write topoSetDict / createPatchDict
# 
# Each target patch is derived independently from the full `allBoundary` set
# using a geometric selector:
# - `inlet`/`outlet`/`top`/`bottom`: a thin box straddling that boundary plane
# - `frontAndBack`: faces whose normal is aligned with z (unambiguous --
#   the only patch with a z-component to its normal)
# - `cylinder`: faces within a small radius of the z-axis, *excluding* any
#   z-normal faces (needed because near the cylinder, front/back cap faces are
#   also geometrically close to the axis and would otherwise be double-counted
#   -- confirmed and fixed during pipeline validation).
D = params["D"]
xmin, xmax, ymin, ymax, dz = params["xmin"], params["xmax"], params["ymin"], params["ymax"], params["dz"]
eps = 0.01 * D

toposet_dict = f'''FoamFile {{ version 2.0; format ascii; class dictionary; object topoSetDict; }}

actions
(
    {{ name f_inlet;  type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_inlet;  type faceSet; action subset; source boxToFace; box ({xmin-eps} {ymin-1} {-1}) ({xmin+eps} {ymax+1} {dz+1}); }}

    {{ name f_outlet; type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_outlet; type faceSet; action subset; source boxToFace; box ({xmax-eps} {ymin-1} {-1}) ({xmax+eps} {ymax+1} {dz+1}); }}

    {{ name f_bottom; type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_bottom; type faceSet; action subset; source boxToFace; box ({xmin-1} {ymin-eps} {-1}) ({xmax+1} {ymin+eps} {dz+1}); }}

    {{ name f_top;    type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_top;    type faceSet; action subset; source boxToFace; box ({xmin-1} {ymax-eps} {-1}) ({xmax+1} {ymax+eps} {dz+1}); }}

    {{ name f_frontback; type faceSet; action new; source normalToFace; normal (0 0 1); cos 0.9; }}
    {{ name f_frontback; type faceSet; action add; source normalToFace; normal (0 0 -1); cos 0.9; }}

    {{ name f_cylinder; type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_cylinder; type faceSet; action subset; source cylinderToFace; p1 (0 0 {-dz}); p2 (0 0 {2*dz}); radius {0.5*D + 0.1*D}; }}
    {{ name f_cylinder; type faceSet; action delete; source normalToFace; normal (0 0 1); cos 0.9; }}
    {{ name f_cylinder; type faceSet; action delete; source normalToFace; normal (0 0 -1); cos 0.9; }}
);
'''

createpatch_dict = '''FoamFile { version 2.0; format ascii; class dictionary; object createPatchDict; }
pointSync false;
patches
(
    { name inlet;        patchInfo { type patch; } constructFrom set; set f_inlet; }
    { name outlet;       patchInfo { type patch; } constructFrom set; set f_outlet; }
    { name top;          patchInfo { type patch; } constructFrom set; set f_top; }
    { name bottom;       patchInfo { type patch; } constructFrom set; set f_bottom; }
    { name cylinder;     patchInfo { type wall; }  constructFrom set; set f_cylinder; }
    { name frontAndBack; patchInfo { type empty; } constructFrom set; set f_frontback; }
);
'''

os.makedirs(f"{MESH_SHARED}/system", exist_ok=True)
with open(f"{MESH_SHARED}/system/topoSetDict", "w") as f:
    f.write(toposet_dict)
with open(f"{MESH_SHARED}/system/createPatchDict", "w") as f:
    f.write(createpatch_dict)
print("wrote topoSetDict and createPatchDict")


# ## 3. Convert mesh -> topoSet -> createPatch -> checkMesh
# 
# This is a one-time step: the resulting `constant/polyMesh` is shared (copied)
# into all 5 case directories below, since they all use the identical mesh.
# minimal placeholder system files needed just for the mesh-processing utilities to run
_placeholder_control = '''FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1;
writeControl timeStep; writeInterval 1; purgeWrite 0; writeFormat ascii; writePrecision 6;
writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
'''
_placeholder_schemes = '''FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss upwind; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
'''
_placeholder_solution = '''FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers { p { solver GAMG; tolerance 1e-6; relTol 0.1; } U { solver smoothSolver; tolerance 1e-6; relTol 0.1; } }
SIMPLE { residualControl { p 1e-3; U 1e-3; } }
'''
with open(f"{MESH_SHARED}/system/controlDict", "w") as f:
    f.write(_placeholder_control)
with open(f"{MESH_SHARED}/system/fvSchemes", "w") as f:
    f.write(_placeholder_schemes)
with open(f"{MESH_SHARED}/system/fvSolution", "w") as f:
    f.write(_placeholder_solution)
os.makedirs(f"{MESH_SHARED}/constant", exist_ok=True)

script = '''
gmshToFoam -case /work cylinder.msh
topoSet -dict system/topoSetDict
createPatch -overwrite
checkMesh
'''
result = run_in_container(os.path.abspath(MESH_SHARED), script)
print_result(result, tail=80)
assert result.returncode == 0, "mesh conversion pipeline failed -- see output above"
assert os.path.isdir(f"{MESH_SHARED}/constant/polyMesh"), "polyMesh not found after conversion"
print("Mesh conversion + patch splitting succeeded.")
print(os.listdir(f"{MESH_SHARED}/constant/polyMesh"))


# ## 4. Generate the 5 case directories
# 
# Writes `0/`, `constant/` (transport + turbulence properties), and `system/`
# (controlDict with `forceCoeffs` function object, fvSchemes, fvSolution) for
# each case, then copies in the shared `polyMesh`.
CASES_DIR = "cases"
case_templates.write_all_cases(CASES_DIR)

for name in case_templates.CASES:
    dst = f"{CASES_DIR}/{name}/constant/polyMesh"
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(f"{MESH_SHARED}/constant/polyMesh", dst)
    print(f"copied mesh into {name}")


# ## 5. Run the cases
# 
# Steady cases (Re=10, 40) first since they're cheap; then the two laminar
# unsteady cases (Re=100, 200); the turbulent case (Re=1000) last since it's
# the riskiest (turbulence model + wall treatment).
# 
# Each run: `checkMesh` first (sanity check), then the solver.
def run_case(name, solver, timeout=1800):
    case_path = os.path.abspath(f"{CASES_DIR}/{name}")
    script = f'''
checkMesh > log.checkMesh 2>&1
tail -20 log.checkMesh
{solver} > log.{solver} 2>&1
tail -40 log.{solver}
'''
    result = run_in_container(case_path, script, timeout=timeout)
    print(f"=== {name} (returncode {result.returncode}) ===")
    print_result(result, tail=60)
    return result
r_re10 = run_case("Re10_simpleFoam", "simpleFoam", timeout=600)
r_re40 = run_case("Re40_simpleFoam", "simpleFoam", timeout=600)


# ## Summary so far
# 
# Steady cases run above; the two laminar unsteady cases (Re=100, 200,
# ~16000 timesteps each) and the turbulent Re=1000 case run next -- each takes
# substantially longer, so they're run as separate cells (and can be
# backgrounded) rather than blocking script execution end-to-end.

# ## 6. Unsteady laminar cases (Re=100, Re=200)
# 
# ~16,000 timesteps each (dt=0.005, endTime=80, ~13-15 shedding cycles).
r_re100 = run_case("Re100_icoFoam", "icoFoam", timeout=3600)
r_re200 = run_case("Re200_icoFoam", "icoFoam", timeout=3600)


# ## 7. Turbulent case (Re=1000, pimpleFoam + k-omega SST)
r_re1000 = run_case("Re1000_pimpleFoam_kOmegaSST", "pimpleFoam", timeout=3600)

