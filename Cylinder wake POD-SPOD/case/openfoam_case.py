"""Build and run the 2D laminar cylinder-wake case in OpenFOAM v2512 (Docker).

Usage (from the repository root):

    python case/openfoam_case.py mesh                    # gmsh -> polyMesh (once)
    python case/openfoam_case.py setup  --re 100         # write runs/Re100
    python case/openfoam_case.py run    --re 100 --phase transient
    python case/openfoam_case.py run    --re 100 --phase sample

Set-up (non-dimensional, as in github.com/Sanjanakamboj/CFD "Flow past
cylinder"): D = 1, U_inf = 1, nu = 1/Re; domain 8D upstream, 25D downstream,
+-10D lateral; one cell thick in z (dz = 0.1) with `empty` front/back.

The run has two phases:
  transient : t = 0 -> T_TRANSIENT, sparse output, lets shedding saturate
  sample    : t = T_TRANSIENT -> T_END, full fields written every
              SNAPSHOT_STEPS time steps (the POD/SPOD snapshots)
Cl and Cd are logged at every time step in both phases.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

IMAGE = "opencfd/openfoam-default:2512"
MESH_DIR = os.path.join(ROOT, "runs", "mesh")

DT = 0.005            # solver time step (as in the reference study)
T_TRANSIENT = 200.0   # end of start-up phase
T_END = 600.0         # end of sampling phase -> 400 time units of snapshots
SNAPSHOT_STEPS = 40   # snapshot every 40 steps = every 0.2 time units

HEADER = "FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"


# ---------------------------------------------------------------- docker
def docker(case_dir, script, copy_through_container=False, log=None, name=None):
    """Run a bash script in the OpenFOAM container with case_dir as cwd.

    copy_through_container=True copies the case into the container's own
    filesystem first and back afterwards. The reference study found that
    gmshToFoam crashes on a macOS bind mount, so the mesh step uses this.
    """
    if copy_through_container:
        body = ("set -e; mkdir -p /work; cp -r /data/. /work/; cd /work; set +e\n"
                f"{script}\nrc=$?\nset -e; cp -r /work/. /data/; exit $rc\n")
    else:
        body = f"cd /data\n{script}\n"
    cmd = ["docker", "run", "--rm"] + (["--name", name] if name else []) + [
           "-v", f"{os.path.abspath(case_dir)}:/data", IMAGE, "bash", "-lc", body]
    print("$", " ".join(cmd[:6]), "... (script below)\n" + script)
    out = open(log, "w") if log else None
    res = subprocess.run(cmd, stdout=out or None, stderr=subprocess.STDOUT if out else None)
    if out:
        out.close()
    if res.returncode != 0:
        raise SystemExit(f"container step failed (exit {res.returncode})")


# ---------------------------------------------------------------- mesh
def build_mesh():
    import gmsh
    from mesh_builder import build_mesh as gmsh_build

    os.makedirs(os.path.join(MESH_DIR, "system"), exist_ok=True)
    os.makedirs(os.path.join(MESH_DIR, "constant"), exist_ok=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    info = gmsh_build(D=1.0, merge_boundary=True, model_name="cylinder_openfoam")
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(os.path.join(MESH_DIR, "cylinder.msh"))
    gmsh.finalize()
    p = info["params"]
    D, dz, eps = p["D"], p["dz"], 0.01 * p["D"]
    xmin, xmax, ymin, ymax = p["xmin"], p["xmax"], p["ymin"], p["ymax"]

    # split the single allBoundary patch into named patches (same selectors
    # as the reference study)
    toposet = HEADER.format(cls="dictionary", obj="topoSetDict") + f"""
actions
(
    {{ name f_inlet;  type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_inlet;  type faceSet; action subset; source boxToFace; box ({xmin-eps} {ymin-1} -1) ({xmin+eps} {ymax+1} {dz+1}); }}
    {{ name f_outlet; type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_outlet; type faceSet; action subset; source boxToFace; box ({xmax-eps} {ymin-1} -1) ({xmax+eps} {ymax+1} {dz+1}); }}
    {{ name f_bottom; type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_bottom; type faceSet; action subset; source boxToFace; box ({xmin-1} {ymin-eps} -1) ({xmax+1} {ymin+eps} {dz+1}); }}
    {{ name f_top;    type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_top;    type faceSet; action subset; source boxToFace; box ({xmin-1} {ymax-eps} -1) ({xmax+1} {ymax+eps} {dz+1}); }}
    {{ name f_frontback; type faceSet; action new; source normalToFace; normal (0 0 1); cos 0.9; }}
    {{ name f_frontback; type faceSet; action add; source normalToFace; normal (0 0 -1); cos 0.9; }}
    {{ name f_cylinder; type faceSet; action new; source patchToFace; patch allBoundary; }}
    {{ name f_cylinder; type faceSet; action subset; source cylinderToFace; p1 (0 0 {-dz}); p2 (0 0 {2*dz}); radius {0.6*D}; }}
    {{ name f_cylinder; type faceSet; action delete; source normalToFace; normal (0 0 1); cos 0.9; }}
    {{ name f_cylinder; type faceSet; action delete; source normalToFace; normal (0 0 -1); cos 0.9; }}
);
"""
    createpatch = HEADER.format(cls="dictionary", obj="createPatchDict") + """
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
"""
    placeholder_control = HEADER.format(cls="dictionary", obj="controlDict") + """
application icoFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 1;
deltaT 1; writeControl timeStep; writeInterval 1; writeFormat ascii;
writePrecision 6; timeFormat general; timePrecision 6;
"""
    w = lambda name, txt: open(os.path.join(MESH_DIR, "system", name), "w").write(txt)
    w("topoSetDict", toposet)
    w("createPatchDict", createpatch)
    w("controlDict", placeholder_control)
    w("fvSchemes", fv_schemes())
    w("fvSolution", fv_solution())

    docker(MESH_DIR, "gmshToFoam cylinder.msh > log.gmshToFoam 2>&1 || exit 1\n"
                     "topoSet > log.topoSet 2>&1 || exit 1\n"
                     "createPatch -overwrite > log.createPatch 2>&1 || exit 1\n"
                     "checkMesh > log.checkMesh 2>&1; tail -25 log.checkMesh",
           copy_through_container=True)


# ---------------------------------------------------------------- case files
def fv_schemes():
    return HEADER.format(cls="dictionary", obj="fvSchemes") + """
ddtSchemes      { default backward; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; div(phi,U) Gauss linearUpwind grad(U); }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
"""


def fv_solution():
    return HEADER.format(cls="dictionary", obj="fvSolution") + """
solvers
{
    p     { solver GAMG; smoother GaussSeidel; tolerance 1e-07; relTol 0.01; }
    pFinal { $p; relTol 0; }
    U     { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-07; relTol 0; }
}
PISO { nCorrectors 2; nNonOrthogonalCorrectors 1; }
"""


def control_dict(end_time, write_steps):
    return HEADER.format(cls="dictionary", obj="controlDict") + f"""
application     icoFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          {DT};
writeControl    timeStep;
writeInterval   {write_steps};
purgeWrite      0;
writeFormat     binary;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;

functions
{{
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (cylinder);
        rho             rhoInf;
        rhoInf          1;
        liftDir         (0 1 0);
        dragDir         (1 0 0);
        CofR            (0 0 0.05);
        pitchAxis       (0 0 1);
        magUInf         1.0;
        lRef            1.0;
        Aref            0.1;    // D * dz
    }}
    vorticity1
    {{
        type            vorticity;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }}
}}
"""


def initial_fields():
    U = HEADER.format(cls="volVectorField", obj="U") + """
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (1 0 0);
boundaryField
{
    inlet        { type fixedValue; value uniform (1 0 0); }
    outlet       { type zeroGradient; }
    top          { type slip; }
    bottom       { type slip; }
    cylinder     { type noSlip; }
    frontAndBack { type empty; }
}
"""
    p = HEADER.format(cls="volScalarField", obj="p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet        { type zeroGradient; }
    outlet       { type fixedValue; value uniform 0; }
    top          { type slip; }
    bottom       { type slip; }
    cylinder     { type zeroGradient; }
    frontAndBack { type empty; }
}
"""
    return U, p


def case_dir(re):
    return os.path.join(ROOT, "runs", f"Re{re:g}")


def setup(re):
    if not os.path.isdir(os.path.join(MESH_DIR, "constant", "polyMesh")):
        raise SystemExit("run `python case/openfoam_case.py mesh` first")
    d = case_dir(re)
    if os.path.exists(d):
        raise SystemExit(f"{d} exists; remove it to set up again")
    for sub in ("0", "constant", "system"):
        os.makedirs(os.path.join(d, sub))
    shutil.copytree(os.path.join(MESH_DIR, "constant", "polyMesh"),
                    os.path.join(d, "constant", "polyMesh"))
    U, p = initial_fields()
    open(os.path.join(d, "0", "U"), "w").write(U)
    open(os.path.join(d, "0", "p"), "w").write(p)
    open(os.path.join(d, "constant", "transportProperties"), "w").write(
        HEADER.format(cls="dictionary", obj="transportProperties")
        + f"\ntransportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {1.0/re:.10g};\n")
    open(os.path.join(d, "system", "fvSchemes"), "w").write(fv_schemes())
    open(os.path.join(d, "system", "fvSolution"), "w").write(fv_solution())
    open(os.path.join(d, "system", "controlDict"), "w").write(
        control_dict(T_TRANSIENT, int(round(50.0 / DT))))
    # cell centres and volumes for the snapshot extraction / inner product
    docker(d, "checkMesh > log.checkMesh 2>&1\n"
              "postProcess -func writeCellCentres -time 0 > log.writeCellCentres 2>&1 || exit 1\n"
              "postProcess -func writeCellVolumes -time 0 > log.writeCellVolumes 2>&1 || exit 1\n"
              "grep -E 'cells:|Mesh OK|Failed' log.checkMesh")
    print("case written to", d)


def run(re, phase):
    d = case_dir(re)
    if phase == "transient":
        cd = control_dict(T_TRANSIENT, int(round(50.0 / DT)))
    elif phase == "sample":
        cd = control_dict(T_END, SNAPSHOT_STEPS)
    else:
        raise SystemExit("phase must be transient or sample")
    open(os.path.join(d, "system", "controlDict"), "w").write(cd)
    # append, so a phase restarted from its latest write keeps the earlier log
    docker(d, f"icoFoam >> log.icoFoam.{phase} 2>&1; rc=$?; tail -5 log.icoFoam.{phase}; exit $rc",
           name=f"podspod-re{re:g}-{phase}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["mesh", "setup", "run"])
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--phase", default="transient")
    a = ap.parse_args()
    if a.step == "mesh":
        build_mesh()
    elif a.step == "setup":
        setup(a.re)
    else:
        run(a.re, a.phase)
