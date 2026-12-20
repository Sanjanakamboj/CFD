#!/usr/bin/env python3
"""Generate OpenFOAM (v2512) cases for flow past a circular cylinder at Re = 3900.

Two case types share one 2D cross-section mesh:

* ``urans2d`` - 2D URANS, k-omega SST, one cell in z with ``empty`` front/back.
* ``les3d``   - coarse 3D LES, WALE sub-grid model, spanwise extent pi*D with
                periodic (cyclic) front/back patches.

Non-dimensional set-up: D = 1, U_inf = 1, nu = 1/Re.

Mesh topology (blockMesh, 12 blocks): an O-grid annulus from the cylinder
(r = 0.5) to r = Ro, split into 4 blocks at the diagonals, surrounded by
8 H-blocks that reach the domain box x in [-xu, xd], y in [-H, H].
The annulus is a true annulus (all radial grid lines have the same length),
so the wall-normal spacing is the same all around the cylinder.

Usage:
    python3 case/make_case.py urans2d runs/urans2d
    python3 case/make_case.py les3d   runs/les3d --nz 48 --np 12
    python3 case/make_case.py --mesh-info        # print cell counts only
"""
import argparse
import math
import os
import shutil
from dataclasses import dataclass, field

RE = 3900.0
NU = 1.0 / RE


# ---------------------------------------------------------------- mesh ------
@dataclass
class MeshSpec:
    R: float = 0.5            # cylinder radius (D = 1)
    Ro: float = 2.0           # outer radius of the O-grid annulus
    xu: float = 10.0          # inlet distance upstream of the cylinder centre
    xd: float = 20.0          # outlet distance downstream
    H: float = 10.0           # half-height of the domain (blockage 5 %)
    Lz: float = math.pi       # spanwise extent
    nz: int = 48              # cells in z (1 for 2D)
    nq: int = 48              # cells per quarter of the circumference
    dr_wall: float = 0.002    # first cell height at the wall
    # radial segments: (thickness, start size, end size)
    radial: list = field(default_factory=lambda: [(0.1, 0.002, 0.016),
                                                  (1.4, 0.016, 0.065)])
    # downstream (wake) segments along the bottom/top block edges
    wake: list = field(default_factory=lambda: [(4.586, 0.065, 0.09),
                                                (14.0, 0.09, 0.6)])
    d_far: float = 1.0        # cell size at inlet / top / bottom boundaries
    d_ring: float = 0.065     # cell size at the outer edge of the annulus


def seg_cells(L, ds, de):
    """Number of cells and expansion ratio (last/first) for a geometric
    segment of length L whose first cell is ds and last cell is de."""
    if abs(de - ds) / min(ds, de) < 0.05:
        n = max(1, round(L / (0.5 * (ds + de))))
        return n, de / ds
    q = (L - ds) / (L - de)
    n = 1 + math.log(de / ds) / math.log(q)
    return max(1, round(n)), de / ds


def multigrading(segments):
    """Return (total cells, blockMesh grading string) for a list of
    (length, start, end) segments."""
    parts, ntot = [], 0
    for L, ds, de in segments:
        n, e = seg_cells(L, ds, de)
        parts.append((L, n, e))
        ntot += n
    if len(parts) == 1:
        return ntot, f"{parts[0][2]:.6g}"
    s = " ".join(f"({L:.6g} {n} {e:.6g})" for L, n, e in parts)
    return ntot, f"({s})"


def block_mesh_dict(m: MeshSpec, two_d: bool):
    b = m.Ro / math.sqrt(2.0)
    X = [-m.xu, -b, b, m.xd]
    Y = [-m.H, -b, b, m.H]
    zs = [0.0, m.Lz]

    def g(i, j):                      # box-grid vertex index (one plane)
        return 4 + i + 4 * j

    # inner circle at -45, 45, 135, 225 degrees -> indices 0..3
    ang = [math.radians(-45 + 90 * k) for k in range(4)]
    # outer circle (Ro) at the same angles = inner corners of the box grid
    outer = [g(2, 1), g(2, 2), g(1, 2), g(1, 1)]

    pts2d = [(m.R * math.cos(a), m.R * math.sin(a)) for a in ang]
    for j in range(4):
        for i in range(4):
            pts2d.append((X[i], Y[j]))
    npl = len(pts2d)                  # 20 vertices per plane

    verts = [(x, y, z) for z in zs for (x, y) in pts2d]

    def v(p, k):
        return p + npl * k

    nr, gr_r = multigrading(m.radial)
    nw, gr_w = multigrading(m.wake)
    L_side = m.xu - b
    nl, gr_l = multigrading([(L_side, m.d_far, m.d_ring)])
    nt_up, gr_t_up = multigrading([(m.H - b, m.d_ring, m.d_far)])
    nt_dn, gr_t_dn = multigrading([(m.H - b, m.d_far, m.d_ring)])
    assert nt_up == nt_dn
    nt = nt_up
    nq, nz = m.nq, m.nz

    blocks = []
    # O-grid annulus: x1 = radial (outward), x2 = azimuthal (counter-clockwise)
    for k in range(4):
        c0, c1 = k, (k + 1) % 4
        o0, o1 = outer[k], outer[(k + 1) % 4]
        hexv = [v(c0, 0), v(o0, 0), v(o1, 0), v(c1, 0),
                v(c0, 1), v(o0, 1), v(o1, 1), v(c1, 1)]
        blocks.append((hexv, (nr, nq, nz), (gr_r, "1", "1")))

    # H-blocks around the annulus: x1 = +x, x2 = +y
    nx_i = {0: (nl, gr_l), 1: (nq, "1"), 2: (nw, gr_w)}
    ny_j = {0: (nt, gr_t_dn), 1: (nq, "1"), 2: (nt, gr_t_up)}
    for j in range(3):
        for i in range(3):
            if (i, j) == (1, 1):
                continue
            hexv = [v(g(i, j), 0), v(g(i + 1, j), 0), v(g(i + 1, j + 1), 0), v(g(i, j + 1), 0),
                    v(g(i, j), 1), v(g(i + 1, j), 1), v(g(i + 1, j + 1), 1), v(g(i, j + 1), 1)]
            (nx, gx), (ny, gy) = nx_i[i], ny_j[j]
            blocks.append((hexv, (nx, ny, nz), (gx, gy, "1")))

    # arc edges
    edges = []
    for kz, z in enumerate(zs):
        for k in range(4):
            amid = ang[k] + math.pi / 4
            for (a, bb, r) in ((k, (k + 1) % 4, m.R), (outer[k], outer[(k + 1) % 4], m.Ro)):
                edges.append((v(a, kz), v(bb, kz),
                              (r * math.cos(amid), r * math.sin(amid), z)))

    # boundary faces, classified geometrically
    local_faces = [(0, 4, 7, 3), (1, 2, 6, 5), (0, 1, 5, 4),
                   (3, 7, 6, 2), (0, 3, 2, 1), (4, 5, 6, 7)]
    patches = {n: [] for n in ("cylinder", "inlet", "outlet", "top", "bottom", "back", "front")}
    tol = 1e-9
    for hexv, _, _ in blocks:
        for lf in local_faces:
            f = [hexv[i] for i in lf]
            P = [verts[i] for i in f]
            if all(abs(p[0] + m.xu) < tol for p in P):
                patches["inlet"].append(f)
            elif all(abs(p[0] - m.xd) < tol for p in P):
                patches["outlet"].append(f)
            elif all(abs(p[1] - m.H) < tol for p in P):
                patches["top"].append(f)
            elif all(abs(p[1] + m.H) < tol for p in P):
                patches["bottom"].append(f)
            elif all(abs(p[2]) < tol for p in P):
                patches["back"].append(f)
            elif all(abs(p[2] - m.Lz) < tol for p in P):
                patches["front"].append(f)
            elif all(abs(math.hypot(p[0], p[1]) - m.R) < 1e-6 for p in P):
                patches["cylinder"].append(f)

    ncells = sum(c[0] * c[1] * c[2] for _, c, _ in blocks)

    out = [FOAM_HEADER("dictionary", "blockMeshDict"), "scale 1;\n", "vertices\n("]
    for i, (x, y, z) in enumerate(verts):
        out.append(f"    ({x:.10g} {y:.10g} {z:.10g}) // {i}")
    out.append(");\n\nblocks\n(")
    for hexv, c, gr in blocks:
        out.append(f"    hex ({' '.join(map(str, hexv))}) ({c[0]} {c[1]} {c[2]}) "
                   f"simpleGrading ({gr[0]} {gr[1]} {gr[2]})")
    out.append(");\n\nedges\n(")
    for a, bb, p in edges:
        out.append(f"    arc {a} {bb} ({p[0]:.10g} {p[1]:.10g} {p[2]:.10g})")
    out.append(");\n\nboundary\n(")

    def patch(name, typ, extra=""):
        fs = "\n".join(f"            ({' '.join(map(str, f))})" for f in patches[name])
        return (f"    {name}\n    {{\n        type {typ};{extra}\n"
                f"        faces\n        (\n{fs}\n        );\n    }}")

    out.append(patch("cylinder", "wall"))
    out.append(patch("inlet", "patch"))
    out.append(patch("outlet", "patch"))
    out.append(patch("top", "patch"))
    out.append(patch("bottom", "patch"))
    if two_d:
        out.append(patch("front", "empty"))
        out.append(patch("back", "empty"))
    else:
        out.append(patch("front", "cyclic", "\n        neighbourPatch back;"))
        out.append(patch("back", "cyclic", "\n        neighbourPatch front;"))
    out.append(");\n\nmergePatchPairs\n(\n);\n")
    info = dict(cells=ncells, cells_2d=ncells // nz, nr=nr, nq=nq, ntheta=4 * nq,
                nw=nw, nl=nl, nt=nt, nz=nz, Lz=m.Lz,
                dz=m.Lz / nz, n_faces={k: len(vv) for k, vv in patches.items()})
    return "\n".join(out), info


# ------------------------------------------------------------ dictionaries --
def FOAM_HEADER(cls, obj, location=None):
    loc = f'    location    "{location}";\n' if location else ""
    return ("/*--------------------------------*- C++ -*----------------------------------*\\\n"
            "  Generated by case/make_case.py (cylinder Re = 3900 RANS/LES comparison)\n"
            "\\*---------------------------------------------------------------------------*/\n"
            "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n{loc}    object      {obj};\n}}\n")


def field_file(cls, name, dims, internal, bcs):
    s = FOAM_HEADER(cls, name, "0") + f"\ndimensions      {dims};\n\ninternalField   {internal};\n\nboundaryField\n{{\n"
    for patch, body in bcs.items():
        s += f"    {patch}\n    {{\n"
        for line in body.strip().splitlines():
            s += f"        {line.strip()}\n"
        s += "    }\n"
    return s + "}\n"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def fields(kind, two_d, k_in, w_in, nut_in):
    side = "type empty;" if two_d else "type cyclic;"
    common = {"front": side, "back": side}
    U = {
        "inlet": "type fixedValue;\nvalue uniform (1 0 0);",
        "outlet": "type inletOutlet;\ninletValue uniform (0 0 0);\nvalue uniform (1 0 0);",
        "top": "type slip;", "bottom": "type slip;",
        "cylinder": "type noSlip;", **common}
    p = {
        "inlet": "type zeroGradient;",
        "outlet": "type fixedValue;\nvalue uniform 0;",
        "top": "type slip;", "bottom": "type slip;",
        "cylinder": "type zeroGradient;", **common}
    out = {"U": field_file("volVectorField", "U", "[0 1 -1 0 0 0 0]", "uniform (1 0 0)", U),
           "p": field_file("volScalarField", "p", "[0 2 -2 0 0 0 0]", "uniform 0", p)}
    if kind == "les3d":
        nut = {"inlet": "type calculated;\nvalue uniform 0;",
               "outlet": "type calculated;\nvalue uniform 0;",
               "top": "type calculated;\nvalue uniform 0;",
               "bottom": "type calculated;\nvalue uniform 0;",
               "cylinder": "type fixedValue;\nvalue uniform 0;", **common}
        out["nut"] = field_file("volScalarField", "nut", "[0 2 -1 0 0 0 0]", "uniform 0", nut)
    else:
        def turb(name, dims, val, wall):
            bc = {"inlet": f"type fixedValue;\nvalue uniform {val:.6g};",
                  "outlet": f"type inletOutlet;\ninletValue uniform {val:.6g};\nvalue uniform {val:.6g};",
                  "top": "type slip;", "bottom": "type slip;",
                  "cylinder": wall, **common}
            return field_file("volScalarField", name, dims, f"uniform {val:.6g}", bc)
        out["k"] = turb("k", "[0 2 -2 0 0 0 0]", k_in, "type fixedValue;\nvalue uniform 1e-12;")
        out["omega"] = turb("omega", "[0 0 -1 0 0 0 0]", w_in,
                            f"type omegaWallFunction;\nvalue uniform {w_in:.6g};")
        nut = {"inlet": "type calculated;\nvalue uniform 0;",
               "outlet": "type calculated;\nvalue uniform 0;",
               "top": "type calculated;\nvalue uniform 0;",
               "bottom": "type calculated;\nvalue uniform 0;",
               "cylinder": "type nutLowReWallFunction;\nvalue uniform 0;", **common}
        out["nut"] = field_file("volScalarField", "nut", "[0 2 -1 0 0 0 0]", f"uniform {nut_in:.6g}", nut)
    return out


def control_dict(kind, a):
    two_d = kind == "urans2d"
    Aref = a.Lz
    if a.fixed_dt:
        tstep = f"deltaT          {a.dt};\nadjustTimeStep  no;\nmaxCo           {a.maxco};"
    else:
        tstep = f"deltaT          {a.dt};\nadjustTimeStep  yes;\nmaxCo           {a.maxco};\nmaxDeltaT       0.02;"
    fos = f"""
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             false;
        patches         (cylinder);
        rho             rhoInf;
        rhoInf          1;
        CofR            (0 0 0);
        liftDir         (0 1 0);
        dragDir         (1 0 0);
        pitchAxis       (0 0 1);
        magUInf         1;
        lRef            1;
        Aref            {Aref:.10g};
    }}

    fieldAverage1
    {{
        type            fieldAverage;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        timeStart       {a.avg_start};
        fields
        (
            U {{ mean on; prime2Mean on; base time; }}
            p {{ mean on; prime2Mean on; base time; }}
            nut {{ mean on; prime2Mean off; base time; }}
{"            k { mean on; prime2Mean off; base time; }" if two_d else ""}
        );
    }}

    inletPressure
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   {a.sample_every};
        log             false;
        regionType      patch;
        name            inlet;
        operation       areaAverage;
        writeFields     false;
        fields          (p);
    }}

    basePressure
    {{
        type            probes;
        libs            (sampling);
        writeControl    timeStep;
        writeInterval   {a.sample_every};
        log             false;
        fields          (p U);
        probeLocations
        (
            (0.5005 0 {0.5 * a.Lz / a.nz if not two_d else 0.5 * a.Lz:.10g})
            (2.0 0 {0.5 * a.Lz / a.nz if not two_d else 0.5 * a.Lz:.10g})
            (5.0 0 {0.5 * a.Lz / a.nz if not two_d else 0.5 * a.Lz:.10g})
        );
    }}

    yPlus1
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }}
"""
    if not two_d and a.spod_probes:
        # regular grid of probes on one x-y plane (mid-span cell centres) for SPOD
        zc = (a.nz // 2 + 0.5) * a.Lz / a.nz
        pts = []
        xs = [round(0.6 + 0.1 * i, 6) for i in range(int(round((8.0 - 0.6) / 0.1)) + 1)]
        ys = [round(-2.0 + 0.1 * j, 6) for j in range(41)]
        for xx in xs:
            for yy in ys:
                pts.append(f"            ({xx:.6g} {yy:.6g} {zc:.10g})")
        fos += f"""
    spodPlane
    {{
        type            probes;
        libs            (sampling);
        writeControl    timeStep;
        writeInterval   {a.spod_every};
        timeStart       {a.avg_start};
        log             false;
        fields          (U);
        fixedLocations  true;
        interpolationScheme cell;
        probeLocations
        (
{chr(10).join(pts)}
        );
    }}
"""
    return FOAM_HEADER("dictionary", "controlDict", "system") + f"""
application     pimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {a.end_time};
{tstep}
writeControl    adjustableRunTime;
writeInterval   {a.write_interval};
purgeWrite      {a.purge};
writeFormat     {a.write_format};
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable true;

functions
{{{fos}}}
"""


def fv_schemes(kind):
    if kind == "les3d":
        div = """    div(phi,U)      Gauss LUST grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;"""
    else:
        div = """    div(phi,U)      Gauss linearUpwind grad(U);
    div(phi,k)      Gauss limitedLinear 1;
    div(phi,omega)  Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;"""
    return FOAM_HEADER("dictionary", "fvSchemes", "system") + f"""
ddtSchemes      {{ default backward; }}
gradSchemes     {{ default Gauss linear; }}
divSchemes
{{
    default         none;
{div}
}}
laplacianSchemes     {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes        {{ default corrected; }}
wallDist             {{ method meshWave; }}
"""


def fv_solution(kind):
    turb = "|k|omega" if kind == "urans2d" else ""
    return FOAM_HEADER("dictionary", "fvSolution", "system") + f"""
solvers
{{
    p
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0.01;
    }}
    pFinal
    {{
        $p;
        tolerance       1e-6;
        relTol          0;
    }}
    "(U{turb})"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0.1;
    }}
    "(U{turb})Final"
    {{
        $U;
        relTol          0;
    }}
}}

PIMPLE
{{
    momentumPredictor yes;
    nOuterCorrectors 1;
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       0;
}}
"""


def turbulence_properties(kind):
    if kind == "les3d":
        body = """simulationType  LES;

LES
{
    LESModel        WALE;
    turbulence      on;
    printCoeffs     on;
    delta           cubeRootVol;
    cubeRootVolCoeffs
    {
        deltaCoeff  1;
    }
}"""
    else:
        body = """simulationType  RAS;

RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}"""
    return FOAM_HEADER("dictionary", "turbulenceProperties", "constant") + "\n" + body + "\n"


def transport_properties():
    return FOAM_HEADER("dictionary", "transportProperties", "constant") + f"""
transportModel  Newtonian;
nu              {NU:.10g};   // nu = U D / Re with U = D = 1, Re = 3900
"""


def decompose_dict(n):
    return FOAM_HEADER("dictionary", "decomposeParDict", "system") + f"""
numberOfSubdomains {n};
method          scotch;
"""


def set_expr_dict(amp, Lz):
    # 3D perturbation to break spanwise symmetry, concentrated around the wake
    # centreline (|y| of order 3D); random part plus one/two spanwise waves.
    k = 2 * math.pi / Lz
    return FOAM_HEADER("dictionary", "setExprFieldsDict", "system") + f"""
expressions
(
    U
    {{
        field       U;
        dimensions  [0 1 -1 0 0 0 0];
        constants
        {{
            amp {amp};
        }}
        // added to the existing U (uniform flow, or URANS field mapped with mapFields)
        expression
        #{{
            1.0*U + vector
            (
                $[constants.amp]*(rand()-0.5)*exp(-0.1*(pos().y()*pos().y())),
                $[constants.amp]*((rand()-0.5) + 0.5*sin({k:.10g}*pos().z()))*exp(-0.1*(pos().y()*pos().y())),
                $[constants.amp]*((rand()-0.5) + 0.5*cos(2*{k:.10g}*pos().z()))*exp(-0.1*(pos().y()*pos().y()))
            )
        #}};
    }}
);
"""


ALLRUN = """#!/bin/bash
# Mesh, initialise and run the case inside the opencfd/openfoam-default container.
# Usage (inside the container, from the case directory): ./Allrun <nprocs>
set -e
cd "${0%/*}"
NP=${1:-1}
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
[ -d constant/polyMesh ] || { blockMesh > log.blockMesh 2>&1; checkMesh > log.checkMesh 2>&1 || true; }
[ -d 0 ] || cp -r 0.orig 0
if [ -f system/setExprFieldsDict ] && [ ! -f .initialised ]; then
    setExprFields > log.setExprFields 2>&1 && touch .initialised
fi
if [ "$NP" -gt 1 ]; then
    [ -d processor0 ] || decomposePar > log.decomposePar 2>&1
    mpirun --oversubscribe -np "$NP" pimpleFoam -parallel >> log.pimpleFoam 2>&1
else
    pimpleFoam >> log.pimpleFoam 2>&1
fi
"""


def make_case(kind, path, a):
    two_d = kind == "urans2d"
    m = MeshSpec(Lz=a.Lz, nz=1 if two_d else a.nz, nq=a.nq)
    bmd, info = block_mesh_dict(m, two_d)
    if os.path.exists(path) and a.force:
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=False)
    write(f"{path}/system/blockMeshDict", bmd)
    write(f"{path}/system/controlDict", control_dict(kind, a))
    write(f"{path}/system/fvSchemes", fv_schemes(kind))
    write(f"{path}/system/fvSolution", fv_solution(kind))
    write(f"{path}/system/decomposeParDict", decompose_dict(a.np))
    write(f"{path}/constant/turbulenceProperties", turbulence_properties(kind))
    write(f"{path}/constant/transportProperties", transport_properties())
    # free-stream turbulence for SST: intensity Tu, eddy-viscosity ratio nut/nu
    k_in = 1.5 * (a.tu * 1.0) ** 2
    nut_in = a.visc_ratio * NU
    w_in = k_in / nut_in
    for name, txt in fields(kind, two_d, k_in, w_in, nut_in).items():
        write(f"{path}/0.orig/{name}", txt)
    if not two_d and a.perturb > 0:
        write(f"{path}/system/setExprFieldsDict", set_expr_dict(a.perturb, a.Lz))
    write(f"{path}/Allrun", ALLRUN)
    os.chmod(f"{path}/Allrun", 0o755)
    info.update(kind=kind, k_in=k_in, omega_in=w_in, nut_in=nut_in)
    with open(f"{path}/case_info.txt", "w") as f:
        for kk, vv in info.items():
            f.write(f"{kk}: {vv}\n")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", nargs="?", choices=["urans2d", "les3d"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--mesh-info", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an existing case folder")
    ap.add_argument("--nz", type=int, default=48)
    ap.add_argument("--nq", type=int, default=48)
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--end-time", dest="end_time", type=float, default=300)
    ap.add_argument("--avg-start", dest="avg_start", type=float, default=100)
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--fixed-dt", dest="fixed_dt", action="store_true")
    ap.add_argument("--maxco", type=float, default=0.9)
    ap.add_argument("--write-interval", dest="write_interval", type=float, default=50)
    ap.add_argument("--purge", type=int, default=2)
    ap.add_argument("--write-format", dest="write_format", default="binary")
    ap.add_argument("--sample-every", dest="sample_every", type=int, default=1)
    ap.add_argument("--spod-probes", dest="spod_probes", action="store_true",
                    help="add a 3075-point probe plane for SPOD (NOT used in the production LES: "
                         "probe location in v2512 searches every cell and took >20 min to start "
                         "on the shared machine)")
    ap.add_argument("--spod-every", dest="spod_every", type=int, default=10)
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="write a setExprFieldsDict with uniform flow + 3D noise of this amplitude "
                         "(not used for the production LES: scripts/prepare_les.sh maps the URANS "
                         "field and adds noise with scripts/add_noise.py)")
    ap.add_argument("--tu", type=float, default=0.01, help="SST inlet turbulence intensity")
    ap.add_argument("--visc-ratio", dest="visc_ratio", type=float, default=1.0)
    ap.add_argument("--Lz", type=float, default=None)
    a = ap.parse_args()

    if a.mesh_info:
        for nz in (1, a.nz):
            _, info = block_mesh_dict(MeshSpec(nz=nz, nq=a.nq), nz == 1)
            print(info)
        return
    if a.Lz is None:
        a.Lz = math.pi
    info = make_case(a.kind, a.path, a)
    print(info)


if __name__ == "__main__":
    main()
