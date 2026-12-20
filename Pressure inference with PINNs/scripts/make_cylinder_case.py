"""Write an OpenFOAM simpleFoam case for steady laminar flow past a cylinder.

Conventions follow Sanjana's CFD repo (Flow past cylinder / Re40_simpleFoam):
D = 1, U_inf = 1, nu = 1/Re, pseudo-2D (one cell thick, `empty` front/back).
The mesh is a new structured blockMesh O-grid: 4 graded blocks from the cylinder
(r = 0.5) to the square [-2, 2]^2, plus 8 Cartesian blocks out to
x in [-15, 30], y in [-15, 15] (blockage D/H = 3.3 %).

    python scripts/make_cylinder_case.py --re 40 --level 1   # ~26k cells
    python scripts/make_cylinder_case.py --re 40 --level 2   # ~59k cells (x1.5 per direction)
"""
import argparse
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = "FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n\n"

R, A = 0.5, 2.0  # cylinder radius, half-side of the inner square
X = [-15.0, -A, A, 30.0]
Y = [-15.0, -A, A, 15.0]
HZ = 0.5  # half thickness in z (Aref = D * 1)


def blockmesh(level: float) -> str:
    f = {1: 1.0, 2: 1.5, 3: 2.0}[level]  # refinement factor per direction
    nt = round(40 * f)  # cells per quarter of the circumference (and per side of the square)
    nr = round(60 * f)  # radial cells, cylinder -> square
    nx = [round(30 * f), nt, round(110 * f)]
    ny = [round(30 * f), nt, round(30 * f)]
    g_r = 15.0  # radial expansion ratio (last/first)
    gx = [1 / 12.0, 1.0, 12.0]
    gy = [1 / 12.0, 1.0, 12.0]

    pts = []

    def pid(p):
        p = (round(p[0], 10), round(p[1], 10))
        if p not in pts:
            pts.append(p)
        return pts.index(p)

    r45 = R / math.sqrt(2)
    c = [pid((-r45, -r45)), pid((r45, -r45)), pid((r45, r45)), pid((-r45, r45))]
    s = [pid((-A, -A)), pid((A, -A)), pid((A, A)), pid((-A, A))]
    grid = [[pid((X[i], Y[j])) for j in range(4)] for i in range(4)]
    n = len(pts)

    def hexa(q):
        return "(" + " ".join(str(v) for v in q + [v + n for v in q]) + ")"

    blocks = []
    # O-grid: x1 = radial (cylinder -> square), x2 = counter-clockwise
    for k in range(4):
        q = [c[(k + 1) % 4], s[(k + 1) % 4], s[(k + 2) % 4], c[(k + 2) % 4]]
        # k=0 -> east block (c1, s1, s2, c2), then north, west, south
        blocks.append(f"    hex {hexa(q)} ({nr} {nt} 1) simpleGrading ({g_r} 1 1)")
    for i in range(3):
        for j in range(3):
            if i == 1 and j == 1:
                continue
            q = [grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]]
            blocks.append(f"    hex {hexa(q)} ({nx[i]} {ny[j]} 1) simpleGrading ({gx[i]:.10g} {gy[j]:.10g} 1)")

    edges = []
    mids = [(0.0, -R), (R, 0.0), (0.0, R), (-R, 0.0)]  # arcs c0-c1, c1-c2, c2-c3, c3-c0
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        mx, my = mids[k]
        edges.append(f"    arc {a} {b} ({mx} {my} {-HZ})")
        edges.append(f"    arc {a + n} {b + n} ({mx} {my} {HZ})")

    def face(a, b):
        return f"            ({a} {b} {b + n} {a + n})"

    inlet = [face(grid[0][j], grid[0][j + 1]) for j in range(3)]
    outlet = [face(grid[3][j], grid[3][j + 1]) for j in range(3)]
    top = [face(grid[i][3], grid[i + 1][3]) for i in range(3)]
    bottom = [face(grid[i][0], grid[i + 1][0]) for i in range(3)]
    cyl = [face(c[k], c[(k + 1) % 4]) for k in range(4)]

    def patch(name, typ, faces):
        return f"    {name}\n    {{\n        type {typ};\n        faces\n        (\n" + "\n".join(faces) + "\n        );\n    }\n"

    verts = [f"    ({x:.10g} {y:.10g} {-HZ})" for x, y in pts] + [f"    ({x:.10g} {y:.10g} {HZ})" for x, y in pts]
    return (
        HEADER.format(cls="dictionary", obj="blockMeshDict")
        + "scale 1;\n\nvertices\n(\n" + "\n".join(verts) + "\n);\n\n"
        + "blocks\n(\n" + "\n".join(blocks) + "\n);\n\n"
        + "edges\n(\n" + "\n".join(edges) + "\n);\n\n"
        + "boundary\n(\n"
        + patch("inlet", "patch", inlet)
        + patch("outlet", "patch", outlet)
        + patch("top", "symmetryPlane", top)
        + patch("bottom", "symmetryPlane", bottom)
        + patch("cylinder", "wall", cyl)
        + "    frontAndBack\n    {\n        type empty;\n        faces ();\n    }\n"
        + ");\n\ndefaultPatch { name frontAndBack; type empty; }\n"
    )


# Pressure-velocity coupling. SIMPLEC (consistent) converges on M1 and M2 but diverged on M3
# (also with U relaxation 0.7), so M3 uses classic SIMPLE with explicit under-relaxation.
# The converged steady solution does not depend on these factors, only the path to it.
SOLVER = {
    "simplec": {"n_nonorth": 0, "consistent": "yes", "relax": "    equations { U 0.9; }"},
    "simple": {"n_nonorth": 1, "consistent": "no", "relax": "    fields { p 0.3; }\n    equations { U 0.7; }"},
}


def files(re: float, level: int) -> dict:
    nu = 1.0 / re
    sol = SOLVER["simple" if level == 3 else "simplec"]
    bc_common = """    top          { type symmetryPlane; }
    bottom       { type symmetryPlane; }
    frontAndBack { type empty; }
"""
    return {
        "system/blockMeshDict": blockmesh(level),
        "system/controlDict": HEADER.format(cls="dictionary", obj="controlDict") + """application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         20000;
deltaT          1;
writeControl    timeStep;
writeInterval   20000;
purgeWrite      1;
writeFormat     ascii;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;

functions
{
    forceCoeffs1
    {
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   10;
        patches         (cylinder);
        rho             rhoInf;
        rhoInf          1;
        liftDir         (0 1 0);
        dragDir         (1 0 0);
        CofR            (0 0 0);
        pitchAxis       (0 0 1);
        magUInf         1;
        lRef            1;
        Aref            1;
    }
}
""",
        "system/fvSchemes": HEADER.format(cls="dictionary", obj="fvSchemes") + """ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
""",
        "system/fvSolution": HEADER.format(cls="dictionary", obj="fvSolution") + """solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-10;
        relTol          0.05;
    }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-11;
        relTol          0.1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors {n_nonorth};
    consistent      {consistent};
    residualControl
    {
        p               1e-7;
        U               1e-8;
    }
}

relaxationFactors
{
{relax}
}
""".replace("{n_nonorth}", str(sol["n_nonorth"])).replace("{consistent}", sol["consistent"]).replace("{relax}", sol["relax"]),
        "constant/transportProperties": HEADER.format(cls="dictionary", obj="transportProperties")
        + f"transportModel  Newtonian;\nnu              {nu:.10g};\n",
        "constant/turbulenceProperties": HEADER.format(cls="dictionary", obj="turbulenceProperties")
        + "simulationType  laminar;\n",
        "0/U": HEADER.format(cls="volVectorField", obj="U") + """dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (1 0 0);
boundaryField
{
    inlet        { type fixedValue; value uniform (1 0 0); }
    outlet       { type zeroGradient; }
    cylinder     { type noSlip; }
""" + bc_common + "}\n",
        "0/p": HEADER.format(cls="volScalarField", obj="p") + """dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet        { type zeroGradient; }
    outlet       { type fixedValue; value uniform 0; }
    cylinder     { type zeroGradient; }
""" + bc_common + "}\n",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--re", type=float, default=40.0)
    ap.add_argument("--level", type=int, default=1, choices=[1, 2, 3])
    a = ap.parse_args()
    case = ROOT / "openfoam" / f"cyl_Re{a.re:g}_M{a.level}"
    for rel, text in files(a.re, a.level).items():
        p = case / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    print(case)


if __name__ == "__main__":
    main()
