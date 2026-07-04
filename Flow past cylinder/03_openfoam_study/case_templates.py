"""Parametrized OpenFOAM case writer for the flow-past-cylinder Re sweep.

Every case shares the same mesh (converted once from the Module 1 gmsh mesh)
and non-dimensional convention: D=1, U_inf=1, Re set purely via nu = U*D/Re.
Only the solver, transport/turbulence properties, schemes, and control
parameters change between cases.
"""
import os

D = 1.0
U_INF = 1.0
DZ = 0.1  # extrusion thickness, must match mesh_builder.build_mesh default


def _write(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content.strip() + "\n")


def foam_header(cls, obj):
    return (
        "FoamFile\n{\n    version 2.0;\n    format ascii;\n"
        f"    class {cls};\n    object {obj};\n}}\n"
    )


CASES = {
    "Re10_simpleFoam": dict(Re=10, solver="simpleFoam", steady=True, turbulence="laminar"),
    "Re40_simpleFoam": dict(Re=40, solver="simpleFoam", steady=True, turbulence="laminar"),
    "Re100_icoFoam": dict(Re=100, solver="icoFoam", steady=False, turbulence="laminar",
                           dt=0.005, endTime=80),
    "Re200_icoFoam": dict(Re=200, solver="icoFoam", steady=False, turbulence="laminar",
                           dt=0.005, endTime=80),
    "Re1000_pimpleFoam_kOmegaSST": dict(Re=1000, solver="pimpleFoam", steady=False,
                                         turbulence="kOmegaSST", dt=0.005, endTime=80),
}


def write_case(case_dir, Re, solver, steady, turbulence,
               dt=None, endTime=None, D=D, U_inf=U_INF, dz=DZ):
    nu = U_inf * D / Re

    # ---- constant/transportProperties ----
    _write(f"{case_dir}/constant/transportProperties",
           foam_header("dictionary", "transportProperties") + f"""
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {nu:.8g};
""")

    # ---- constant/turbulenceProperties ----
    sim_type = "laminar" if turbulence == "laminar" else "RAS"
    ras_block = "" if turbulence == "laminar" else f"""
RAS
{{
    RASModel        {turbulence};
    turbulence      on;
    printCoeffs     on;
}}
"""
    _write(f"{case_dir}/constant/turbulenceProperties",
           foam_header("dictionary", "turbulenceProperties") + f"""
simulationType  {sim_type};
{ras_block}""")

    # ---- 0/U ----
    _write(f"{case_dir}/0/U",
           foam_header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({U_inf} 0 0);

boundaryField
{{
    inlet       {{ type fixedValue; value uniform ({U_inf} 0 0); }}
    outlet      {{ type zeroGradient; }}
    top         {{ type slip; }}
    bottom      {{ type slip; }}
    cylinder    {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
""")

    # ---- 0/p ----
    _write(f"{case_dir}/0/p",
           foam_header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet       { type zeroGradient; }
    outlet      { type fixedValue; value uniform 0; }
    top         { type slip; }
    bottom      { type slip; }
    cylinder    { type zeroGradient; }
    frontAndBack { type empty; }
}
""")

    # ---- 0/k, 0/omega (turbulent cases only) ----
    if turbulence != "laminar":
        Iturb = 0.05
        k_val = 1.5 * (Iturb * U_inf) ** 2
        omega_val = k_val ** 0.5 / (0.09 ** 0.25 * 0.1 * D)  # ~ based on mixing length 0.1D
        _write(f"{case_dir}/0/k",
               foam_header("volScalarField", "k") + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_val:.6g};

boundaryField
{{
    inlet       {{ type fixedValue; value uniform {k_val:.6g}; }}
    outlet      {{ type zeroGradient; }}
    top         {{ type slip; }}
    bottom      {{ type slip; }}
    cylinder    {{ type kqRWallFunction; value uniform {k_val:.6g}; }}
    frontAndBack {{ type empty; }}
}}
""")
        _write(f"{case_dir}/0/omega",
               foam_header("volScalarField", "omega") + f"""
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {omega_val:.6g};

boundaryField
{{
    inlet       {{ type fixedValue; value uniform {omega_val:.6g}; }}
    outlet      {{ type zeroGradient; }}
    top         {{ type slip; }}
    bottom      {{ type slip; }}
    cylinder    {{ type omegaWallFunction; value uniform {omega_val:.6g}; }}
    frontAndBack {{ type empty; }}
}}
""")
        _write(f"{case_dir}/0/nut",
               foam_header("volScalarField", "nut") + """
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet       { type calculated; value uniform 0; }
    outlet      { type calculated; value uniform 0; }
    top         { type slip; }
    bottom      { type slip; }
    cylinder    { type nutkWallFunction; value uniform 0; }
    frontAndBack { type empty; }
}
""")

    # ---- system/controlDict ----
    Aref = D * dz
    force_coeffs = f"""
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
        CofR            (0 0 {dz/2:.4g});
        pitchAxis       (0 0 1);
        magUInf         {U_inf};
        lRef            {D};
        Aref            {Aref:.6g};
    }}
}}
"""
    if steady:
        cd = f"""
application     {solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         1000;
deltaT          1;
writeControl    timeStep;
writeInterval   100;
purgeWrite      3;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
{force_coeffs}"""
    else:
        cd = f"""
application     {solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {endTime};
deltaT          {dt};
writeControl    runTime;
writeInterval   2;
purgeWrite      10;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
{force_coeffs}"""
    _write(f"{case_dir}/system/controlDict", foam_header("dictionary", "controlDict") + cd)

    # ---- system/fvSchemes ----
    ddt = "steadyState" if steady else "Euler"
    div_scheme = "bounded Gauss linearUpwind grad(U)" if steady else "Gauss linearUpwind grad(U)"
    turb_scheme_lines = ""
    if turbulence != "laminar":
        turb_scheme_lines = (
            "    div(phi,k)      bounded Gauss limitedLinear 1;\n"
            "    div(phi,omega)  bounded Gauss limitedLinear 1;\n"
        )
    _write(f"{case_dir}/system/fvSchemes", foam_header("dictionary", "fvSchemes") + f"""
ddtSchemes
{{
    default         {ddt};
}}

gradSchemes
{{
    default         Gauss linear;
}}

divSchemes
{{
    default         none;
    div(phi,U)      {div_scheme};
{turb_scheme_lines}    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}

laplacianSchemes
{{
    default         Gauss linear corrected;
}}

interpolationSchemes
{{
    default         linear;
}}

snGradSchemes
{{
    default         corrected;
}}

wallDist
{{
    method          meshWave;
}}
""")

    # ---- system/fvSolution ----
    if steady:
        fvsol = """
solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-06;
        relTol          0.1;
        smoother        GaussSeidel;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-06;
        relTol          0.1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent      yes;
    residualControl
    {
        p               1e-4;
        U               1e-5;
        "(k|omega)"     1e-5;
    }
}

relaxationFactors
{
    equations
    {
        U               0.9;
        ".*"            0.9;
    }
}
"""
    elif solver == "icoFoam":
        fvsol = """
solvers
{
    p
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-06;
        relTol          0;
    }
    pFinal
    {
        $p;
    }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-06;
        relTol          0;
    }
}

PISO
{
    nCorrectors     2;
    nNonOrthogonalCorrectors 1;
}
"""
    else:  # pimpleFoam
        fvsol = """
solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-06;
        relTol          0.05;
        smoother        GaussSeidel;
    }
    pFinal
    {
        $p;
        relTol          0;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-06;
        relTol          0.1;
    }
    "(U|k|omega)Final"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-06;
        relTol          0;
    }
}

PIMPLE
{
    nOuterCorrectors 3;
    nCorrectors     1;
    nNonOrthogonalCorrectors 1;
}

relaxationFactors
{
    equations
    {
        ".*"            0.9;
    }
}
"""
    _write(f"{case_dir}/system/fvSolution", foam_header("dictionary", "fvSolution") + fvsol)


def write_all_cases(base_dir):
    for name, params in CASES.items():
        write_case(f"{base_dir}/{name}", **params)
        print(f"wrote {name}: Re={params['Re']}, solver={params['solver']}")
