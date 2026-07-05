"""Parametrized OpenFOAM case writer for the NACA airfoil study.

Non-dimensional convention: chord=1, U_inf=1, Re set purely via nu = U*c/Re.
Angle of attack is applied via the inlet velocity DIRECTION, not by rotating
the mesh -- the same airfoil mesh (built once in ../mesh/build_mesh.ipynb)
is reused across any angle of attack. Force coefficients are reported in
wind axes (lift perpendicular to freestream, drag parallel to it), matching
XFOIL's CL/CD convention directly.
"""
import os
import sys
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "cfd_common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from foam_dict_helpers import write_dict as _write, foam_header
import config

CHORD = config.CHORD
U_INF = config.U_INF
DZ = config.DZ


CASES = config.CASES


def write_case(case_dir, Re, alpha_deg, turbulence="kOmegaSST",
               chord=CHORD, U_inf=U_INF, dz=DZ, endTime=3000,
               steady=True, dt=0.002):
    nu = U_inf * chord / Re
    alpha = math.radians(alpha_deg)
    Ux, Uy = U_inf * math.cos(alpha), U_inf * math.sin(alpha)
    # Wind-axes directions: drag along freestream, lift perpendicular to it.
    drag_dir = (math.cos(alpha), math.sin(alpha), 0.0)
    lift_dir = (-math.sin(alpha), math.cos(alpha), 0.0)

    # ---- constant/transportProperties ----
    _write(f"{case_dir}/constant/transportProperties",
           foam_header("dictionary", "transportProperties") + f"""
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {nu:.8g};
""")

    # ---- constant/turbulenceProperties ----
    _write(f"{case_dir}/constant/turbulenceProperties",
           foam_header("dictionary", "turbulenceProperties") + f"""
simulationType  RAS;

RAS
{{
    RASModel        {turbulence};
    turbulence      on;
    printCoeffs     on;
}}
""")

    # ---- 0/U ----
    # top/bottom use `freestream` (not `slip`): slip forces the wall-NORMAL
    # velocity component to zero, which is fine at zero incidence but at a
    # nonzero angle of attack it artificially kills the vertical velocity
    # component near those boundaries and drags the whole flow field back
    # toward horizontal well inside the domain -- confirmed directly in the
    # AoA=20 case (far-field U matched the 20deg freestream near the inlet,
    # but decayed to near-zero Uy approaching the top boundary). `freestream`
    # auto-switches between the freestream value (inflow) and zeroGradient
    # (outflow) based on local flux direction, correctly representing an
    # open/unbounded far-field at any angle.
    _write(f"{case_dir}/0/U",
           foam_header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({Ux:.6g} {Uy:.6g} 0);

boundaryField
{{
    inlet       {{ type fixedValue; value uniform ({Ux:.6g} {Uy:.6g} 0); }}
    outlet      {{ type zeroGradient; }}
    top         {{ type freestream; freestreamValue uniform ({Ux:.6g} {Uy:.6g} 0); }}
    bottom      {{ type freestream; freestreamValue uniform ({Ux:.6g} {Uy:.6g} 0); }}
    airfoil     {{ type noSlip; }}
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
    top         { type freestreamPressure; freestreamValue uniform 0; }
    bottom      { type freestreamPressure; freestreamValue uniform 0; }
    airfoil     { type zeroGradient; }
    frontAndBack { type empty; }
}
""")

    # ---- 0/k, 0/omega, 0/nut ----
    Iturb = 0.05
    k_val = 1.5 * (Iturb * U_inf) ** 2
    mixing_length = 0.1 * chord
    omega_val = k_val ** 0.5 / (0.09 ** 0.25 * mixing_length)

    # k/omega use `inletOutlet` rather than `freestream` on top/bottom:
    # `freestream` is intended for U/p (potential-flow-style far-field
    # representation); applying it directly to turbulence transport
    # quantities caused k and omega to blow up to ~1e100+ around Time~3.5 and
    # crash (confirmed by a direct run). `inletOutlet` is the standard,
    # well-tested OpenFOAM pattern for scalar transport quantities on a
    # far-field patch -- same flow-direction-based switching behavior, just
    # designed for this kind of field instead.
    _write(f"{case_dir}/0/k",
           foam_header("volScalarField", "k") + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_val:.6g};

boundaryField
{{
    inlet       {{ type fixedValue; value uniform {k_val:.6g}; }}
    outlet      {{ type zeroGradient; }}
    top         {{ type inletOutlet; inletValue uniform {k_val:.6g}; value uniform {k_val:.6g}; }}
    bottom      {{ type inletOutlet; inletValue uniform {k_val:.6g}; value uniform {k_val:.6g}; }}
    airfoil     {{ type kLowReWallFunction; value uniform {k_val:.6g}; }}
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
    top         {{ type inletOutlet; inletValue uniform {omega_val:.6g}; value uniform {omega_val:.6g}; }}
    bottom      {{ type inletOutlet; inletValue uniform {omega_val:.6g}; value uniform {omega_val:.6g}; }}
    airfoil     {{ type omegaWallFunction; value uniform {omega_val:.6g}; }}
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
    top         { type calculated; value uniform 0; }
    bottom      { type calculated; value uniform 0; }
    airfoil     { type nutLowReWallFunction; value uniform 0; }
    frontAndBack { type empty; }
}
""")

    # ---- system/controlDict ----
    Aref = chord * dz
    force_coeffs = f"""
functions
{{
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          1;
        liftDir         ({lift_dir[0]:.6g} {lift_dir[1]:.6g} {lift_dir[2]:.6g});
        dragDir         ({drag_dir[0]:.6g} {drag_dir[1]:.6g} {drag_dir[2]:.6g});
        CofR            (0.25 0 {dz/2:.4g});
        pitchAxis       (0 0 1);
        magUInf         {U_inf};
        lRef            {chord};
        Aref            {Aref:.6g};
    }}
}}
"""
    if steady:
        control_body = f"""
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {endTime};
deltaT          1;
writeControl    timeStep;
writeInterval   200;
purgeWrite      3;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
{force_coeffs}"""
    else:
        # A fixed dt diverged catastrophically on this mesh (Courant number
        # hit ~1e12 within 3 timesteps, floating point exception). Root cause
        # (confirmed by re-running with adjustTimeStep already on): the very
        # FIRST timestep still uses the requested `deltaT` verbatim --
        # adjustTimeStep only rescales *after* seeing a Courant number, so an
        # impulsive start (uniform U suddenly imposed at AoA=20 against a
        # y+~1 wall mesh) blows up before it ever gets a chance to react.
        # Fix: start from a tiny deltaT (Co << 1 on the very first step) and
        # let adjustTimeStep grow it from there, capped at maxDeltaT.
        initial_dt = min(dt, 1e-6)
        control_body = f"""
application     pimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {endTime};
deltaT          {initial_dt};
adjustTimeStep  yes;
maxCo           0.9;
maxDeltaT       {dt};
writeControl    runTime;
writeInterval   0.5;
purgeWrite      10;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;
{force_coeffs}"""
    _write(f"{case_dir}/system/controlDict", foam_header("dictionary", "controlDict") + control_body)

    # ---- system/fvSchemes ----
    ddt_block = "steadyState;" if steady else "Euler;"
    _write(f"{case_dir}/system/fvSchemes", foam_header("dictionary", "fvSchemes") + f"""
ddtSchemes
{{
    default         {ddt_block}
}}
""" + """
gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,k)      bounded Gauss limitedLinear 1;
    div(phi,omega)  bounded Gauss limitedLinear 1;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method          meshWave;
}
""")

    # ---- system/fvSolution ----
    if steady:
        fvsolution_body = """
solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-08;
        relTol          0.05;
        smoother        GaussSeidel;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-08;
        relTol          0.1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent      yes;
    residualControl
    {
        p               1e-5;
        U               1e-6;
        "(k|omega)"     1e-6;
    }
}

relaxationFactors
{
    equations
    {
        U               0.7;
        ".*"            0.7;
    }
}
"""
    else:
        # PIMPLE needs pFinal + a Final variant for U/k/omega (learned the
        # hard way in the cylinder project's Re=1000 case -- without these,
        # the solver errors with "Entry 'pFinal'/'UFinal' not found").
        fvsolution_body = """
solvers
{
    p
    {
        solver          GAMG;
        tolerance       1e-08;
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
        tolerance       1e-08;
        relTol          0.1;
    }
    "(U|k|omega)Final"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-08;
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
    _write(f"{case_dir}/system/fvSolution", foam_header("dictionary", "fvSolution") + fvsolution_body)


def write_all_cases(base_dir):
    for name, params in CASES.items():
        write_case(f"{base_dir}/{name}", **params)
        print(f"wrote {name}: Re={params['Re']:.3g}, alpha={params['alpha_deg']} deg")
