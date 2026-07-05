"""Single source of truth for parameters shared across the mesh generator,
case templates, and the main.py pipeline.
"""

CHORD = 1.0
U_INF = 1.0
DZ = 0.1  # pseudo-2D extrusion thickness

DOMAIN_MARGINS = dict(upstream=5.0, downstream=20.0, top=10.0, bottom=10.0)  # multiples of chord

Y_PLUS_TARGET = 1.0

AIRFOIL_DAT = "airfoils/NACA0012.dat"

CASES = {
    "NACA0012_Re1e6_AoA4": dict(Re=1.0e6, alpha_deg=4.0, turbulence="kOmegaSST"),
    # Post-stall (XFOIL polar: CLmax ~15deg) -> separated, bluff-body-like
    # flow that sheds periodically, unlike the attached AoA=4 case. Needs an
    # unsteady solver (pimpleFoam, not simpleFoam) since separated/stalled
    # flow won't converge steady.
    #
    # AoA=20 was tried first but crashed reproducibly (FPE at Time=3.4714,
    # identical to the decimal across BC variants) -- traced to the leading
    # edge: velocity peaked at 3.5x freestream and omega spiked to ~5e5 in a
    # paper-thin layer wrapping the LE, i.e. the mesh's LE curvature
    # resolution isn't tight enough for how severe the suction peak gets at
    # 20deg. AoA=17 is still clearly post-stall/separated (well past CLmax
    # ~15deg) but with a meaningfully less extreme LE suction peak, tried
    # here instead of investing in a mesh regeneration.
    "NACA0012_Re1e6_AoA17_unsteady": dict(Re=1.0e6, alpha_deg=17.0, turbulence="kOmegaSST",
                                          steady=False, dt=0.002, endTime=15),
}

MESH_SHARED_DIR = "mesh/output/mesh_shared"
CASES_DIR = "cases"
