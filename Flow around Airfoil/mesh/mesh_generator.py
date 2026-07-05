"""Build the airfoil domain + boundary-layer mesh with gmsh.

Airfoil at zero geometric incidence (angle of attack applied via inlet
velocity direction in the OpenFOAM case, not by rotating this geometry --
see cases/case_templates.py). Single-cell-thick pseudo-2D extrusion, same
convention as the Flow-past-cylinder project's mesh_builder.py.

Exports with a SINGLE merged `allBoundary` physical surface group (plus the
`fluid` volume group) -- gmshToFoam in this OpenFOAM build crashes with a
nullptr dereference whenever more than one named physical surface group is
present (confirmed by isolated testing in the cylinder project). Named
patches (airfoil/inlet/outlet/top/bottom/frontAndBack) are recovered
afterward via topoSet + createPatch -- see solver/run_case.py.
"""
import sys
import os
import numpy as np
import gmsh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "geometry"))
from generate_airfoil import get_airfoil_coordinates
from create_domain import compute_domain


def estimate_boundary_layer_params(Re, chord=1.0, U_inf=1.0, y_plus=1.0,
                                    bl_thickness_multiple=3.0, growth_ratio=1.2):
    """First-layer height for a target y+ via a turbulent flat-plate
    skin-friction correlation (Schlichting): Cf = 0.058/Re^0.2.

    Returns dict with hwall_n (first layer height), ratio, thickness (total
    BL mesh extent), and an estimated layer count (informational -- gmsh
    derives the actual count from hwall_n/ratio/thickness itself).
    """
    Cf = 0.058 / Re ** 0.2
    tau_wall = 0.5 * U_inf ** 2 * Cf  # rho = 1 (non-dimensional)
    u_tau = np.sqrt(tau_wall)
    nu = U_inf * chord / Re
    hwall_n = y_plus * nu / u_tau

    delta = 0.37 * chord / Re ** 0.2  # turbulent BL thickness estimate
    thickness = bl_thickness_multiple * delta

    n_layers_est = np.log(1 + thickness * (growth_ratio - 1) / hwall_n) / np.log(growth_ratio)

    return dict(
        hwall_n=hwall_n, ratio=growth_ratio, thickness=thickness,
        n_layers_estimate=n_layers_est, Cf=Cf, u_tau=u_tau, delta=delta,
    )


def build_mesh(
    airfoil_path,
    Re,
    chord=1.0,
    U_inf=1.0,
    y_plus=1.0,
    upstream=5.0,
    downstream=20.0,
    top=10.0,
    bottom=10.0,
    dz=0.1,
    size_far=1.0,
    wake_x=(-1.0, 15.0),
    wake_y=(-1.5, 1.5),
    size_wake=0.1,
    model_name="airfoil",
    merge_boundary=False,
):
    """Build the airfoil domain + BL mesh in the currently-initialized gmsh
    model. wake_x/wake_y are given as multiples of chord relative to the
    airfoil's leading edge (x=0).
    """
    coords = get_airfoil_coordinates(airfoil_path) * chord
    domain = compute_domain(chord, upstream, downstream, top, bottom)

    gmsh.model.add(model_name)
    geo = gmsh.model.geo

    # --- outer domain rectangle ---
    p1 = geo.addPoint(domain["xmin"], domain["ymin"], 0, size_far)
    p2 = geo.addPoint(domain["xmax"], domain["ymin"], 0, size_far)
    p3 = geo.addPoint(domain["xmax"], domain["ymax"], 0, size_far)
    p4 = geo.addPoint(domain["xmin"], domain["ymax"], 0, size_far)
    l_bottom = geo.addLine(p1, p2)
    l_outlet = geo.addLine(p2, p3)
    l_top = geo.addLine(p3, p4)
    l_inlet = geo.addLine(p4, p1)
    outer_loop = geo.addCurveLoop([l_bottom, l_outlet, l_top, l_inlet])

    # --- airfoil spline (399 points, TE -> upper -> LE -> lower -> TE) ---
    bl_params = estimate_boundary_layer_params(Re, chord, U_inf, y_plus)
    # Tangential (along-surface) point spacing -- NOT the same quantity as
    # hwall_n (wall-normal first layer height, several orders of magnitude
    # smaller). Setting this too fine caused gmsh to choke on 1D curve
    # subdivision. chord/150 gives ample resolution without blowing up.
    size_wall = chord / 150

    # NACA 4-digit airfoils have a small but finite trailing-edge thickness
    # (first/last coordinate don't coincide) -- closed here with a short line.
    # That gap can be much smaller than size_wall (confirmed: ~0.0025c gap vs
    # ~0.0067c nominal spacing), which left gmsh meshing it as a single
    # degenerate element and produced a spurious Cp spike right at the TE,
    # likely disrupting the Kutta condition and suppressing lift.
    #
    # Two field-based fixes were tried and rejected: a per-point setSize
    # propagated too broadly (40x cell-count blowup, fine spacing bleeding
    # out to y=+-0.06 -- gmsh interpolates point sizes with no decay
    # control), and a Distance+Threshold field anchored at the TE point hung
    # gmsh.model.mesh.generate() indefinitely (conflicts with the
    # BoundaryLayer field's own algorithm, root cause not fully understood).
    # Simplest robust fix: since a straight line has zero curvature (so
    # Mesh.MeshSizeFromCurvature doesn't help here), just manually subdivide
    # the TE-closing segment into a few explicit fine points -- no fields
    # involved, so nothing for the mesher to fight with.
    te_gap = np.linalg.norm(np.array(coords[0]) - np.array(coords[-1]))
    size_te = te_gap / 4
    n_te_subdiv = 6
    te_mid_pts = [
        geo.addPoint(
            coords[-1][0] + (coords[0][0] - coords[-1][0]) * t,
            coords[-1][1] + (coords[0][1] - coords[-1][1]) * t,
            0, size_te,
        )
        for t in np.linspace(0, 1, n_te_subdiv + 2)[1:-1]
    ]

    airfoil_pts = [geo.addPoint(x, y, 0, size_wall) for x, y in coords]
    airfoil_spline = geo.addSpline(airfoil_pts)
    te_chain = [airfoil_pts[-1]] + te_mid_pts + [airfoil_pts[0]]
    te_close_segments = [geo.addLine(te_chain[i], te_chain[i + 1]) for i in range(len(te_chain) - 1)]
    airfoil_loop = geo.addCurveLoop([airfoil_spline] + te_close_segments)

    surf = geo.addPlaneSurface([outer_loop, airfoil_loop])
    geo.synchronize()

    # --- boundary layer field (y+-targeted inflation around the airfoil) ---
    bl = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl, "CurvesList", [airfoil_spline] + te_close_segments)
    gmsh.model.mesh.field.setNumber(bl, "hwall_n", bl_params["hwall_n"])
    gmsh.model.mesh.field.setNumber(bl, "ratio", bl_params["ratio"])
    gmsh.model.mesh.field.setNumber(bl, "thickness", bl_params["thickness"])
    gmsh.model.mesh.field.setNumber(bl, "Quads", 1)
    gmsh.model.mesh.field.setAsBoundaryLayer(bl)

    # --- wake refinement box (downstream of the airfoil) ---
    wake_field = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(wake_field, "VIn", size_wake)
    gmsh.model.mesh.field.setNumber(wake_field, "VOut", size_far)
    gmsh.model.mesh.field.setNumber(wake_field, "XMin", wake_x[0] * chord)
    gmsh.model.mesh.field.setNumber(wake_field, "XMax", wake_x[1] * chord)
    gmsh.model.mesh.field.setNumber(wake_field, "YMin", wake_y[0] * chord)
    gmsh.model.mesh.field.setNumber(wake_field, "YMax", wake_y[1] * chord)
    gmsh.model.mesh.field.setNumber(wake_field, "Thickness", 2 * chord)
    gmsh.model.mesh.field.setAsBackgroundMesh(wake_field)

    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    # The airfoil's leading-edge radius (~1.1% chord for a 12%-thick NACA
    # section) is much tighter than size_wall alone would resolve -- without
    # this, the LE region gets under-resolved (confirmed: the resulting case
    # under-predicted Cl by ~2x vs XFOIL). Curvature-adaptive sizing forces
    # extra refinement whenever local curvature demands it, independent of
    # the coarser nominal point spacing.
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 60)

    # --- extrude to single-cell-thick pseudo-2D mesh ---
    out = geo.extrude([(2, surf)], 0, 0, dz, numElements=[1], recombine=True)
    geo.synchronize()

    surf_top = out[0][1]
    vol = out[1][1]
    surf_bottom = out[2][1]
    surf_outlet = out[3][1]
    surf_topB = out[4][1]
    surf_inlet = out[5][1]
    # out[6:] = one lateral surface per curve in the airfoil loop, in order
    # (spline + however many TE-closing segments were used)
    n_airfoil_curves = 1 + len(te_close_segments)
    surf_airfoil = [out[6 + i][1] for i in range(n_airfoil_curves)]

    if merge_boundary:
        all_boundary = [surf_bottom, surf_outlet, surf_topB, surf_inlet] + surf_airfoil + [surf, surf_top]
        gmsh.model.addPhysicalGroup(2, all_boundary, name="allBoundary")
    else:
        gmsh.model.addPhysicalGroup(2, [surf_bottom], name="bottom")
        gmsh.model.addPhysicalGroup(2, [surf_outlet], name="outlet")
        gmsh.model.addPhysicalGroup(2, [surf_topB], name="top")
        gmsh.model.addPhysicalGroup(2, [surf_inlet], name="inlet")
        gmsh.model.addPhysicalGroup(2, surf_airfoil, name="airfoil")
        gmsh.model.addPhysicalGroup(2, [surf, surf_top], name="frontAndBack")
    gmsh.model.addPhysicalGroup(3, [vol], name="fluid")

    return dict(
        surf=surf, surf_top=surf_top, vol=vol,
        bl_params=bl_params,
        domain=domain,
        params=dict(chord=chord, dz=dz, size_far=size_far, size_wall=size_wall,
                    size_wake=size_wake, **domain),
    )
