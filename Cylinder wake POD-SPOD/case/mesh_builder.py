"""Shared geometry/mesh builder for the flow-past-cylinder domain.

Copied unchanged (apart from this docstring) from the author's earlier study:
github.com/Sanjanakamboj/CFD, "Flow past cylinder/01_cfd_fundamentals/
04_domain_and_mesh/mesh_builder.py". The default arguments give the "medium"
mesh of that study (45,484 cells).

merge_boundary=True exports every boundary face in one `allBoundary` group;
the patches are split afterwards with topoSet + createPatch (see
case/openfoam_case.py), which works around a gmshToFoam crash with several named
physical groups in OpenFOAM v2512.
"""
import gmsh


def build_mesh(
    D=1.0,
    xUp=8.0,
    xDown=25.0,
    yHalf=10.0,
    dz=0.1,
    sizeFar=None,
    sizeWall=None,
    sizeWake=None,
    wakeXMin=None,
    wakeXMax=None,
    wakeYMin=None,
    wakeYMax=None,
    merge_boundary=False,
    model_name="cylinder",
):
    """Build the flow-past-cylinder domain in the currently-initialized gmsh model.

    All lengths are given in multiples of D unless already absolute (dz).
    Returns a dict of useful tags: surf (z=0 cap), surf_top (z=dz cap), vol,
    and the individual lateral surface tags (bottom/outlet/top/inlet/cylinder).
    """
    R = D / 2
    sizeFar = D if sizeFar is None else sizeFar
    sizeWall = D / 40 if sizeWall is None else sizeWall
    sizeWake = D / 12 if sizeWake is None else sizeWake
    wakeXMin = -2 * D if wakeXMin is None else wakeXMin
    wakeXMax = 15 * D if wakeXMax is None else wakeXMax
    wakeYMin = -2.5 * D if wakeYMin is None else wakeYMin
    wakeYMax = 2.5 * D if wakeYMax is None else wakeYMax

    xmin, xmax = -xUp * D, xDown * D
    ymin, ymax = -yHalf * D, yHalf * D

    gmsh.model.add(model_name)
    geo = gmsh.model.geo

    p1 = geo.addPoint(xmin, ymin, 0, sizeFar)
    p2 = geo.addPoint(xmax, ymin, 0, sizeFar)
    p3 = geo.addPoint(xmax, ymax, 0, sizeFar)
    p4 = geo.addPoint(xmin, ymax, 0, sizeFar)

    l_bottom = geo.addLine(p1, p2)
    l_outlet = geo.addLine(p2, p3)
    l_top = geo.addLine(p3, p4)
    l_inlet = geo.addLine(p4, p1)
    outer_loop = geo.addCurveLoop([l_bottom, l_outlet, l_top, l_inlet])

    pc = geo.addPoint(0, 0, 0, sizeWall)
    pe = geo.addPoint(R, 0, 0, sizeWall)
    pn = geo.addPoint(0, R, 0, sizeWall)
    pw = geo.addPoint(-R, 0, 0, sizeWall)
    ps = geo.addPoint(0, -R, 0, sizeWall)

    arc1 = geo.addCircleArc(pe, pc, pn)
    arc2 = geo.addCircleArc(pn, pc, pw)
    arc3 = geo.addCircleArc(pw, pc, ps)
    arc4 = geo.addCircleArc(ps, pc, pe)
    cyl_loop = geo.addCurveLoop([arc1, arc2, arc3, arc4])

    surf = geo.addPlaneSurface([outer_loop, cyl_loop])
    geo.synchronize()

    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", [arc1, arc2, arc3, arc4])
    gmsh.model.mesh.field.setNumber(1, "Sampling", 200)

    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", sizeWall)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", sizeFar)
    gmsh.model.mesh.field.setNumber(2, "DistMin", 0.5 * D)
    gmsh.model.mesh.field.setNumber(2, "DistMax", 6 * D)

    gmsh.model.mesh.field.add("Box", 3)
    gmsh.model.mesh.field.setNumber(3, "VIn", sizeWake)
    gmsh.model.mesh.field.setNumber(3, "VOut", sizeFar)
    gmsh.model.mesh.field.setNumber(3, "XMin", wakeXMin)
    gmsh.model.mesh.field.setNumber(3, "XMax", wakeXMax)
    gmsh.model.mesh.field.setNumber(3, "YMin", wakeYMin)
    gmsh.model.mesh.field.setNumber(3, "YMax", wakeYMax)
    gmsh.model.mesh.field.setNumber(3, "Thickness", 4 * D)

    gmsh.model.mesh.field.add("Min", 4)
    gmsh.model.mesh.field.setNumbers(4, "FieldsList", [2, 3])
    gmsh.model.mesh.field.setAsBackgroundMesh(4)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay

    out = geo.extrude([(2, surf)], 0, 0, dz, numElements=[1], recombine=True)
    geo.synchronize()

    surf_top = out[0][1]
    vol = out[1][1]
    surf_bottom = out[2][1]
    surf_outlet = out[3][1]
    surf_topB = out[4][1]
    surf_inlet = out[5][1]
    surf_cyl = [out[6][1], out[7][1], out[8][1], out[9][1]]

    if merge_boundary:
        all_boundary = [surf_bottom, surf_outlet, surf_topB, surf_inlet] + surf_cyl + [surf, surf_top]
        gmsh.model.addPhysicalGroup(2, all_boundary, name="allBoundary")
    else:
        gmsh.model.addPhysicalGroup(2, [surf_bottom], name="bottom")
        gmsh.model.addPhysicalGroup(2, [surf_outlet], name="outlet")
        gmsh.model.addPhysicalGroup(2, [surf_topB], name="top")
        gmsh.model.addPhysicalGroup(2, [surf_inlet], name="inlet")
        gmsh.model.addPhysicalGroup(2, surf_cyl, name="cylinder")
        gmsh.model.addPhysicalGroup(2, [surf, surf_top], name="frontAndBack")
    gmsh.model.addPhysicalGroup(3, [vol], name="fluid")

    return dict(
        surf=surf, surf_top=surf_top, vol=vol,
        surf_bottom=surf_bottom, surf_outlet=surf_outlet,
        surf_topB=surf_topB, surf_inlet=surf_inlet, surf_cyl=surf_cyl,
        params=dict(D=D, R=R, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, dz=dz,
                    sizeFar=sizeFar, sizeWall=sizeWall, sizeWake=sizeWake),
    )
