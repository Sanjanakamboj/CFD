#!/usr/bin/env python
# coding: utf-8

# # Flow Past a Cylinder — Geometry & Mesh (gmsh)
# 
# Builds the classic external-flow-around-a-cylinder domain, meshes it with gmsh
# (Python API), and extrudes it to a single-cell-thick "pseudo-2D" mesh for OpenFOAM
# (front/back faces become `empty` patches).
# 
# Pipeline: **geometry → mesh → export → OpenFOAM case** (next case folder).
import gmsh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import os
import sys
sys.path.insert(0, os.getcwd())
from mesh_builder import build_mesh

MESH_DIR = "mesh"
os.makedirs(MESH_DIR, exist_ok=True)


# ## Parameters
# 
# Edit these to change the domain size, mesh resolution, or Reynolds-number scale (all lengths in multiples of `D`).
# Parameters (see mesh_builder.build_mesh for full defaults/definitions).
# Edit these to change domain size, mesh resolution, or Reynolds-number scale
# (all lengths in multiples of D). Geometry logic lives in mesh_builder.py so
# it is shared with 03_openfoam_study OpenFOAM conversion step.
D  = 1.0              # cylinder diameter
R  = D / 2


# ## Build geometry (gmsh built-in kernel)
# 
# Outer rectangle + circular hole (4 quarter-arcs), same idiom used for the earlier `.geo` draft.
gmsh.initialize()
geo_info = build_mesh(D=D, merge_boundary=False, model_name="cylinder")
surf = geo_info["surf"]
vol = geo_info["vol"]
xmin, xmax = geo_info["params"]["xmin"], geo_info["params"]["xmax"]
ymin, ymax = geo_info["params"]["ymin"], geo_info["params"]["ymax"]
dz = geo_info["params"]["dz"]


# ## Mesh size fields
# 
# Distance+Threshold refines near the cylinder wall; a Box field refines the near-wake for vortex shedding; `Min` combines them.
# Mesh size fields (Distance+Threshold near the cylinder wall, Box in the
# wake) are set up inside build_mesh() -- see mesh_builder.py for details.
print("Mesh size fields configured by build_mesh():")
print(f'  sizeWall = {geo_info["params"]["sizeWall"]:.4f}')
print(f'  sizeWake = {geo_info["params"]["sizeWake"]:.4f}')
print(f'  sizeFar  = {geo_info["params"]["sizeFar"]:.4f}')


# ## Extrude to pseudo-2D (single cell, for OpenFOAM `empty` patches)
# 
# `gmsh` extrusion of a surface returns, in order:
# `out[0]` = top surface (z=dz), `out[1]` = volume, then one lateral surface per
# boundary curve **in the order the curve loops were defined**: first the outer
# loop (`bottom, outlet, top, inlet`), then the cylinder loop (4 arcs).
# Extrusion to a single-cell-thick pseudo-2D mesh and physical group
# assignment (inlet/outlet/top/bottom/cylinder/frontAndBack/fluid) are
# also handled inside build_mesh() -- see mesh_builder.py.
print("Physical groups:", [gmsh.model.getPhysicalName(d, t) for d, t in gmsh.model.getPhysicalGroups()])


# ## Generate mesh & export
gmsh.model.mesh.generate(3)
mesh_path = os.path.join(MESH_DIR, "cylinder.msh")
gmsh.write(mesh_path)
print("wrote", mesh_path)


# ## Verify boundary patches
# 
# Sanity-check each physical group's bounding box against the expected geometry.
for dim, tag in gmsh.model.getPhysicalGroups():
    name = gmsh.model.getPhysicalName(dim, tag)
    ents = gmsh.model.getEntitiesForPhysicalGroup(dim, tag)
    xmin_, ymin_, zmin_ =  1e9,  1e9,  1e9
    xmax_, ymax_, zmax_ = -1e9, -1e9, -1e9
    for e in ents:
        bb = gmsh.model.getBoundingBox(dim, e)
        xmin_, ymin_, zmin_ = min(xmin_, bb[0]), min(ymin_, bb[1]), min(zmin_, bb[2])
        xmax_, ymax_, zmax_ = max(xmax_, bb[3]), max(ymax_, bb[4]), max(zmax_, bb[5])
    print(f"{name:15s} dim={dim} bbox x[{xmin_:.3f},{xmax_:.3f}] "
          f"y[{ymin_:.3f},{ymax_:.3f}] z[{zmin_:.3f},{zmax_:.3f}]")


# ## Mesh quality check
elem_types, elem_tags = gmsh.model.mesh.getElements(3)[:2]
quality = gmsh.model.mesh.getElementQualities(elem_tags[0])
q = np.array(quality)
print(f"3D elements: {len(q)}")
print(f"min quality: {q.min():.3f}  mean: {q.mean():.3f}")
print(f"elements below 0.1: {(q < 0.1).sum()}  below 0.3: {(q < 0.3).sum()}")


# ## Visualize mesh
node_tags, coords, _ = gmsh.model.mesh.getNodes()
coords = np.array(coords).reshape(-1, 3)
tag_to_idx = {t: i for i, t in enumerate(node_tags)}

elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2, surf)
tris = None
for et, ent in zip(elem_types, elem_node_tags):
    if et == 2:  # 3-node triangle
        tris = np.array(ent).reshape(-1, 3)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, xlim, ylim, title in [
    (axes[0], (xmin - 1, xmax + 1), (ymin - 1, ymax + 1), "Full domain"),
    (axes[1], (-2, 4), (-2.5, 2.5), "Near cylinder + wake"),
]:
    segs = []
    for tri in tris:
        pts = [coords[tag_to_idx[n]][:2] for n in tri]
        for i in range(3):
            segs.append([pts[i], pts[(i + 1) % 3]])
    ax.add_collection(LineCollection(segs, linewidths=0.3, colors="k"))
    ax.add_patch(plt.Circle((0, 0), R, color="red", fill=False, linewidth=1.5))
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.set_title(title)
plt.tight_layout()
plt.savefig(os.path.join(MESH_DIR, "mesh_preview.png"), dpi=140)
plt.show()
gmsh.finalize()

