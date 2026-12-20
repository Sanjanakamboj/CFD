# Cylinder domain and mesh

The [Gmsh script](cylinder_mesh.py) places the inlet eight cylinder diameters upstream and the outlet 25 diameters downstream. A single layer of cells with empty front and back patches represents the two-dimensional flow in OpenFOAM.

<p align="center">
  <a href="mesh/mesh_preview.png"><img src="mesh/mesh_preview.png" width="760" alt="Full computational domain on the left and a close view of the triangular mesh near the cylinder and its wake on the right."></a>
  <br>
  <em>The mesh concentrates cells along the cylinder wall and in the wake, then coarsens towards the outer boundaries.</em>
</p>

[Mesh settings](mesh_builder.py) · [Resolution study](../../03_openfoam_study/mesh_independence/) · [Cylinder study](../../README.md)
