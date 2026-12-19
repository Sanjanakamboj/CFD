"""Reader check on small hand-written OpenFOAM files (ASCII and binary)."""
import numpy as np

from podspod.foam_io import read_internal_field

HDR = ('FoamFile\n{{\n    version 2.0;\n    format {fmt};\n    arch "LSB;label=32;scalar=64";\n'
       '    class {cls};\n    object f;\n}}\ndimensions [0 1 -1 0 0 0 0];\n\n')


def test_ascii_vector_and_scalar(tmp_path):
    p = tmp_path / "U"
    p.write_text(HDR.format(fmt="ascii", cls="volVectorField")
                 + "internalField   nonuniform List<vector> \n3\n(\n(1 2 3)\n(4 5 6)\n(-1e-3 0 7.5)\n)\n;\n"
                 + "boundaryField { }\n")
    np.testing.assert_allclose(read_internal_field(p), [[1, 2, 3], [4, 5, 6], [-1e-3, 0, 7.5]])
    s = tmp_path / "p"
    s.write_text(HDR.format(fmt="ascii", cls="volScalarField")
                 + "internalField   nonuniform List<scalar> \n4\n(\n0.5\n-2\n3e2\n1\n)\n;\n")
    np.testing.assert_allclose(read_internal_field(s), [0.5, -2, 300, 1])


def test_binary_vector_and_uniform(tmp_path):
    data = np.arange(12, dtype="<f8").reshape(4, 3) * 0.25
    p = tmp_path / "U"
    p.write_bytes(HDR.format(fmt="binary", cls="volVectorField").encode()
                  + b"internalField   nonuniform List<vector> \n4\n(" + data.tobytes() + b")\n;\n")
    np.testing.assert_allclose(read_internal_field(p), data)
    u = tmp_path / "U0"
    u.write_text(HDR.format(fmt="ascii", cls="volVectorField") + "internalField   uniform (1 0 0);\n")
    np.testing.assert_allclose(read_internal_field(u, n_cells=2), [[1, 0, 0], [1, 0, 0]])
