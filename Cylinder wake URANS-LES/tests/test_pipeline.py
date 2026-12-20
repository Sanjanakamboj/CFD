"""Unit tests for the mesh generator and the post-processing helpers.
Run: python3 -m pytest tests -q   (no OpenFOAM needed)"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "case"))

import make_case  # noqa: E402
from analyse_fields import span_average  # noqa: E402
from analyse_forces import strouhal  # noqa: E402
from foamio import read_field  # noqa: E402


@pytest.mark.parametrize("L,ds,de", [(0.1, 0.002, 0.016), (1.4, 0.016, 0.065), (8.586, 1.0, 0.065)])
def test_geometric_segment_matches_length(L, ds, de):
    n, e = make_case.seg_cells(L, ds, de)
    q = e ** (1.0 / (n - 1))
    total = ds * (q ** n - 1) / (q - 1)
    assert abs(total - L) / L < 0.12          # rounding n changes the sum slightly
    assert e == pytest.approx(de / ds)


def test_mesh_counts_and_patches():
    bmd, info = make_case.block_mesh_dict(make_case.MeshSpec(nz=48), two_d=False)
    assert info["cells_2d"] == 26194
    assert info["cells"] == 26194 * 48
    assert info["ntheta"] == 192
    assert info["dz"] == pytest.approx(math.pi / 48)
    # every boundary patch received faces; front/back pair cover all 12 blocks
    assert all(v > 0 for v in info["n_faces"].values())
    assert info["n_faces"]["front"] == info["n_faces"]["back"] == 12
    assert "neighbourPatch back;" in bmd


def test_two_d_mesh_uses_empty_sides():
    bmd, info = make_case.block_mesh_dict(make_case.MeshSpec(nz=1), two_d=True)
    assert info["cells"] == 26194
    assert bmd.count("type empty;") == 2


def _write_field(path, binary):
    n = 4
    vals = np.arange(3 * n, dtype=float).reshape(n, 3) + 0.5
    hdr = ("FoamFile\n{\n    version 2.0;\n    format %s;\n    class volVectorField;\n    object U;\n}\n"
           "dimensions [0 1 -1 0 0 0 0];\n\n" % ("binary" if binary else "ascii"))
    with open(path, "wb") as fh:
        fh.write(hdr.encode())
        fh.write(b"internalField   nonuniform List<vector> \n4\n(")
        if binary:
            fh.write(vals.astype("<f8").tobytes())
        else:
            fh.write(("\n" + "\n".join("(%g %g %g)" % tuple(v) for v in vals) + "\n").encode())
        fh.write(b")\n;\n\nboundaryField\n{\n    cylinder\n    {\n        type noSlip;\n    }\n"
                 b"    inlet\n    {\n        type fixedValue;\n        value uniform (1 0 0);\n    }\n"
                 b"    outlet\n    {\n        type calculated;\n        value nonuniform List<vector> \n1\n(")
        if binary:
            fh.write(np.array([[7.0, 8.0, 9.0]]).astype("<f8").tobytes())
        else:
            fh.write(b"\n(7 8 9)\n")
        fh.write(b")\n;\n    }\n    front\n    {\n        type cyclic;\n    }\n}\n")
    return vals


@pytest.mark.parametrize("binary", [False, True])
def test_read_field_ascii_and_binary(tmp_path, binary):
    vals = _write_field(tmp_path / "U", binary)
    f = read_field(str(tmp_path / "U"))
    np.testing.assert_allclose(f["internal"], vals)
    np.testing.assert_allclose(f["patches"]["inlet"], [1, 0, 0])
    np.testing.assert_allclose(f["patches"]["outlet"], [[7, 8, 9]])
    assert f["patches"]["cylinder"] is None and f["patches"]["front"] is None


def test_strouhal_of_known_sine():
    t = np.cumsum(np.full(20000, 0.005))          # 100 time units
    cl = 0.8 * np.sin(2 * np.pi * 0.215 * t) + 0.05 * np.sin(2 * np.pi * 0.645 * t)
    f_peak, st_zc, nper, _, _ = strouhal(t, cl)
    assert f_peak == pytest.approx(0.215, abs=2e-3)
    assert st_zc == pytest.approx(0.215, abs=1e-3)
    assert nper >= 20


def test_span_average_groups_identical_xy():
    xy = np.array([[0, 0], [0, 0], [1, 0], [1, 0], [1, 0]], float)
    u = np.array([1.0, 3.0, 2.0, 4.0, 6.0])
    uniq, cnt, (avg,) = span_average(xy, u)
    assert list(cnt) == [2, 3]
    np.testing.assert_allclose(avg, [2.0, 4.0])


def test_span_average_merges_roundoff_across_rounding_boundary():
    # the same column with centres differing by 2e-7 either side of a
    # rounding boundary must stay one group; a cell 1e-3 away must not join it
    x0 = 0.12345650
    xy = np.array([[x0 - 2e-7, 0.5], [x0 + 2e-7, 0.5], [x0, 0.5], [x0 + 1e-3, 0.5]])
    u = np.array([1.0, 2.0, 3.0, 10.0])
    uniq, cnt, (avg,) = span_average(xy, u)
    assert sorted(cnt) == [1, 3]
    np.testing.assert_allclose(sorted(avg), [2.0, 10.0])
