"""Reference solutions: Burgers (two independent methods agree) and the OpenFOAM extraction."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pinnflow.burgers_ref import NU, cole_hopf, cole_hopf_grid, spectral  # noqa: E402
from pinnflow.cylinder import R, collocation, load_reference, pressure_drag, sample_velocity  # noqa: E402
from pinnflow.foam_io import read_internal_field  # noqa: E402


def test_cole_hopf_initial_condition_and_boundaries():
    x = np.linspace(-1, 1, 101)
    assert np.abs(cole_hopf(x, 1e-6) + np.sin(np.pi * x)).max() < 1e-3
    u = cole_hopf_grid(np.array([-1.0, 1.0]), [0.25, 0.5, 0.99])
    assert np.abs(u).max() < 1e-12


def test_cole_hopf_matches_spectral_solver():
    x = np.linspace(-1, 1, 64)
    t = np.array([0.0, 0.3, 0.6, 0.99])
    ch = cole_hopf_grid(x, t)
    sp = spectral(x, t, n=2048, dt=2e-4)
    assert np.abs(ch - sp).max() < 1e-5  # a full-resolution run (n=8192) agrees to 2.4e-11


def test_cole_hopf_quadrature_converged():
    x = np.linspace(-1, 1, 64)
    a = cole_hopf(x, 0.99)
    b = cole_hopf(x, 0.99, n_z=32001, z_max=20.0)
    assert np.abs(a - b).max() < 1e-12


def test_foam_reader(tmp_path):
    s = tmp_path / "p"
    s.write_text("FoamFile{}\ninternalField   nonuniform List<scalar> \n3\n(\n1.5\n-2\n3e-1\n)\n;\nboundaryField{}\n")
    np.testing.assert_allclose(read_internal_field(s), [1.5, -2.0, 0.3])
    v = tmp_path / "U"
    v.write_text("internalField   nonuniform List<vector> \n2\n(\n(1 0 0)\n(0.5 -1e-2 0)\n)\n;\n")
    np.testing.assert_allclose(read_internal_field(v), [[1, 0, 0], [0.5, -0.01, 0]])
    w = tmp_path / "W"
    w.write_text("internalField   uniform (1 0 0);\n")
    np.testing.assert_allclose(read_internal_field(w), [[1, 0, 0]])


def test_pressure_drag_of_potential_flow_is_zero_and_constant_invariant():
    th = np.linspace(-np.pi, np.pi, 400, endpoint=False)
    x, y = R * np.cos(th), R * np.sin(th)
    cp = 1 - 4 * np.sin(th) ** 2  # inviscid flow: symmetric fore/aft, d'Alembert
    assert abs(pressure_drag(x, y, cp / 2)) < 1e-10
    p = 0.3 * np.cos(th)  # p = 0.3 cos(theta) -> Cd_p = -0.3*pi*R/0.5 = -0.3*pi
    assert abs(pressure_drag(x, y, p) + 0.3 * np.pi) < 1e-6
    assert abs(pressure_drag(x, y, p + 5.0) - pressure_drag(x, y, p)) < 1e-10


def test_collocation_outside_cylinder():
    rng = np.random.default_rng(0)
    xc, xw = collocation(2000, 500, 64, rng)
    assert np.all(np.hypot(xc[:, 0], xc[:, 1]) >= R)
    np.testing.assert_allclose(np.hypot(xw[:, 0], xw[:, 1]), R)


REF = ROOT / "data" / "cyl_Re40_M3.npz"


@pytest.mark.skipif(not REF.exists(), reason="OpenFOAM reference not extracted")
def test_openfoam_reference_sanity():
    ref = load_reference(REF)
    assert abs(ref.nu - 1 / 40) < 1e-12
    assert ref.x.size > 10000
    rng = np.random.default_rng(1)
    xy, noisy, clean, idx = sample_velocity(ref, 500, 0.0, rng)
    np.testing.assert_array_equal(noisy, clean)  # zero noise -> exact reference values
    assert len(np.unique(idx)) == 500  # sampled without replacement
    assert np.all(np.hypot(xy[:, 0], xy[:, 1]) > R)
    # the pressure part of the drag must be positive and below the total Cd (about 1.57)
    cdp = pressure_drag(ref.wall_x, ref.wall_y, ref.wall_p)
    assert 0.8 < cdp < 1.3
