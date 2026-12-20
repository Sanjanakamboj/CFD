"""Same seed -> identical training on CPU (short runs of the real scripts)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PINN_THREADS": "1"}


def _run(args, out):
    subprocess.run([sys.executable, *args, "--out", str(out)], check=True, cwd=ROOT, env=ENV,
                   capture_output=True, text=True)


def test_burgers_same_seed_same_result(tmp_path):
    args = ["scripts/burgers_pinn.py", "--seed", "3", "--adam", "30", "--lbfgs", "20", "--n-f", "500",
            "--log-every", "10"]
    _run(args, tmp_path / "a")
    _run(args, tmp_path / "b")
    a = np.load(tmp_path / "a" / "burgers_seed3_pred.npy")
    b = np.load(tmp_path / "b" / "burgers_seed3_pred.npy")
    np.testing.assert_array_equal(a, b)
    ja = json.loads((tmp_path / "a" / "burgers_seed3.json").read_text())
    jb = json.loads((tmp_path / "b" / "burgers_seed3.json").read_text())
    assert ja["rel_l2_u"] == jb["rel_l2_u"]


def test_burgers_different_seed_differs(tmp_path):
    base = ["scripts/burgers_pinn.py", "--adam", "30", "--lbfgs", "0", "--n-f", "500", "--log-every", "10"]
    _run(base + ["--seed", "3"], tmp_path)
    _run(base + ["--seed", "4"], tmp_path)
    a = np.load(tmp_path / "burgers_seed3_pred.npy")
    b = np.load(tmp_path / "burgers_seed4_pred.npy")
    assert np.abs(a - b).max() > 1e-3


@pytest.mark.skipif(not (ROOT / "data" / "cyl_Re40_M3.npz").exists(), reason="OpenFOAM reference not extracted")
def test_cylinder_same_seed_same_result(tmp_path):
    args = ["scripts/cylinder_pinn.py", "--device", "cpu", "--seed", "5", "--n-data", "200", "--adam", "20",
            "--lbfgs", "0", "--n-colloc", "300", "--n-annulus", "100", "--n-wall", "32", "--width", "16",
            "--depth", "3", "--log-every", "10", "--tag", "repro"]
    _run(args, tmp_path / "a")
    _run(args, tmp_path / "b")
    ja = json.loads((tmp_path / "a" / "repro.json").read_text())
    jb = json.loads((tmp_path / "b" / "repro.json").read_text())
    for k in ("rel_l2_u", "rel_l2_v", "rel_l2_p", "final_loss_pde"):
        assert ja[k] == jb[k]
