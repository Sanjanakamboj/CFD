"""Mean-flow pipeline on synthetic scattered 'CFD-like' data built from an
analytic wake profile: profile extraction + smoothing must reproduce the
analytic-profile LNS results."""
import numpy as np

from lsr.lns import LNS
from lsr.meanflow import MeanField, lns_at_station, most_unstable_sinuous
from lsr.profiles import monkewitz_wake


def test_extracted_profile_reproduces_analytic_stability():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.uniform(-2, 15, 30000), rng.uniform(0, 10, 20000)])
    y = np.concatenate([rng.uniform(-10, 10, 30000), rng.uniform(-2.5, 2.5, 20000)])
    Lam, b, Ub = -0.8, 0.7, 1.0 / 1.8  # U_inf = Ub (1 - Lam) = 1
    U = Ub * monkewitz_wake(y / b, Lam)[0] + 1e-3 * rng.standard_normal(x.size)
    f = MeanField(x, y, U)
    l, g, Uc = lns_at_station(f, 3.0, 100.0, N=64, Y=8.0)
    Uex, Upex, _ = monkewitz_wake(g.y / b, Lam)
    assert np.max(np.abs(Uc - Ub * Uex)) < 5e-3
    lr = LNS(g, Ub * Uex, Ub * Upex / b, 100.0)
    al = np.array([0.8, 1.2])
    w1, w2 = most_unstable_sinuous(l, al), most_unstable_sinuous(lr, al)
    assert np.max(np.abs(w1 - w2)) < 5e-3


def _script04():
    import importlib.util
    import pathlib
    p = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "04_cylinder_mean_flow.py"
    spec = importlib.util.spec_from_file_location("s04", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_global_mode_saddle_from_synthetic_omega0_curve():
    """Complex-X saddle of a known omega_0(X) = w_g + c (X - X_s)^2 + d (X - X_s)^3,
    sampled at real stations, is recovered by the cubic/quartic fits; x_ca and
    the absolutely unstable stations come out right."""
    s04 = _script04()
    Xs, wg, c, d = 1.3 + 0.05j, 1.02 + 0.2j, 0.1 - 0.9j, 0.05 + 0.1j
    xs = np.array([0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])
    w = wg + c * (xs - Xs) ** 2 + d * (xs - Xs) ** 3
    rows = [{"x": float(x), "omega0": [v.real, v.imag], "St0": v.real / (2 * np.pi),
             "is_pinch": True} for x, v in zip(xs, w)]
    summ = s04.summarise(rows)
    for f in summ["global_mode_estimate"]["fits"]:
        assert abs(complex(*f["X_s"]) - Xs) < 1e-8
        assert abs(complex(*f["omega_g"]) - wg) < 1e-8
    i = np.where(w.imag > 0)[0]
    assert summ["absolutely_unstable_stations"] == xs[i].tolist()
    k = i[-1]  # x_ca by linear interpolation between stations k and k+1
    f_ = w.imag[k] / (w.imag[k] - w.imag[k + 1])
    assert abs(summ["x_ca"] - (xs[k] + f_ * (xs[k + 1] - xs[k]))) < 1e-12


def test_bubble_closure_on_synthetic_field():
    s04 = _script04()
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0.5, 8, 40000), rng.uniform(-3, 3, 40000)
    U = np.tanh(x - 1.9) * np.exp(-y ** 2) + (1 - np.exp(-y ** 2))  # centreline zero at 1.9
    xr = s04.bubble_closure(MeanField(x, y, U))
    assert abs(xr - 1.9) < 5e-3


def test_cylinder_mean_flow_seed_station_regression():
    """Opt-in: re-solve the seed station of results/cylinder_mean_flow.json
    from the DNS mean field (not part of this repository). Set
    LSR_CYLINDER_NPZ=/path/to/mean_field_Re100.npz to run (about 3 min)."""
    import json
    import os
    import pathlib

    import pytest
    npz = os.environ.get("LSR_CYLINDER_NPZ")
    if not npz:
        pytest.skip("set LSR_CYLINDER_NPZ to the Re = 100 mean-field .npz to run")
    s04 = _script04()
    res = json.loads((pathlib.Path(__file__).resolve().parents[1] / "results"
                      / "cylinder_mean_flow.json").read_text())
    ref = [r for r in res["stations"] if r["x"] == res["seed_station"]][0]
    d = np.load(npz)
    f = MeanField(d["x"], d["y"], d["Ux"])
    guess = (complex(*ref["alpha0"]) * (1 + 1e-3), complex(*ref["omega0"]) * (1 - 1e-3))
    gr = res["grid"]
    row, _, _ = s04.station(f, ref["x"], res["Re_D"], gr["N"], gr["Y"], guess, grid=gr["kind"], L=gr["L"])
    assert abs(complex(*row["omega0"]) - complex(*ref["omega0"])) < 1e-6
    assert row["is_pinch"]
