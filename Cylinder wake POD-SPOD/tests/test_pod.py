"""POD checks on synthetic data with known answers."""
import numpy as np
import pytest

from podspod.pod import pod, reconstruct, reconstruction_error


def w_orthonormal_basis(n_dof, n, w, rng):
    """n random vectors made orthonormal in the W-inner product."""
    B = rng.standard_normal((n_dof, n))
    Q = np.zeros_like(B)
    for k in range(n):
        v = B[:, k].copy()
        for j in range(k):
            v -= (Q[:, j] @ (w * v)) * Q[:, j]
        Q[:, k] = v / np.sqrt(v @ (w * v))
    return Q


@pytest.fixture
def known_system():
    """Mean + 3 W-orthonormal modes with exactly uncorrelated coefficients."""
    rng = np.random.default_rng(0)
    n_dof, n_t = 300, 240
    w = rng.uniform(0.5, 2.0, n_dof)                 # non-uniform cell weights
    phi = w_orthonormal_basis(n_dof, 3, w, rng)
    lam = np.array([5.0, 2.0, 0.5])
    t = np.arange(n_t) / n_t                          # one full period
    # cosines at distinct integer frequencies: zero-mean, mutually orthogonal
    A = np.stack([np.sqrt(2 * lam[0]) * np.cos(2 * np.pi * 3 * t),
                  np.sqrt(2 * lam[1]) * np.sin(2 * np.pi * 5 * t),
                  np.sqrt(2 * lam[2]) * np.cos(2 * np.pi * 11 * t)], axis=1)
    mean = rng.standard_normal(n_dof)
    X = mean[:, None] + phi @ A.T
    return X, w, phi, lam, mean


@pytest.mark.parametrize("method", ["svd", "snapshots"])
def test_recovers_known_modes_and_energies(known_system, method):
    X, w, phi, lam, mean = known_system
    res = pod(X, weights=w, method=method)
    np.testing.assert_allclose(res["mean"], mean, atol=1e-12)
    np.testing.assert_allclose(res["eigenvalues"][:3], lam, rtol=1e-10)
    assert np.all(res["eigenvalues"][3:] < 1e-10 * lam[0])
    for k in range(3):   # modes equal up to sign
        overlap = abs(res["modes"][:, k] @ (w * phi[:, k]))
        assert overlap == pytest.approx(1.0, abs=1e-10)


def test_orthonormality_and_energy_sum():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 60)) @ rng.standard_normal((60, 80))
    w = rng.uniform(0.1, 3.0, 200)
    res = pod(X, weights=w)
    Phi, A, lam = res["modes"], res["coefficients"], res["eigenvalues"]
    r = 50
    np.testing.assert_allclose(Phi[:, :r].T @ (w[:, None] * Phi[:, :r]), np.eye(r), atol=1e-10)
    np.testing.assert_allclose(A[:, :r].T @ A[:, :r] / X.shape[1], np.diag(lam[:r]),
                               atol=1e-9 * lam[0])
    Xf = X - X.mean(axis=1, keepdims=True)
    mean_energy = np.mean(np.sum(w[:, None] * Xf ** 2, axis=0))
    assert lam.sum() == pytest.approx(mean_energy, rel=1e-12)
    assert res["total_energy"] == pytest.approx(mean_energy, rel=1e-12)
    # coefficients are projections of the snapshots on the modes
    np.testing.assert_allclose(A[:, :r], Xf.T @ (w[:, None] * Phi[:, :r]), atol=1e-9)


def test_svd_and_method_of_snapshots_agree():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((150, 40)) @ rng.standard_normal((40, 70))
    w = rng.uniform(0.2, 2.0, 150)
    a, b = pod(X, weights=w, method="svd"), pod(X, weights=w, method="snapshots")
    np.testing.assert_allclose(a["eigenvalues"][:30], b["eigenvalues"][:30], rtol=1e-9)
    for k in range(10):
        assert abs(a["modes"][:, k] @ (w * b["modes"][:, k])) == pytest.approx(1.0, abs=1e-8)


def test_reconstruction_error_matches_eigenvalues():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((120, 30)) @ rng.standard_normal((30, 50))
    w = rng.uniform(0.5, 1.5, 120)
    res = pod(X, weights=w)
    ranks = [1, 2, 5, 10, 20, 29]
    err = reconstruction_error(X, res, ranks, weights=w)
    cum = np.cumsum(res["eigenvalues"]) / res["total_energy"]
    expected = np.sqrt(np.clip(1 - cum[np.array(ranks) - 1], 0, None))
    np.testing.assert_allclose(err, expected, atol=1e-10)
    assert np.allclose(err, np.sort(err)[::-1])                   # non-increasing
    np.testing.assert_allclose(reconstruct(res, 30), X, atol=1e-9)  # full rank is exact


def test_travelling_wave_gives_equal_energy_mode_pair():
    """cos(kx - wt) is captured by two modes of equal energy, 90 deg out of phase."""
    nx, n_t = 256, 200
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, 1, n_t, endpoint=False)
    X = np.cos(3 * x[:, None] - 2 * np.pi * 4 * t[None, :])
    w = np.full(nx, 2 * np.pi / nx)                               # dx
    res = pod(X, weights=w)
    lam = res["eigenvalues"]
    assert lam[0] == pytest.approx(np.pi / 2, rel=1e-10)          # total = pi, split evenly
    assert lam[1] == pytest.approx(np.pi / 2, rel=1e-10)
    assert lam[2] < 1e-12
    a1, a2 = res["coefficients"][:, 0], res["coefficients"][:, 1]
    np.testing.assert_allclose(a1 ** 2 + a2 ** 2, np.pi, rtol=1e-9)  # circular phase portrait
