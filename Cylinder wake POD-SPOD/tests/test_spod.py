"""SPOD checks: an independent Welch reference (scipy) and synthetic waves."""
import numpy as np
import pytest
from scipy.signal import welch

from podspod.spod import spod, nearest_freq_index


def ar1_noise(rng, shape, phi=0.8):
    """Red noise along the last axis: x[n] = phi x[n-1] + e[n]."""
    e = rng.standard_normal(shape)
    x = np.zeros(shape)
    for n in range(1, shape[-1]):
        x[..., n] = phi * x[..., n - 1] + e[..., n]
    return x


def test_single_dof_equals_scipy_welch():
    rng = np.random.default_rng(10)
    dt, n_t, n_fft = 0.05, 3000, 256
    t = np.arange(n_t) * dt
    x = ar1_noise(rng, (n_t,)) + 2.0 * np.sin(2 * np.pi * 1.3 * t) + 4.0
    res = spod(x[None, :], dt, n_fft, n_overlap=128)
    f_ref, P_ref = welch(x - x.mean(), fs=1 / dt, window="hann", nperseg=n_fft,
                         noverlap=128, detrend=False, scaling="density")
    np.testing.assert_allclose(res["freq"], f_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res["eigenvalues"][:, 0], P_ref, rtol=1e-10, atol=1e-14)
    assert np.all(res["eigenvalues"][:, 1:] < 1e-10 * P_ref.max())   # rank one


def test_trace_equals_weighted_sum_of_welch_psds():
    rng = np.random.default_rng(11)
    dt, n_dof, n_t, n_fft = 0.1, 40, 1200, 128
    X = ar1_noise(rng, (n_dof, n_t)) + rng.standard_normal((n_dof, 1))
    w = rng.uniform(0.3, 2.0, n_dof)
    res = spod(X, dt, n_fft, n_overlap=64, weights=w)
    _, P = welch(X - X.mean(axis=1, keepdims=True), fs=1 / dt, window="hann",
                 nperseg=n_fft, noverlap=64, detrend=False, scaling="density", axis=1)
    np.testing.assert_allclose(res["eigenvalues"].sum(axis=1), w @ P, rtol=1e-10)


def test_parseval_energy_sum():
    """sum_f sum_j lambda_j df = window-weighted mean energy of the blocks."""
    rng = np.random.default_rng(12)
    dt, n_dof, n_t, n_fft, n_ov = 0.2, 25, 1000, 100, 30
    X = ar1_noise(rng, (n_dof, n_t), phi=0.5)
    w = rng.uniform(0.5, 1.5, n_dof)
    res = spod(X, dt, n_fft, n_overlap=n_ov, weights=w)
    win, step, Xf = res["window"], n_fft - n_ov, X - res["mean"][:, None]
    blocks = [Xf[:, k * step:k * step + n_fft] for k in range(res["n_blocks"])]
    expected = np.mean([np.sum(w[:, None] * (b * win) ** 2) for b in blocks]) / np.sum(win ** 2)
    assert res["eigenvalues"].sum() * res["df"] == pytest.approx(expected, rel=1e-10)
    # for a stationary signal this is close to the plain variance-based energy
    assert expected == pytest.approx(np.mean(np.sum(w[:, None] * Xf ** 2, axis=0)), rel=0.1)


def test_modes_are_w_orthonormal():
    rng = np.random.default_rng(13)
    X = ar1_noise(rng, (60, 2000))
    w = rng.uniform(0.5, 2.0, 60)
    res = spod(X, 0.1, 128, weights=w, n_modes=5, modes_at=[3, 10, 40])
    for i, Psi in res["modes"].items():
        G = Psi.conj().T @ (w[:, None] * Psi)
        np.testing.assert_allclose(G, np.eye(Psi.shape[1]), atol=1e-10)


def test_recovers_injected_travelling_waves():
    """Two travelling waves at different frequencies and wavenumbers plus noise.

    SPOD must put the leading eigenvalue peaks at the injected frequencies,
    return modes with the injected spatial shape, and recover each wave's
    energy from the eigenvalues.
    """
    rng = np.random.default_rng(14)
    nx, dt, n_fft, n_t = 200, 0.1, 128, 128 * 12
    df = 1 / (n_fft * dt)
    f0, f1 = 10 * df, 23 * df                      # on DFT bins
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    w = np.full(nx, 2 * np.pi / nx)
    t = np.arange(n_t) * dt
    A0, A1, k0, k1 = 1.0, 0.4, 2, 5
    X = (A0 * np.cos(k0 * x[:, None] - 2 * np.pi * f0 * t[None, :])
         + A1 * np.cos(k1 * x[:, None] - 2 * np.pi * f1 * t[None, :] + 0.7)
         + 0.05 * rng.standard_normal((nx, n_t)))
    i0, i1 = nearest_freq_index(np.fft.rfftfreq(n_fft, dt), f0), nearest_freq_index(np.fft.rfftfreq(n_fft, dt), f1)
    res = spod(X, dt, n_fft, weights=w, n_modes=2, modes_at=[i0, i1])
    lam1 = res["eigenvalues"][:, 0]

    # the two largest local maxima of the leading eigenvalue are the injected frequencies
    peaks = [i for i in range(1, len(lam1) - 1) if lam1[i] > lam1[i - 1] and lam1[i] > lam1[i + 1]]
    top2 = sorted(sorted(peaks, key=lambda i: lam1[i])[-2:])
    assert top2 == [i0, i1]
    # low rank at the wave frequencies: one coherent structure dominates
    assert res["eigenvalues"][i0, 0] > 100 * res["eigenvalues"][i0, 1]
    assert res["eigenvalues"][i1, 0] > 100 * res["eigenvalues"][i1, 1]

    # mode shape up to a complex phase (normalised, W-inner product). The DFT
    # kernel is exp(-i w t), so the positive-frequency part of cos(kx - wt),
    # i.e. exp(-i(kx - wt))/2, has spatial shape exp(-i k x).
    for i, k in ((i0, k0), (i1, k1)):
        ref = np.exp(-1j * k * x) / np.sqrt(2 * np.pi)
        assert abs(np.vdot(ref, w * res["modes"][i][:, 0])) == pytest.approx(1.0, abs=1e-3)

    # Hann leakage of a bin-centred sinusoid covers bins i-1..i+1 only, so the
    # leading eigenvalues there integrate to the wave energy A^2/2 * 2*pi
    for i, A in ((i0, A0), (i1, A1)):
        e = res["eigenvalues"][i - 1:i + 2, 0].sum() * res["df"]
        assert e == pytest.approx(A ** 2 / 2 * 2 * np.pi, rel=0.02)


def test_extra_field_projection_equals_linear_map_of_modes():
    """A linear function of the data (here a finite-difference derivative)
    expanded with the SPOD coefficients equals that function of the modes."""
    rng = np.random.default_rng(15)
    nx, n_t = 80, 1500
    X = ar1_noise(rng, (nx, n_t))
    D = (np.roll(np.eye(nx), 1, axis=1) - np.roll(np.eye(nx), -1, axis=1)) / 2
    res = spod(X, 0.1, 128, n_modes=3, modes_at=[5, 20], extra=D @ X)
    for i in (5, 20):
        np.testing.assert_allclose(res["extra_modes"][i], D @ res["modes"][i], atol=1e-10)


def test_peak_frequency_interpolation():
    from podspod.spod import peak_frequency
    f = np.arange(50) * 0.1
    s = np.exp(-((f - 2.03) / 0.15) ** 2) + 1e-6      # Gaussian peak between bins
    f_bin, f_int = peak_frequency(f, s)
    assert f_bin == pytest.approx(2.0)
    assert f_int == pytest.approx(2.03, abs=1e-6)
