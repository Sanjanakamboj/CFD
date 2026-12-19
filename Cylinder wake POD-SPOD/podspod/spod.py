"""Spectral proper orthogonal decomposition (SPOD), Welch-based estimator.

Follows Towne, Schmidt & Colonius (2018), J. Fluid Mech. 847, 821-867,
Sec. 3 / Algorithm 2 (method of snapshots for the cross-spectral density):

 1. subtract the long-time mean and split the series into n_blk blocks of
    n_fft snapshots that overlap by n_overlap snapshots;
 2. window each block and take its DFT;
 3. at each frequency f collect the block Fourier realisations into
    Qhat(f) = [qhat^(1) ... qhat^(n_blk)] (scaled as below), so that the
    cross-spectral density estimate is S(f) = Qhat Qhat^H;
 4. solve the small n_blk x n_blk problem  Qhat^H W Qhat theta = lambda theta
    and recover the modes psi = Qhat theta / sqrt(lambda), which are
    W-orthonormal: psi_j^H W psi_k = delta_jk.

Scaling: qhat = sqrt(dt / (sum(w_n^2) n_blk)) * DFT(window * q), doubled in
power (sqrt 2 in amplitude) for 0 < f < f_Nyquist, i.e. the one-sided
convention of scipy.signal.welch(scaling="density"). The eigenvalues are then
a power spectral density: summed over modes they equal the W-weighted sum of
the Welch PSDs of every degree of freedom, and sum_f sum_j lambda_j(f) df
equals the window-weighted mean energy of the blocks (Parseval).
"""
import numpy as np
from scipy.signal import get_window


def block_count(n_t, n_fft, n_overlap):
    return (n_t - n_overlap) // (n_fft - n_overlap)


def spod(X, dt, n_fft, n_overlap=None, weights=None, window="hann",
         n_modes=3, modes_at=None, subtract_mean=True, extra=None):
    """SPOD of a real snapshot matrix.

    Parameters
    ----------
    X : (n_dof, n_t) real array, columns equally spaced in time by dt
    n_fft : snapshots per block
    n_overlap : overlap between blocks (default n_fft // 2)
    weights : (n_dof,) positive quadrature weights (default ones)
    window : scipy window name or array of length n_fft (default Hann)
    n_modes : number of modes kept at each frequency in `modes_at`
    modes_at : iterable of frequency indices for which modes are returned
               (default: none, eigenvalues only; use "all" for every frequency)
    extra : optional (n_extra, n_t) array of other quantities sampled at the
            same times. They are blocked, windowed and transformed in the same
            way and expanded with the same SPOD coefficients theta, i.e.
            extra_modes = Ehat theta / sqrt(lambda). For a quantity that is a
            linear function of X (e.g. vorticity of a velocity field) this
            gives exactly that quantity evaluated on the SPOD modes.

    Returns
    -------
    dict with freq (n_freq,), eigenvalues (n_freq, n_blk) sorted descending,
    modes {freq_index: (n_dof, n_modes) complex}, extra_modes (same keys,
    only if `extra` is given), n_blocks, mean, df
    """
    X = np.asarray(X, dtype=float)
    n_dof, n_t = X.shape
    n_overlap = n_fft // 2 if n_overlap is None else int(n_overlap)
    if not 0 <= n_overlap < n_fft <= n_t:
        raise ValueError("need 0 <= n_overlap < n_fft <= n_t")
    n_blk = block_count(n_t, n_fft, n_overlap)
    w = np.ones(n_dof) if weights is None else np.asarray(weights, dtype=float)
    win = get_window(window, n_fft) if isinstance(window, str) else np.asarray(window, float)
    if win.shape != (n_fft,):
        raise ValueError("window length must equal n_fft")

    mean = X.mean(axis=1) if subtract_mean else np.zeros(n_dof)
    freq = np.fft.rfftfreq(n_fft, d=dt)
    n_freq = freq.size
    onesided = np.full(n_freq, np.sqrt(2.0))
    onesided[0] = 1.0
    if n_fft % 2 == 0:
        onesided[-1] = 1.0                       # Nyquist bin is not doubled
    scale = np.sqrt(dt / (np.sum(win ** 2) * n_blk))

    if modes_at is None:
        modes_at = []
    elif isinstance(modes_at, str) and modes_at == "all":
        modes_at = range(n_freq)
    modes_at = sorted(set(int(i) for i in modes_at))

    # Qhat[i] is (n_dof, n_blk) at frequency i
    Qhat = np.empty((n_freq, n_dof, n_blk), dtype=complex)
    step = n_fft - n_overlap
    if extra is not None:
        extra = np.asarray(extra, dtype=float)
        e_mean = extra.mean(axis=1) if subtract_mean else np.zeros(extra.shape[0])
        Ehat = np.empty((len(modes_at), extra.shape[0], n_blk), dtype=complex)
    for k in range(n_blk):
        blk = X[:, k * step:k * step + n_fft] - mean[:, None]
        F = np.fft.rfft(blk * win[None, :], axis=1)          # (n_dof, n_freq)
        Qhat[:, :, k] = (F * (scale * onesided)[None, :]).T
        if extra is not None:
            eb = extra[:, k * step:k * step + n_fft] - e_mean[:, None]
            Fe = np.fft.rfft(eb * win[None, :], axis=1)[:, modes_at]
            Ehat[:, :, k] = (Fe * (scale * onesided[modes_at])[None, :]).T

    lam = np.empty((n_freq, n_blk))
    modes, extra_modes = {}, {}
    for i in range(n_freq):
        Qf = Qhat[i]
        M = Qf.conj().T @ (w[:, None] * Qf)                 # (n_blk, n_blk), Hermitian
        L, Theta = np.linalg.eigh(M)
        idx = np.argsort(L)[::-1]
        L, Theta = L[idx], Theta[:, idx]
        lam[i] = np.clip(L, 0.0, None)
        if i in modes_at:
            r = min(n_modes, n_blk)
            Lr = np.where(lam[i, :r] > 0, lam[i, :r], np.inf)
            modes[i] = (Qf @ Theta[:, :r]) / np.sqrt(Lr)[None, :]
            if extra is not None:
                Ef = Ehat[modes_at.index(i)]
                extra_modes[i] = (Ef @ Theta[:, :r]) / np.sqrt(Lr)[None, :]

    out = dict(freq=freq, eigenvalues=lam, modes=modes, n_blocks=n_blk,
               mean=mean, df=freq[1] - freq[0], window=win, n_overlap=n_overlap)
    if extra is not None:
        out["extra_modes"] = extra_modes
    return out


def nearest_freq_index(freq, f0):
    return int(np.argmin(np.abs(np.asarray(freq) - f0)))


def peak_frequency(freq, spectrum, fmin=0.0):
    """Frequency of the largest spectral value above fmin.

    Returns (f_bin, f_interp): the bin centre and a sub-bin estimate from a
    parabola through log(spectrum) at the peak and its two neighbours (a
    Gaussian fit, a standard refinement for windowed spectra). The bin centre
    is the raw SPOD result; the interpolated value is an estimate.
    """
    freq, s = np.asarray(freq), np.asarray(spectrum)
    idx = np.where(freq > fmin)[0]
    i = idx[np.argmax(s[idx])]
    if i == 0 or i == len(s) - 1:
        return freq[i], freq[i]
    a, b, c = np.log(s[i - 1:i + 2])
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    return freq[i], freq[i] + delta * (freq[1] - freq[0])
