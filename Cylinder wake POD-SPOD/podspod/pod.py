"""Snapshot proper orthogonal decomposition (POD) with a weighted inner product.

Notation (columns are snapshots):
    X        (n_dof, n_t)  snapshot matrix, real
    w        (n_dof,)      positive quadrature weights, W = diag(w)
    X'       = X - mean    fluctuations
The POD modes phi_k maximise the time-averaged energy <(x', phi)_W^2> and
satisfy phi_j^T W phi_k = delta_jk. With temporal coefficients
a_k(t) = phi_k^T W x'(t):
    X' = Phi A^T,  (1/n_t) A^T A = diag(lambda),  sum(lambda) = mean energy.
"""
import numpy as np


def pod(X, weights=None, n_modes=None, method="svd", subtract_mean=True):
    """POD of a snapshot matrix.

    Parameters
    ----------
    X : (n_dof, n_t) array
    weights : (n_dof,) array or None (all ones)
    n_modes : number of modes to return (default: all non-trivial)
    method : "svd"  -- thin SVD of W^(1/2) X' / sqrt(n_t)
             "snapshots" -- eigen-decomposition of the n_t x n_t correlation
                            matrix (Sirovich's method of snapshots)
    Returns
    -------
    dict with keys mean (n_dof,), modes (n_dof, r), eigenvalues (r,),
    coefficients (n_t, r), total_energy (float)
    """
    X = np.asarray(X, dtype=float)
    n_dof, n_t = X.shape
    w = np.ones(n_dof) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n_dof,) or np.any(w <= 0):
        raise ValueError("weights must be positive with shape (n_dof,)")
    mean = X.mean(axis=1) if subtract_mean else np.zeros(n_dof)
    Xf = X - mean[:, None]
    sw = np.sqrt(w)
    Y = sw[:, None] * Xf / np.sqrt(n_t)          # Y^T Y = (1/n_t) X'^T W X'
    total = float(np.sum(Y * Y))

    if method == "svd":
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        lam = s ** 2
        V = Vt.T
    elif method == "snapshots":
        C = Y.T @ Y                                # (n_t, n_t), symmetric PSD
        lam, V = np.linalg.eigh(C)
        idx = np.argsort(lam)[::-1]
        lam, V = np.clip(lam[idx], 0.0, None), V[:, idx]
        s = np.sqrt(lam)
        keep = s > s[0] * 1e-12
        U = np.zeros((n_dof, V.shape[1]))
        U[:, keep] = (Y @ V[:, keep]) / s[keep]
    else:
        raise ValueError("method must be 'svd' or 'snapshots'")

    r = min(n_modes or len(lam), len(lam))
    modes = U[:, :r] / sw[:, None]                 # W-orthonormal
    coeffs = np.sqrt(n_t) * s[:r] * V[:, :r]       # a_k(t) = phi_k^T W x'(t)
    # fix the sign so that the largest-magnitude entry of each mode is positive
    sign = np.sign(modes[np.argmax(np.abs(modes), axis=0), np.arange(r)])
    sign[sign == 0] = 1.0
    return dict(mean=mean, modes=modes * sign, coefficients=coeffs * sign,
                eigenvalues=lam[:r], total_energy=total)


def reconstruct(result, r):
    """Rank-r reconstruction X_r = mean + Phi_r A_r^T, shape (n_dof, n_t)."""
    return result["mean"][:, None] + result["modes"][:, :r] @ result["coefficients"][:, :r].T


def reconstruction_error(X, result, ranks, weights=None):
    """Relative W-norm error ||X' - Phi_r A_r^T||_W / ||X'||_W for each r.

    Computed explicitly from the reconstructed fields (not from the
    eigenvalues), so it can be checked against sqrt(1 - sum_{k<=r} lambda_k / E).
    """
    X = np.asarray(X, dtype=float)
    w = np.ones(X.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    Xf = X - result["mean"][:, None]
    ref = np.sqrt(np.sum(w[:, None] * Xf ** 2))
    err = []
    for r in ranks:
        D = Xf - result["modes"][:, :r] @ result["coefficients"][:, :r].T
        err.append(np.sqrt(np.sum(w[:, None] * D ** 2)) / ref)
    return np.array(err)
