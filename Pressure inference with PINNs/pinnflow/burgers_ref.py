"""Reference solutions for the 1D viscous Burgers benchmark of Raissi et al. (2019):

    u_t + u u_x = nu u_xx,   x in [-1, 1],  t in [0, 1],
    u(x, 0) = -sin(pi x),    u(-1, t) = u(1, t) = 0,    nu = 0.01 / pi.

Two independent references are provided:
  * `cole_hopf`  - the exact solution through the Cole-Hopf transform, evaluated by
                   quadrature (the main reference);
  * `spectral`   - a Fourier pseudo-spectral solver (integrating-factor RK4, 2/3 dealiasing),
                   used only to cross-check the quadrature.
The problem is 2-periodic and odd in x, so the periodic spectral solver keeps u(+-1, t) = 0.
"""
import numpy as np

NU = 0.01 / np.pi


def cole_hopf(x, t, nu=NU, n_z=8001, z_max=16.0, chunk=512):
    """Exact solution u(x, t) at one time t for an array of x.

    Cole-Hopf gives
        u = - int sin(pi(x-eta)) f(x-eta) G(eta) d eta / int f(x-eta) G(eta) d eta,
        f(y) = exp(-cos(pi y) / (2 pi nu)),  G(eta) = exp(-eta^2 / (4 nu t)).
    With eta = sqrt(4 nu t) z both integrals are taken by the trapezoidal rule over
    z in [-z_max, z_max]; the exponent is shifted by its maximum to avoid overflow.
    """
    x = np.atleast_1d(np.asarray(x, float))
    if t <= 0:
        return -np.sin(np.pi * x)
    s = np.sqrt(4.0 * nu * t)
    z = np.linspace(-z_max, z_max, n_z)
    out = np.empty_like(x)
    for i in range(0, x.size, chunk):
        y = x[i : i + chunk, None] - s * z[None, :]
        e = -np.cos(np.pi * y) / (2.0 * np.pi * nu) - z[None, :] ** 2
        w = np.exp(e - e.max(axis=1, keepdims=True))
        out[i : i + chunk] = -(np.sin(np.pi * y) * w).sum(1) / w.sum(1)
    return out


def cole_hopf_grid(x, t, **kw):
    """u on the grid (len(t), len(x))."""
    return np.stack([cole_hopf(x, ti, **kw) for ti in np.atleast_1d(t)])


def spectral(x_out, t_out, nu=NU, n=8192, dt=5e-5):
    """Fourier pseudo-spectral solution sampled at x_out for each time in t_out.

    Period-2 domain [-1, 1), integrating-factor RK4 in time, 2/3-rule dealiasing.
    Values at arbitrary x_out are obtained by evaluating the Fourier series exactly.
    """
    x = -1.0 + 2.0 * np.arange(n) / n
    k = np.pi * np.fft.fftfreq(n, d=1.0 / n)  # wavenumbers for period 2
    dealias = np.abs(np.fft.fftfreq(n, d=1.0 / n)) < n / 3
    lin = -nu * k**2
    e1, e2 = np.exp(lin * dt / 2), np.exp(lin * dt)

    def nonlin(uh):
        u = np.fft.ifft(uh).real
        return -0.5j * k * np.fft.fft(u * u) * dealias

    def sample(uh):
        n_half = np.fft.fftfreq(n, d=1.0 / n)
        phase = np.exp(1j * np.pi * np.outer(np.asarray(x_out) + 1.0, n_half))
        return (phase @ uh).real / n

    uh = np.fft.fft(-np.sin(np.pi * x))
    t_out = np.atleast_1d(t_out)
    res = np.empty((t_out.size, np.size(x_out)))
    t, j = 0.0, 0
    while j < t_out.size and t_out[j] <= 1e-14:
        res[j] = sample(uh)
        j += 1
    while j < t_out.size:
        h = min(dt, t_out[j] - t)
        if h < dt:  # last partial step onto the output time
            ea, eb = np.exp(lin * h / 2), np.exp(lin * h)
        else:
            ea, eb = e1, e2
        a = h * nonlin(uh)
        b = h * nonlin(ea * (uh + a / 2))
        c = h * nonlin(ea * uh + b / 2)
        dd = h * nonlin(eb * uh + ea * c)
        uh = eb * uh + (eb * a + 2 * ea * (b + c) + dd) / 6
        t += h
        if abs(t - t_out[j]) < 1e-12:
            res[j] = sample(uh)
            j += 1
    return res


def raissi_grid():
    """The 256 x 100 evaluation grid used by Raissi et al.: x in [-1, 1], t = 0, 0.01, ..., 0.99."""
    return np.linspace(-1.0, 1.0, 256), np.round(np.arange(100) * 0.01, 10)
