"""Optional numerical features for all tasks in a dimension.

Standalone NumPy module. This file carries no labels, solver or plan metadata.
Use only on public coordinates or full observed fields, including their noise.
"""

import numpy as np


def spatial_basis(x):
    """Return (g, g_x) in 1D for full grids or purchased sensor coordinates."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite coordinate vector")
    base = 0.5 + 0.5 * np.cos(x)
    return base**12, -6 * np.sin(x) * base**11


def velocity(u):
    """Return the periodic divergence-free velocity features of an observed 2D field."""
    u = np.asarray(u)
    if u.ndim < 2 or u.dtype.kind not in "fiu" or u.shape[-2:] != (64, 64) or not np.isfinite(u).all():
        raise ValueError("Expected a finite field on the 64 x 64 periodic grid")
    k = np.fft.fftfreq(64, d=1 / 64)
    ky, kx = k[:, None], k[None, :]
    q = kx**2 + ky**2
    spectrum = np.fft.fft2(u.astype(float, copy=False))
    inv = np.divide(
        1j, q, where=(q > 0) & (kx != -32) & (ky != -32), out=np.zeros_like(q, dtype=complex)
    )
    return np.fft.ifft2(spectrum * (ky * inv)).real, np.fft.ifft2(spectrum * (-kx * inv)).real
