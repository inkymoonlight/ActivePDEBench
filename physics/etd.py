"""Contour-averaged ETDRK4 coefficients for diagonal Fourier multipliers."""

from numbers import Real

import numpy as np


def weights(linear, dt):
    """Return E, E2, Q, f1, f2, f3. Multiply f2 by two in the final update.

    Use the full unit circle, as in the APB core. Advective multipliers may
    have nonzero imaginary parts. The contour avoids cancellation near zero.
    """
    if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Require a positive finite time step")
    z = dt * np.asarray(linear, dtype=np.complex128)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite linear multiplier")
    roots = np.exp(2j * np.pi * (np.arange(64) + 0.5) / 64)
    w = z[..., None] + roots
    ew = np.exp(w)
    q = dt * np.mean(np.expm1(w / 2) / w, axis=-1)
    f1 = dt * np.mean((-4 - w + ew * (4 - 3 * w + w**2)) / w**3, axis=-1)
    f2 = dt * np.mean((2 + w + ew * (w - 2)) / w**3, axis=-1)
    f3 = dt * np.mean((-4 - 3 * w - w**2 + ew * (4 - w)) / w**3, axis=-1)
    return np.exp(z), np.exp(z / 2), q, f1, f2, f3
