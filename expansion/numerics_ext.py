"""Periodic, batch Fourier solver for E01–E03 and their matched rivals.

The time integrator follows the full-circle ETDRK4 scheme of the v2.2 solver.
Products are computed on a twice-padded grid. The E01 spatial operator is
(D*u + b*u**2/2)_xx, so its zero frequency has exactly zero time derivative.
"""

from numbers import Integral, Real

import numpy as np


def _axis(values, name):
    if np.iscomplexobj(values):
        raise ValueError(f"Expected real {name} coordinates")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} coordinates")
    step = values[1] - values[0]
    if step <= 0 or not np.allclose(np.diff(values), step, rtol=1e-10, atol=0):
        raise ValueError(f"{name} must increase uniformly")
    return values


def _coefficient(params, key):
    value = params.get(key)
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"Missing or invalid coefficient {key}")
    return float(value)


def _weights(linear, dt):
    # Contour averages stay well conditioned when the Fourier multiplier is zero.
    roots = np.exp(2j * np.pi * (np.arange(32) + 0.5) / 32)
    z = linear * dt
    w = z[..., None] + roots
    ew = np.exp(w)
    q = dt * np.mean(np.expm1(w / 2) / w, axis=-1).real
    f1 = dt * np.mean((-4 - w + ew * (4 - 3 * w + w**2)) / w**3, axis=-1).real
    f2 = dt * np.mean((2 + w + ew * (w - 2)) / w**3, axis=-1).real
    f3 = dt * np.mean((-4 - 3 * w - w**2 + ew * (4 - w)) / w**3, axis=-1).real
    return np.exp(z), np.exp(z / 2), q, f1, f2, f3


def solve(x, t, initial, law, params, refine=1):
    """Produce real fields with shape (batch, time, space), including frame zero.

    x covers one period without the repeated endpoint; t starts at zero. The
    caller supplies the effective D for the heat rival. refine multiplies the
    number of internal steps per output interval. No clipping is performed.
    """
    x, t = _axis(x, "x"), _axis(t, "t")
    if t[0] != 0 or isinstance(refine, bool) or not isinstance(refine, Integral) or refine < 1:
        raise ValueError("Require t[0]=0 and positive integer refinement")
    if law not in ("E01", "E02", "E03", "heat", "linear", "fisher"):
        raise ValueError(f"Unknown law {law!r}")
    if np.iscomplexobj(initial):
        raise ValueError("Initial field must be real")
    initial = np.asarray(initial, dtype=np.float64)
    n = len(x)
    if initial.ndim != 2 or initial.shape[1] != n or not len(initial) or n < 4:
        raise ValueError("Expected a nonempty (batch, nx) array on at least four cells")
    if not np.isfinite(initial).all():
        raise ValueError("Nonfinite initial field")

    diffusion = _coefficient(params, "D")
    b = _coefficient(params, "b") if law == "E01" else 0.0
    r = _coefficient(params, "r") if law not in ("heat", "E01") else 0.0
    k = _coefficient(params, "k") if law in ("E02", "fisher") else 0.0
    if diffusion <= 0:
        raise ValueError("D must be positive")
    if law == "E02" and np.min(1 + k * initial) <= 0:
        raise ValueError("Rational denominator must stay positive")

    modes = 2 * np.pi * np.fft.rfftfreq(n, d=(x[-1] - x[0]) / (n - 1))
    laplacian = -(modes**2)
    linear = diffusion * laplacian
    if law in ("linear", "fisher"):
        linear = linear + r
    out = np.empty((len(initial), len(t), n), dtype=np.float64)
    out[:, 0] = initial
    state = np.fft.rfft(initial, norm="forward")
    if law in ("heat", "linear"):
        with np.errstate(over="raise", invalid="raise"):
            for i in range(1, len(t)):
                out[:, i] = np.fft.irfft(state * np.exp(linear * t[i]), n=n, norm="forward")
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite solution")
        return out

    # Exclude the ambiguous Nyquist bin for even nonlinear grids.
    retained = (n + 1) // 2
    linear = linear[:retained]
    state = state[:, :retained]
    if law == "E01":
        # Algebraically split off the midpoint diffusivity per trajectory.
        # This keeps the stiff explicit correction small for strong pulses.
        low = initial.min(axis=1, keepdims=True)
        high = initial.max(axis=1, keepdims=True)
        if np.min(diffusion + b * initial) <= 0:
            raise ValueError("E01 diffusivity must be strictly positive")
        center = (low + high) / 2
        linear = (diffusion + b * center) * laplacian[:retained]

    def nonlinear(spectrum):
        field = np.fft.irfft(spectrum, n=2 * n, norm="forward")
        if law == "E01":
            term = 0.5 * b * (field - center) ** 2
        elif law == "E02":
            den = 1 + k * field
            if np.min(den) <= 0:
                raise FloatingPointError("Nonpositive rational denominator during integration")
            term = r * field / den
        elif law == "E03":
            term = r * np.sin(field)
        else:
            term = -r * k * field**2
        projected = np.fft.rfft(term, norm="forward")[:, :retained]
        if law == "E01":
            projected *= laplacian[:retained]
        return projected

    substeps = max(1, int(np.ceil(t[1] / 0.005))) * refine
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        e, half, q, f1, f2, f3 = _weights(linear, t[1] / substeps)
        for i in range(1, len(t)):
            for _ in range(substeps):
                n0 = nonlinear(state)
                first = half * state + q * n0
                na = nonlinear(first)
                nb = nonlinear(half * state + q * na)
                nc = nonlinear(half * first + q * (2 * nb - n0))
                state = e * state + f1 * n0 + 2 * f2 * (na + nb) + f3 * nc
            out[:, i] = np.fft.irfft(state, n=n, norm="forward")
            if not np.isfinite(out[:, i]).all():
                raise FloatingPointError(f"Nonfinite solution at frame {i}")
    if law == "E01" and np.min(diffusion + b * out) <= 0:
        raise FloatingPointError("Nonpositive diffusivity")
    if law == "E02" and np.min(1 + k * out) <= 0:
        raise FloatingPointError("Nonpositive rational denominator")
    return out
