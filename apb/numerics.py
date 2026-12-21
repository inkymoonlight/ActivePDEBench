"""Periodic scalar PDEs, with spectra along the last axis.

Nonlinear terms use a dealiased Fourier discretization and ETDRK4.
"""

from numbers import Integral

import numpy as np


TERMS = frozenset(("u", "u^2", "u_x", "u_xx", "u_xxx", "u_xxxx", "u*u_x"))


def _step_weights(linear, dt):
    """Contour means avoid cancellation at zero, including the mean mode."""
    z = dt * linear
    roots = np.exp(2j * np.pi * (np.arange(64) + 0.5) / 64)
    w = z[:, None] + roots
    ew = np.exp(w)
    q = dt * np.mean(np.expm1(w / 2) / w, axis=1)
    f1 = dt * np.mean((-4 - w + ew * (4 - 3 * w + w**2)) / w**3, axis=1)
    f2 = dt * np.mean((2 + w + ew * (w - 2)) / w**3, axis=1)
    f3 = dt * np.mean((-4 - 3 * w - w**2 + ew * (4 - w)) / w**3, axis=1)
    return np.exp(z), np.exp(z / 2), q, f1, f2, f3


def _axis(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} grid")
    steps = np.diff(values)
    if steps.min() <= 0 or not np.allclose(steps, steps[0], atol=0, rtol=1e-9):
        raise ValueError(f"{name} must increase uniformly")
    return values


def solve(x, t, initial, coeffs, refine=1):
    """Return float64 fields (batch, time, space), including exact input at t=0.

    x omits the right endpoint. refine controls internal steps per saved
    interval. Coefficients are on the RHS of u_t, including their signs.
    """
    x, t = _axis(x, "x"), _axis(t, "t")
    if t[0] != 0 or isinstance(refine, bool) or not isinstance(refine, Integral) or refine < 1:
        raise ValueError("Require t[0]=0 and a positive integer refinement")
    if np.iscomplexobj(initial):
        raise ValueError("Expected real initial fields")
    initial = np.asarray(initial, dtype=np.float64)
    nx = len(x)
    if initial.ndim != 2 or initial.shape[1] != nx or not len(initial):
        raise ValueError("Expected initial fields of shape (batch, nx)")
    if not np.isfinite(initial).all():
        raise ValueError("Expected finite initial fields")
    if set(coeffs) - TERMS:
        raise ValueError(f"Unsupported terms: {set(coeffs) - TERMS}")
    c = {name: float(coeffs.get(name, 0.0)) for name in TERMS}
    if not np.isfinite(list(c.values())).all():
        raise ValueError("Expected finite coefficients")

    wave = 2 * np.pi * np.fft.rfftfreq(nx, d=(x[-1] - x[0]) / (nx - 1))
    odd = wave.copy()
    if nx % 2 == 0:
        odd[-1] = 0  # A real Nyquist cosine has zero odd derivatives on the grid.
    linear = (
        c["u"]
        - c["u_xx"] * wave**2
        + c["u_xxxx"] * wave**4
        + 1j * (c["u_x"] * odd - c["u_xxx"] * odd**3)
    )
    state = np.fft.rfft(initial, norm="forward")
    output = np.empty((len(initial), len(t), nx))
    output[:, 0] = initial
    if not (c["u^2"] or c["u*u_x"]):
        with np.errstate(over="raise", invalid="raise"):
            for i in range(1, len(t)):
                output[:, i] = np.fft.irfft(state * np.exp(linear * t[i]), n=nx, norm="forward")
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite linear solution")
        return output

    # For u*u_x use (u^2)_x / 2. A 3/2 grid prevents the high frequencies
    # of the square from aliasing back into the retained Fourier modes.
    retained = (nx + 1) // 2  # exclude the even-grid Nyquist bin
    padded = (3 * nx + 1) // 2
    factor = c["u^2"] + 0.5j * c["u*u_x"] * wave[:retained]
    state = state[:, :retained]

    def nonlinear(spectrum):
        field = np.fft.irfft(spectrum, n=padded, norm="forward")
        square = np.fft.rfft(field * field, norm="forward")
        return factor * square[:, :retained]

    dt = t[1] / refine
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        e, half, q, f1, f2, f3 = _step_weights(linear[:retained], dt)
        for i in range(1, len(t)):
            for _ in range(refine):
                n0 = nonlinear(state)
                a = half * state + q * n0
                na = nonlinear(a)
                b = half * state + q * na
                nb = nonlinear(b)
                nc = nonlinear(half * a + q * (2 * nb - n0))
                state = e * state + f1 * n0 + 2 * f2 * (na + nb) + f3 * nc
            output[:, i] = np.fft.irfft(state, n=nx, norm="forward")
            if not np.isfinite(output[:, i]).all():
                raise FloatingPointError(f"Non-finite solution at frame {i}")
    return output


def self_check():
    """Check exact test problems and KS convergence without reading task data."""
    x = np.arange(256) * (2 * np.pi / 256)
    t = np.linspace(0, 1, 101)
    time = t[:, None]
    linear = np.exp(-0.1 * time) * np.sin(x - time)
    # Cole-Hopf solution on a nonzero mean verifies both flux sign and scale.
    phase = x - 0.5 * time
    amplitude = 0.6 * np.exp(-0.1 * time)
    burgers = 0.5 + 0.2 * amplitude * np.sin(phase) / (1 + amplitude * np.cos(phase))
    logistic = np.broadcast_to(1 / (1 + 4 * np.exp(-0.65 * time)), linear.shape)
    cases = [
        ("linear", linear, {"u_x": -1, "u_xx": 0.1}),
        ("burgers", burgers, {"u_xx": 0.1, "u*u_x": -1}),
        ("fisher", logistic, {"u": 0.65, "u^2": -0.65, "u_xx": 0.05}),
    ]
    errors = {}
    for name, exact, coeffs in cases:
        predicted = solve(x, t, exact[:1], coeffs)[0]
        error = float(np.max(np.abs(predicted - exact)))
        if not error < 1e-9:
            raise ArithmeticError(f"{name} maximum absolute error: {error}")
        errors[name + "_max_abs"] = error

    # Compare two batches at matching coordinates after doubling both grids.
    x = np.arange(2048) * (32 * np.pi / 2048)
    t = np.linspace(0, 10, 251)
    waves = np.array([0.2 * np.cos(17 * x / 16) + 0.4 * np.sin(k * x / 16) for k in (8, 13)])
    coeffs = {"u_xx": -1, "u_xxxx": -0.75, "u*u_x": -1}
    predicted = solve(x[::2], t, waves[:, ::2], coeffs, refine=2)
    reference = solve(x, t, waves, coeffs, refine=4)[:, :, ::2]
    relative = np.linalg.norm(predicted - reference, axis=(1, 2)) / np.linalg.norm(
        reference, axis=(1, 2)
    )
    if not np.max(relative) < 1e-6:
        raise ArithmeticError(f"KS refinement relative L2 errors: {relative}")
    errors["ks_refinement_max_relative_l2"] = float(np.max(relative))
    return errors


if __name__ == "__main__":
    print(self_check())
