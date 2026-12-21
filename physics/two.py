"""Periodic scalar dynamics on [0, 2*pi)^2. Arrays end in (y, x).

All laws use the same signed preparations within a profile. The ADR field
is a signed scalar, so its reaction is interpreted as a polynomial source.
For NS the state u is vorticity. The mean velocity is prescribed as zero.
"""

from numbers import Integral, Real

import numpy as np

from physics.etd import weights


LAWS = ("burgers2d", "ac2d", "adr2d", "ns2d")
ROLES = ("ordinary", "ordinary", "standard", "standard", "standard", "ood", "ood")
X = np.arange(64) * (2 * np.pi / 64)
Y = X.copy()
T = np.linspace(0.0, 1.0, 33)
SEED = 1638425
_LOW = ((1, 0), (1, 1), (0, 2), (2, -1), (1, -3), (3, 1))
_HIGH = ((4, 0), (1, 4), (4, -2), (5, 1), (3, -5), (5, 4))
_PARAMS = {
    "burgers2d": {"D": (0.085, 0.105, 0.070), "cx": (0.60, -0.51, 0.37), "cy": (-0.32, 0.43, 0.55)},
    "ac2d": {"D": (0.085, 0.105, 0.070), "r": (0.50, 0.42, 0.57)},
    "adr2d": {
        "D": (0.085, 0.105, 0.070),
        "cx": (0.60, -0.51, 0.37),
        "cy": (-0.32, 0.43, 0.55),
        "r": (0.36, 0.31, 0.42),
        "k": (0.91, 1.10, 0.83),
    },
    "ns2d": {"D": (0.040, 0.055, 0.030)},
}


def spec(law, p):
    """Numerical coefficients for zero-based profiles p=0, 1, 2."""
    if law not in LAWS:
        raise ValueError(f"Unknown 2D law {law!r}")
    if isinstance(p, bool) or not isinstance(p, Integral) or p not in range(3):
        raise ValueError("Expected a profile index in 0..2")
    return {name: values[p] for name, values in _PARAMS[law].items()}


def rhs(law, p):
    """Expanded right-hand side of u_t for structural scoring."""
    c = spec(law, p)
    terms = {"u_xx": c["D"], "u_yy": c["D"]}
    if law == "burgers2d":
        terms.update({"u*u_x": -c["cx"], "u*u_y": -c["cy"]})
    elif law == "ac2d":
        terms.update({"u": c["r"], "u^3": -c["r"]})
    elif law == "adr2d":
        terms.update({"u_x": -c["cx"], "u_y": -c["cy"], "u": c["r"], "u^2": -c["r"] * c["k"]})
    else:
        terms.update({"vx*u_x": -1.0, "vy*u_y": -1.0})
    return terms


def _grid(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 12 or n % 2:
        raise ValueError("Expected an even grid size of at least 12")
    return int(n)


def prepare(law, p, n=None):
    """Reevaluate identical Fourier series on any supported grid, including 2n."""
    spec(law, p)
    n = _grid(len(X) if n is None else n)
    x = np.arange(n) * (2 * np.pi / n)
    y = x[:, None]
    fields = []
    for row, role in enumerate(ROLES):
        rng = np.random.default_rng([SEED, int(p), row])
        modes = np.array(_HIGH if role == "ood" else _LOW)
        if rng.integers(2):
            modes = modes[:, ::-1]
        modes = modes * rng.choice([-1, 1], size=2)
        amplitudes = rng.uniform(0.65, 1.35, len(modes))
        amplitudes *= 0.96 / amplitudes.sum()
        phases = rng.uniform(0, 2 * np.pi, len(modes))
        field = np.zeros((n, n))
        for (kx, ky), a, phase in zip(modes, amplitudes, phases, strict=True):
            field += a * np.cos(kx * x + ky * y + phase)
        fields.append(field)
    return np.stack(fields)


def _real_grid(data):
    arr = np.asarray(data)
    if arr.dtype.kind not in "iuf" or arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError("Expected real square arrays ending in (y,x)")
    _grid(arr.shape[-1])
    if not arr.size or not np.isfinite(arr).all():
        raise ValueError("Expected nonempty finite fields")
    return arr.astype(np.float64, copy=False)


def _modes(n):
    # Omit both Nyquist lines. The half-spectrum is indexed by signed y modes.
    kx = np.arange(n // 2)
    ky = np.arange(1 - n // 2, n // 2)
    return kx, ky[:, None]


def _project(field, ky):
    spectrum = np.fft.rfft2(field, norm="forward")
    return spectrum[..., ky[:, 0], : (len(ky) + 1) // 2]


def _values(spectrum, ky, size):
    # Pad both directions before multiplication. Normalized coefficients have
    # the same amplitude when interpolating to a different grid.
    padded = np.zeros((*spectrum.shape[:-2], size, size // 2 + 1), dtype=np.complex128)
    padded[..., ky[:, 0], : spectrum.shape[-1]] = spectrum
    return np.fft.irfft2(padded, norm="forward")


def _velocity_factors(kx, ky):
    # -Laplacian(psi) = u, (vx, vy) = (psi_y, -psi_x).
    q = kx**2 + ky**2
    inv = np.divide(1j, q, out=np.zeros(q.shape, dtype=np.complex128), where=q > 0)
    return ky * inv, -kx * inv


def velocity(omega):
    """Return periodic (vx, vy) inferred from vorticity on the observed grid.

    The constant vorticity mode (e.g. measurement bias) and both Nyquist
    lines are projected out. No unobserved reference velocities are needed.
    """
    omega = _real_grid(omega)
    n = omega.shape[-1]
    kx, ky = _modes(n)
    state = _project(omega, ky)
    fx, fy = _velocity_factors(kx, ky)
    return _values(fx * state, ky, n), _values(fy * state, ky, n)


def solve(law, params, initial, refine=1):
    """Dealiased Fourier ETDRK4. Return (batch, time, y, x), including t=0."""
    if law not in LAWS or set(params) != set(_PARAMS[law]):
        raise ValueError("Unknown 2D law or mismatched coefficient keys")
    for value in params.values():
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("Coefficients must be finite real numbers")
    if params["D"] <= 0:
        raise ValueError("Require positive diffusivity")
    if isinstance(refine, bool) or not isinstance(refine, Integral) or refine < 1:
        raise ValueError("Expected a positive integer refinement")
    initial = _real_grid(initial)
    if initial.ndim != 3:
        raise ValueError("Expected a batch of 2D fields")
    if law == "ns2d" and np.max(np.abs(initial.mean(axis=(-2, -1)))) > 1e-12:
        raise ValueError("Periodic vorticity must have zero mean")
    n = initial.shape[-1]
    kx, ky = _modes(n)
    state = _project(initial, ky)
    linear = -params["D"] * (kx**2 + ky**2) + params.get("r", 0.0)
    transport = -1j * (params.get("cx", 0.0) * kx + params.get("cy", 0.0) * ky)
    if law == "adr2d":
        linear = linear + transport
    if law == "ns2d":
        fx, fy = _velocity_factors(kx, ky)
    # Cubic products need twice the bandwidth. For quadratic products use
    # 3/2 padding rounded up to an even size for the real inverse transform.
    work = 2 * n if law == "ac2d" else 2 * ((3 * n + 3) // 4)

    def nonlinear(s):
        u = _values(s, ky, work)
        if law == "ac2d":
            return -params["r"] * _project(u * u * u, ky)
        if law == "adr2d":
            return -params["r"] * params["k"] * _project(u * u, ky)
        if law == "burgers2d":
            return 0.5 * transport * _project(u * u, ky)
        # Conservative vorticity transport by the divergence-free velocity.
        flux_x = _project(u * _values(fx * s, ky, work), ky)
        flux_y = _project(u * _values(fy * s, ky, work), ky)
        return -1j * (kx * flux_x + ky * flux_y)

    values = np.empty((len(initial), len(T), n, n))
    values[:, 0] = initial
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        e, half, q, f1, f2, f3 = weights(linear, T[1] / refine)
        for i in range(1, len(T)):
            for _ in range(refine):
                n0 = nonlinear(state)
                first = half * state + q * n0
                na = nonlinear(first)
                nb = nonlinear(half * state + q * na)
                nc = nonlinear(half * first + q * (2 * nb - n0))
                state = e * state + f1 * n0 + 2 * f2 * (na + nb) + f3 * nc
            values[:, i] = _values(state, ky, n)
            if not np.isfinite(values[:, i]).all():
                raise FloatingPointError(f"Nonfinite 2D field at frame {i}")
    return values


def _diagnose_starts(law, u):
    """Check the initial spectral split and rank of the true terms only."""
    k = np.fft.fftfreq(len(X)) * len(X)
    z = np.fft.fft2(u)
    bands = np.maximum(abs(k), abs(k[:, None]))
    for role, field in zip(ROLES, z, strict=True):
        support = bands[np.abs(field) > 1e-9]
        low, high = (4, 5) if role == "ood" else (1, 3)
        if len(support) != 12 or support.min() != low or support.max() != high:
            raise ValueError("Unexpected 2D preparation frequencies")
    ux, uy, uxx, uyy = [
        np.fft.ifft2(z * factor).real
        for factor in (1j * k, 1j * k[:, None], -(k**2), -(k[:, None] ** 2))
    ]
    fields = [uxx, uyy]
    diagnostics = {}
    if law == "burgers2d":
        fields.extend((u * ux, u * uy))
    elif law == "adr2d":
        fields.extend((ux, uy, u, u**2))
    elif law == "ac2d":
        fields.extend((u, u**3))
    else:
        vx, vy = velocity(u)
        fields.extend((vx * ux, vy * uy))
        adv = vx * ux + vy * uy
        ratio = np.linalg.norm(adv, axis=(1, 2)) / np.linalg.norm(u, axis=(1, 2))
        if ratio.min() < 1e-3:
            raise ArithmeticError("Vorticity preparation gives negligible nonlinear transport")
        diagnostics["min_advection_to_vorticity"] = float(ratio.min())
    columns = np.stack(fields, axis=-1).reshape(len(u), -1, len(fields))
    scales = np.linalg.norm(columns, axis=1, keepdims=True)
    if scales.min() <= 1e-12:
        raise ArithmeticError("Missing term in 2D initial data")
    smallest = float(np.linalg.svd(columns / scales, compute_uv=False).min())
    if smallest < 1e-3:
        raise ArithmeticError("Degenerate coefficients for the generating term set")
    return {**diagnostics, "min_normalized_singular": smallest}


def check(law, p, values):
    """Validate every stored trajectory, including a fresh 128² integration."""
    c = spec(law, p)
    a = np.asarray(values)
    if a.dtype != np.float64 or a.shape != (len(ROLES), len(T), len(Y), len(X)):
        raise ValueError("Unexpected 2D shape or dtype")
    if not np.isfinite(a).all() or np.max(abs(a)) > 2:
        raise ValueError("2D field outside benchmark bounds")
    if not np.allclose(a[:, 0], prepare(law, p), atol=1e-13, rtol=0):
        raise ValueError("2D preparation mismatch")
    stats = _diagnose_starts(law, a[:, 0])
    if law in ("burgers2d", "ns2d"):
        mean = a.mean(axis=(2, 3))
        drift = float(abs(mean - mean[:, :1]).max())
        if drift > 1e-12 or np.max(np.diff((a**2).mean(axis=(2, 3)), axis=1)) > 1e-11:
            raise ArithmeticError("2D conservation or dissipation check failed")
        stats["mean_drift"] = drift
    if law == "ac2d":
        if np.max(abs(a)) > 1 + 1e-10:
            raise ArithmeticError("Allen-Cahn interval violation")
        # Parseval: mean |grad u|² = sum |k|² |u_hat|² for normalized modes.
        k = np.fft.fftfreq(len(X)) * len(X)
        power = abs(np.fft.fft2(a, norm="forward")) ** 2
        gradient = np.sum(power * (k**2 + k[:, None] ** 2), axis=(2, 3))
        potential = ((a**2 - 1) ** 2).mean(axis=(2, 3))
        energy = c["D"] * gradient / 2 + c["r"] * potential / 4
        if np.max(np.diff(energy, axis=1)) > 1e-11:
            raise ArithmeticError("Allen-Cahn energy increase")
        stats["min_energy_drop"] = float(np.min(energy[:, 0] - energy[:, -1]))
    if law == "adr2d":
        # For zero initial mean, the negative quadratic reaction makes the
        # average strictly negative and decreasing on the periodic domain.
        if np.max(np.diff(a.mean(axis=(2, 3)), axis=1)) >= 0:
            raise ArithmeticError("ADR mean evolution has the wrong sign")
    fine = prepare(law, p, n=2 * len(X))
    ref = solve(law, c, fine, refine=2)[:, 1:, ::2, ::2]
    diff = a[:, 1:] - ref
    err2, ref2 = np.sum(diff**2, axis=(2, 3)), np.sum(ref**2, axis=(2, 3))
    if not np.all(ref2 > 0):
        raise ArithmeticError("Degenerate reference field")
    errors = np.sqrt(err2.sum(axis=1) / ref2.sum(axis=1))
    frame_error = float(np.sqrt(err2 / ref2).max())
    if not (errors.max() < 1e-5 and frame_error < 1e-5):
        raise ArithmeticError(f"2D grid refinement failed for {law}, profile {p + 1}")
    stats.update(max_refinement_error=float(errors.max()), max_frame_error=frame_error)
    return stats
