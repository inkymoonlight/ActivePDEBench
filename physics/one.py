"""Periodic 1D physics panel. All reference grids use the same 2π period."""

from numbers import Integral, Real

import numpy as np

from physics.etd import weights

X = np.arange(256) * (2 * np.pi / 256)
T = np.linspace(0.0, 1.0, 101)
ROLES = ("ordinary",) * 2 + ("weak",) * 2 + ("probe",) * 32 + ("standard",) * 5 + ("ood",) * 5
SEED = 10940621
LAWS = ("ac", "adr", "ch", "vd")
_PARAMS = {
    "ac": dict(D=(0.075, 0.100, 0.050), r=(0.45, 0.60, 0.32)),
    "adr": dict(D=(0.050, 0.037, 0.068), c=(1.0, -1.6, 1.4), r=(0.32, 0.25, 0.43)),
    "ch": dict(gamma=(0.010, 0.008, 0.0125), kappa=(0.18, 0.15, 0.22)),
    "vd": dict(D=(0.035, 0.028, 0.043), b=(0.0008, 0.0007, 0.0010)),
}
_PEAK = {"ac": 0.09, "adr": 0.012, "ch": 0.044, "vd": 0.55}
_MODES = {"standard": (1, 2, 3, 4), "ood": (5, 6, 7, 8)}


def _profile(law, p):
    if law not in LAWS:
        raise ValueError("Unknown 1D mechanism")
    if isinstance(p, bool) or not isinstance(p, Integral) or p not in range(3):
        raise ValueError("Expected profile index 0, 1 or 2")


def spec(law, p, null=False):
    """A null removes only the cubic, quadratic or spatial modulation."""
    _profile(law, p)
    if not isinstance(null, bool):
        raise TypeError("null must be boolean")
    params = {k: v[p] for k, v in _PARAMS[law].items()}
    if law == "vd":
        if null:
            params["b"] = 0.0
    else:
        params["nonlinear"] = 0.0 if null else 1.0
    return params


def rhs(law, p, null=False):
    """Canonical terms of u_t. The VD law expands d_x((D+b*g)*u_x)."""
    a = spec(law, p, null)
    if law == "ac":
        coefs = {"u_xx": a["D"], "u": a["r"], "u^3": -a["r"] * a["nonlinear"]}
    elif law == "adr":
        coefs = {"u_xx": a["D"], "u_x": -a["c"], "u": a["r"], "u^2": -a["r"] * a["nonlinear"]}
    elif law == "ch":
        q = 3 * a["kappa"] * a["nonlinear"]
        coefs = {"u_xxxx": -a["gamma"], "u_xx": -a["kappa"], "u^2*u_xx": q, "u*u_x^2": 2 * q}
    else:
        coefs = {"u_xx": a["D"], "g*u_xx": a["b"], "g_x*u_x": a["b"]}
    return {k: v for k, v in coefs.items() if v != 0}


def offset(law, p):
    """All 1D systems share the same aperture crossing the periodic seam."""
    _profile(law, p)
    return 0


def g(x):
    """Known dimensionless spatial basis for both sides of every pair."""
    return (0.5 + 0.5 * np.cos(x)) ** 12


def g_x(x):
    return -6 * np.sin(x) * (0.5 + 0.5 * np.cos(x)) ** 11


def prepare(law, p, n=None):
    """Evaluate the same continuous, seeded preparations at each resolution.

    All ordinary and prediction starts use independent phases and amplitudes.
    Only the frequency band changes for out-of-distribution prediction.
    """
    _profile(law, p)
    n = len(X) if n is None else n
    if not isinstance(n, Integral) or n < 64 or n % 32:
        raise ValueError("Use at least 64 points and a multiple of 32")
    x = np.arange(n) * (2 * np.pi / n)
    rng = np.random.default_rng([SEED, LAWS.index(law), p])
    u = np.empty((len(ROLES), n))

    def wave(band):
        modes = np.asarray(_MODES[band])
        phases = rng.uniform(-np.pi, np.pi, len(modes))
        a = rng.uniform(0.5, 1.0, len(modes))
        return np.sum(a * np.cos(modes * x[:, None] + phases), axis=1) / np.sum(a)

    for i in (0, 1, *range(36, 46)):
        w = wave("ood" if i >= 41 else "standard")
        # All laws have the same mean, amplitude rule and frequency distribution.
        # Only independent phase and mode-weight draws vary between mechanisms.
        u[i] = 0.31 + 0.30 * w

    for j in range(2):
        # A small amplitude cannot hide a *linear* heterogeneous diffusion.
        # Place its challenge pulse far from the active part of g instead.
        if law == "vd":
            center = np.pi + rng.uniform(-0.13, 0.13)
            u[2 + j] = 0.7 * np.exp((12 + 2 * j) * (np.cos(x - center) - 1))
        else:
            w = wave("standard")
            if law == "adr":
                u[2 + j] = (6e-6, 9e-6)[j] * (1 + 0.8 * w)
            elif law == "ch":
                u[2 + j] = (0.0015, 0.002)[j] * w
            else:
                u[2 + j] = (0.006, 0.009)[j] * w

    center = rng.uniform(0, 2 * np.pi)
    probe = _PEAK[law] * np.exp(12 * (np.cos(x - center) - 1))
    if law == "adr":
        probe += 1e-5
    for j in range(32):
        u[4 + j] = np.roll(probe, j * (n // 32))
    return u


def _validate(law, a, initial, refine):
    if law not in LAWS or not isinstance(a, dict) or set(a) != set(spec(law, 0)):
        raise ValueError("Unknown law or invalid coefficient keys")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) for v in a.values()):
        raise ValueError("Require finite real coefficients")
    if a.get("nonlinear", 0) not in (0, 1):
        raise ValueError("Invalid nonlinear switch")
    if law == "ch":
        if min(a["gamma"], a["kappa"]) <= 0:
            raise ValueError("Require positive fourth-order damping and phase mobility")
    elif min(a["D"], a["D"] + a.get("b", 0)) <= 0:
        raise ValueError("Require strictly positive diffusivity")
    if not isinstance(refine, Integral) or isinstance(refine, bool) or refine < 1:
        raise ValueError("refine must be a positive integer")
    y = np.asarray(initial)
    if y.ndim != 2 or not len(y) or y.shape[-1] < 64 or y.shape[-1] % 2:
        raise ValueError("Expected (batch, even nx) with at least 64 cells")
    if y.dtype.kind not in "iuf" or not np.isfinite(y).all():
        raise ValueError("Expected finite real fields")
    return y.astype(np.float64, copy=False)


def _integrate(law, a, y, refine):
    """Galerkin projection with |k| < nx/2 and ETDRK4 time stepping."""
    n = y.shape[-1]
    retained = n // 2
    k = np.arange(retained, dtype=float)
    if law == "ch":
        linear = a["kappa"] * k**2 - a["gamma"] * k**4
    elif law == "vd":
        # Split about the midpoint of the diffusivity range. The remaining
        # divergence term and CH nonlinearity have exactly zero mean.
        linear = -(a["D"] + a["b"] / 2) * k**2
    else:
        linear = a["r"] - a["D"] * k**2 - 1j * a.get("c", 0) * k

    out = np.empty((len(y), len(T), n), dtype=np.float64)
    out[:, 0] = y
    z = np.fft.rfft(y, norm="forward")[:, :retained]
    if not a.get("nonlinear", a.get("b")):
        for i, t in enumerate(T[1:], 1):
            out[:, i] = np.fft.irfft(z * np.exp(t * linear), n=n, norm="forward")
        return out

    # Double padding excludes aliasing even for the cubic terms. For VD, a
    # product with g has a maximum extra frequency of 12.
    if law == "vd":
        anomaly = a["b"] * (g(np.arange(2 * n) * np.pi / n) - 0.5)
        ik = 1j * k

        def nonlin(v):
            ux = np.fft.irfft(ik * v, n=2 * n, norm="forward")
            return ik * np.fft.rfft(anomaly * ux, norm="forward")[:, :retained]
    else:
        factor = -a["kappa"] * k**2 if law == "ch" else -a["r"]

        def nonlin(v):
            u = np.fft.irfft(v, n=2 * n, norm="forward")
            product = u * u if law == "adr" else u * u * u
            return factor * np.fft.rfft(product, norm="forward")[:, :retained]

    steps = (4 if law == "ch" else 2) * refine
    e, half, q, f1, f2, f3 = weights(linear, T[1] / steps)
    for i in range(1, len(T)):
        for _ in range(steps):
            n0 = nonlin(z)
            first = half * z + q * n0
            na = nonlin(first)
            nb = nonlin(half * z + q * na)
            nc = nonlin(half * first + q * (2 * nb - n0))
            z = e * z + f1 * n0 + 2 * f2 * (na + nb) + f3 * nc
        out[:, i] = np.fft.irfft(z, n=n, norm="forward")
    return out


def solve(law, params, initial, refine=1):
    """Return (batch, time, x), preserving time zero. No amplitude clipping."""
    y = _validate(law, params, initial, refine)
    # The public build uses a rotation shortcut only for actual translates
    # under spatially homogeneous laws. VD requires separate integrations.
    step = y.shape[-1] // 32
    rotate = (
        refine == 1
        and law != "vd"
        and len(y) == 46
        and y.shape[-1] % 32 == 0
        and all(np.array_equal(y[4 + j], np.roll(y[4], j * step)) for j in range(32))
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if rotate:
            v = _integrate(law, params, y[[*range(5), *range(36, 46)]], refine)
            probes = np.stack([np.roll(v[4], j * step, axis=-1) for j in range(32)])
            out = np.concatenate([v[:4], probes, v[5:]])
        else:
            out = _integrate(law, params, y, refine)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite trajectory")
    return out


def check(law, p, null, values):
    """Validate every row against a 512-point solve with doubled internal steps."""
    params = spec(law, p, null)
    if values.shape != (len(ROLES), len(T), len(X)) or values.dtype != np.float64:
        raise ValueError("Unexpected trajectory format")
    if not np.isfinite(values).all() or not np.array_equal(values[:, 0], prepare(law, p)):
        raise ValueError("Invalid field or changed initial condition")
    fine = solve(law, params, prepare(law, p, 2 * len(X)), refine=2)[:, :, ::2]
    error = np.linalg.norm(fine - values, axis=(1, 2)) / np.linalg.norm(fine, axis=(1, 2))
    maximum = float(np.max(error))
    if not maximum < 1e-5:
        raise ArithmeticError(f"{law} failed refinement with relative error {maximum:g}")
    report = {"max_refinement_error": maximum}
    if law in ("ch", "vd"):
        drift = float(np.max(np.abs(values.mean(axis=-1) - values[:, :1].mean(axis=-1))))
        if drift >= 1e-10:
            raise ArithmeticError("Mean conservation failed")
        report["max_mean_drift"] = drift
    if law == "vd":
        lower = float(np.min(params["D"] + params["b"] * g(X)))
        if lower <= 0:
            raise ArithmeticError("Diffusion lost positivity")
        report["min_diffusivity"] = lower
    if law in ("ch", "vd"):
        # CH dissipates free energy, even while low modes may amplify. Its
        # linearization omits the quartic term. VD dissipates field variance.
        if law == "ch":
            k = np.arange(len(X) // 2 + 1)
            ux = np.fft.irfft(1j * k * np.fft.rfft(values))
            potential = -0.5 * values**2
            if not null:
                potential += 0.25 * (values * values) ** 2
            energy = (0.5 * params["gamma"] * ux**2 + params["kappa"] * potential).mean(-1)
        else:
            energy = values.var(axis=-1)
        increase = max(0.0, float(np.max(np.diff(energy, axis=1))))
        if increase > 1e-10:
            raise ArithmeticError("Dissipation check failed")
        report["max_energy_increase"] = increase
    if law == "adr" and values.min() <= 0:
        raise ArithmeticError("ADR concentration must stay positive")
    return report
