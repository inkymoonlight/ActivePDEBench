"""Trusted v2.2 data construction. All core tasks have the same public grid."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .numerics import solve

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(__file__).with_name("config.json")
CFG = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
DATA = ROOT / "data"
FAMILY = {eq: f for f, eqs in CFG["families"].items() for eq in eqs}
X = np.arange(256) * (2 * np.pi / 256)
T = np.linspace(0, 1, 101)
STRIDE = len(X) // 32
PEDESTAL = 0.00030
PROFILES = CFG["profiles"]


def token(*parts):
    return sha256(json.dumps([CFG["seed"], *parts]).encode()).hexdigest()[:24]


def stream(*parts):
    return np.random.default_rng(int(token(*parts), 16))


def spread(u):
    """Standard deviation of the prepared field, independent of its DC level."""
    return np.std(u, axis=-1)


def wave_profile(q, scale):
    # Periodic travelling wave. 3 f^2 + f_xx - c f = constant.
    k = np.arange(1, 81)
    h = 4 * k * q**k / (1 - q ** (2 * k))
    base = np.cos(np.outer(X, k)) @ h
    c = 6 * np.mean(base**2 * np.cos(X)) / h[0] - 1
    return scale * base, float(c)


def equations(group, p):
    spec = CFG["groups"][group]
    if group == "wave":
        a = spec["a"][p]
        _, c = wave_profile(spec["q"][p], spec["scale"])
        return {"advection": {"u_x": -a * c}, "kdv": {"u*u_x": -6 * a / spec["scale"], "u_xxx": -a}}
    if group == "chaos":
        # Canonical KS on length 32 pi, duration 10, in the public coordinates.
        return {"ks": {"u*u_x": -10 / 16, "u_xx": -10 / 16**2, "u_xxxx": -10 * spec["b"][p] / 16**4}}
    d = spec["D"][p]
    if group == "decay":
        return {"heat": {"u_xx": d}, "hyperdiffusion": {"u_xxxx": -d / spec["k"][p] ** 2}}
    if group == "transport":
        return {"advdiff": {"u_x": -spec["U"][p], "u_xx": d}, "burgers": {"u*u_x": -1.0, "u_xx": d}}
    r = spec["r"][p]
    return {"linear_rd": {"u_xx": d, "u": r}, "fisher": {"u_xx": d, "u": r, "u^2": -r}}


def waveform(x, modes, rng):
    amplitudes = rng.uniform(0.35, 1.0, size=len(modes))
    phases = rng.uniform(0, 2 * np.pi, size=len(modes))
    pattern = np.sin(np.outer(x, modes) + phases) @ amplitudes
    return pattern / np.max(abs(pattern))


def translate(wave, angles):
    frequencies = np.arange(len(wave) // 2 + 1)
    spectrum = np.fft.rfft(wave)
    return np.fft.irfft(spectrum * np.exp(-1j * np.outer(angles, frequencies)), n=len(wave))


def prepare(group, p):
    """Rows 0:4 ordinary, 4:8 challenge, 8 probe prototype, 9:19 hidden."""
    rng = stream("fields", group, p)
    spec = CFG["groups"][group]
    start = rng.uniform(0, 2 * np.pi)
    pulse = np.exp(12 * (np.cos(X - start) - 1))
    initial = []
    for i in range(19):
        challenge = 4 <= i < 8
        if i == 8:
            if group == "decay":
                field = np.sin(spec["k"][p] * X + start) + 0.02 * pulse
            elif group == "wave":
                f, _ = wave_profile(spec["q"][p], spec["scale"])
                # A small pedestal changes KdV velocity, not linear transport.
                field = translate(f, [start])[0] + PEDESTAL
            elif group == "transport":
                field = spec["U"][p] - 0.005 + 0.018 * pulse
            elif group == "growth":
                field = 0.0075 * pulse
            else:
                field = 0.9 * waveform(X, np.arange(2, 20), rng)
        elif group == "decay" and challenge:
            field = rng.uniform(0.45, 1.25) * np.sin(spec["k"][p] * X + rng.uniform(0, 2 * np.pi))
        elif group == "wave" and challenge:
            f, _ = wave_profile(spec["q"][p], spec["scale"])
            field = translate(f, [rng.uniform(0, 2 * np.pi)])[0]
        elif group == "transport" and challenge:
            field = spec["U"][p] + rng.uniform(4e-5, 9e-5) * waveform(X, [1, 2], rng)
        elif group == "growth":
            level = rng.uniform(4e-6, 9e-6) if challenge else rng.uniform(0.22, 0.58)
            field = level * (1 + 0.72 * waveform(X, np.arange(1, 5), rng))
        elif group == "chaos":
            modes = [1, 2, 3] if challenge else sorted(rng.choice(np.arange(1, 21), 7, replace=False))
            strength = rng.uniform(0.02, 0.06) if challenge else rng.uniform(0.65, 1.4)
            field = strength * waveform(X, modes, rng)
        else:
            cap = 0.3 if group == "wave" else 0.65
            field = rng.uniform(0.15, cap) * waveform(X, [1, 2, 3, 4], rng)
            if group == "transport":
                field += rng.uniform(0.45, 1.15)
        initial.append(field)
    # I1/I2/I3 and P5/P6/P7 are paired test-only conditions. Share exactly
    # the ordinary first preparation to isolate the coefficient shift.
    if PROFILES[p].startswith("I"):
        initial[0] = prepare(group, p - 3)[0]
    return np.array(initial)


def generate(group, p):
    initial = prepare(group, p)
    spec = CFG["groups"][group]
    result = {}
    for eq, coeffs in equations(group, p).items():
        fields = np.empty((19, len(T), len(X)))
        slots = list(range(4)) + list(range(9, 19))
        if group == "wave":
            speed = -equations("wave", p)["advection"]["u_x"]
            for i in range(4, 9):
                v = speed
                if eq == "kdv" and i == 8:
                    v += 6 * spec["a"][p] * PEDESTAL / spec["scale"]
                fields[i] = translate(initial[i], v * T)
        elif group == "decay":
            speed = spec["D"][p] * spec["k"][p] ** 2
            fields[4:8] = initial[4:8, None, :] * np.exp(-speed * T)[None, :, None]
            slots.append(8)
        else:
            slots = list(range(19))
        fields[slots] = solve(X, T, initial[slots], coeffs, refine=12 if eq == "kdv" else 2)
        fields[:, 0] = initial
        # Translation invariance on a periodic domain: same amplitude, all
        # Fourier magnitudes identical. The sensor array stays fixed in space.
        probes = np.stack([np.roll(fields[8], i * STRIDE, axis=1) for i in range(32)])
        result[eq] = np.concatenate([fields[:8], probes, fields[9:]])
    return result


def sensor_columns(offset):
    """Continuous local coordinate indices; negative indices lie across the seam."""
    center = STRIDE * offset
    width = CFG["window_width"]
    return np.arange(width) + center - width // 2


def sensor_indices(offset):
    """Periodic array indices in left-to-right sensor order."""
    return sensor_columns(offset) % len(X)


def distances(a, b):
    """Euclidean separation in independent 1% noise and per-reading difference."""
    sigma = 0.01 * spread(a[:, 0])
    delta = a[:, 1:] - b[:, 1:]
    return np.linalg.norm(delta, axis=(1, 2)) / sigma
