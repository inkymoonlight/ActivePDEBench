"""Private OOD-IC fields. Row 0 is a discovery input. Rows 1–10 are rollout holdouts."""

import numpy as np

from .design import CFG, PROFILES, T, X, equations, prepare, stream, waveform
from .numerics import solve


MODES = (1, 2, 5, 6)
_REFINEMENT = {"kdv": 12, "ks": 4}


def prepare_shift(group, profile):
    """The two members of a matched pair share the same independent IC stream."""
    if group not in CFG["groups"] or profile not in PROFILES:
        raise ValueError("Unknown group or physical profile")
    rng = stream("ood-ic", group, profile)
    initial = []
    for _ in range(11):
        pattern = waveform(X, MODES, rng)
        # Preserve the ordinary level and amplitude laws. Only the band changes.
        if group == "growth":
            field = rng.uniform(0.22, 0.58) * (1 + 0.72 * pattern)
        elif group == "chaos":
            field = rng.uniform(0.65, 1.4) * pattern
        else:
            field = rng.uniform(0.15, 0.3 if group == "wave" else 0.65) * pattern
            if group == "transport":
                field += rng.uniform(0.45, 1.15)
        initial.append(field)
    return np.array(initial)


def solve_shift(eq, initial, coeffs):
    """Forward simulation on the canonical grid, with no updates to the equation."""
    return solve(X, T, initial, coeffs, refine=_REFINEMENT.get(eq, 2))


def _band(initial):
    spectrum = np.abs(np.fft.rfft(initial, axis=1)[:, 1:])
    relative = spectrum / np.maximum(spectrum.max(axis=1, keepdims=True), np.finfo(float).tiny)
    mask = np.zeros(relative.shape[1], dtype=bool)
    mask[np.array(MODES) - 1] = True
    in_band = np.all((relative > 1e-10) == mask, axis=1)
    return in_band, relative[:, mask].min(), relative[:, ~mask].max()


def validate_shift(group, profile, eq, coeffs, u):
    """Check distribution separation and convergence for all eleven frozen records."""
    index = PROFILES.index(profile)
    if eq not in CFG["groups"][group]["equations"] or coeffs != equations(group, index)[eq]:
        raise ValueError("OOD-IC must preserve the source equation and coefficients")
    if u.shape != (11, len(T), len(X)) or not np.isfinite(u).all():
        raise ValueError("Invalid OOD-IC trajectories")
    initial = u[:, 0]
    if not np.array_equal(initial, prepare_shift(group, profile)):
        raise ValueError("Unexpected OOD-IC preparation")
    if len(np.unique(initial, axis=0)) != 11:
        raise ValueError("Repeated discovery or prediction field")

    selected, strength, leakage = _band(initial)
    if not selected.all() or strength < 0.34:
        raise ValueError("Spectral gap or minimum mode amplitude violated")
    # Check this profile's ordinary, challenge and hidden starts.
    # The 32 shifts of the common probe prototype have identical Fourier support.
    if _band(prepare(group, index))[0].any():
        raise ValueError("Ordinary and shifted spectra overlap")
    if group == "growth" and (u.min() <= 0 or (eq == "fisher" and u.max() > 1 + 1e-12)):
        raise ValueError("Concentration left the allowed range")
    if group != "growth" and np.ptp(u.mean(axis=2), axis=1).max() > 1e-9:
        raise ValueError("Periodic mass drift")

    # Exact interpolation of the four input harmonics, without rerolling the phases.
    fine_x = np.arange(2 * len(X)) * np.pi / len(X)
    coefficients = np.fft.rfft(initial, norm="forward", axis=1)[:, : max(MODES) + 1]
    refined = np.fft.irfft(coefficients, n=len(fine_x), norm="forward", axis=1)
    reference = solve(fine_x, T, refined, coeffs, refine=2 * _REFINEMENT.get(eq, 2))[:, :, ::2]
    errors = np.linalg.norm(reference - u, axis=(1, 2)) / np.linalg.norm(reference, axis=(1, 2))
    if not errors.max() < 1e-5:
        raise ArithmeticError(f"{eq} {profile} OOD-IC resolution check failed: {errors.max()}")
    return dict(
        checked=len(u),
        modes=",".join(map(str, MODES)),
        min_band_gap=float(strength),
        max_outside_band=float(leakage),
        max_rel_l2=float(errors.max()),
        min_value=float(u.min()),
        max_value=float(u.max()),
    )
