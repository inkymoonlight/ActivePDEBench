"""Independent, finite-hypothesis feedback diagnostic for the trusted host.

The spectra are prescribed exactly. No numerical PDE integrator, trajectory
classification or acquisition policy is used here. See docs/feedback.md.
"""

from itertools import combinations
from numbers import Integral

import numpy as np


# Coefficients in increasing powers of z = k^2 for the *positive decay* p(z).
# B-A = 448(z-1)(z-4)(z-16), C-B = -448(z-1)(z-9)(z-16),
# D-C = 160(z-1)(z-4)(z-9). All share the same stabilizing z^4.
_NUMERATORS = (
    (179200, 0, 0, 0, 1),
    (150528, 37632, -9408, 448, 1),
    (215040, -38080, 2240, 0, 1),
    (209280, -30240, 0, 160, 1),
)
_SCALES = (4, 3, 5, 6, 7)
_DENOMINATOR = 2**20
SEED = 8197827
_TERMS = ("u", "u_xx", "u_xxxx", "u_xxxxxx", "u_xxxxxxxx")
_PARTITIONS = ("ABCD", "AB|CD", "A|BCD", "ABC|D")


def _numerator(row, k):
    return sum(a * k ** (2 * j) for j, a in enumerate(row))


def generate(p):
    """Return four possible worlds for configuration p=0..4 in private order.

    u[:,0] starts the task. u[:,1:33] contains eight shifts of each k=1..4.
    u[:,33:43] contains five-frequency test fields. Only the host sees u.
    """
    if isinstance(p, bool) or not isinstance(p, Integral) or not 0 <= p < len(_SCALES):
        raise ValueError("Expected configuration index 0 through 4")
    p = int(p)
    scale = _SCALES[p] / _DENOMINATOR
    x = 2 * np.pi * np.arange(256) / 256
    t = np.linspace(0.0, 3.0, 101)
    rng = np.random.default_rng([SEED, p])
    u = np.empty((4, 43, len(t), len(x)), dtype=np.float64)
    coefficients = []
    for row in _NUMERATORS:
        # The Fourier multiplier of d^(2j)/dx^(2j) is (-1)^j z^j.
        coefficients.append(
            {term: (-1) ** (j + 1) * a * scale for j, (term, a) in enumerate(zip(_TERMS, row)) if a}
        )

    # Store the same bytes for every pair of worlds with the same numerator.
    # Each single-mode initial field has spatial RMS 1.
    for k in range(1, 5):
        start = 0 if k == 1 else 1 + (k - 1) * 8
        stop = 1 + k * 8
        phases = rng.uniform(0, 2 * np.pi, size=(stop - start, 1))
        fields = np.sqrt(2.0) * np.sin(k * x + phases)
        groups = {}
        for world, row in enumerate(_NUMERATORS):
            groups.setdefault(_numerator(row, k), []).append(world)
        for rate, worlds in groups.items():
            decay = np.exp(-rate * scale * t)
            u[worlds, start:stop] = fields[:, None, :] * decay[None, :, None]

    # Include a fifth distinct mode in every holdout. The even-derivative
    # design matrix for all five possible terms then has full rank.
    u[:, 33:] = 0.0
    for k in range(1, 6):
        phases = rng.uniform(0, 2 * np.pi, size=(10, 1))
        fields = np.sqrt(2.0 / 5) * np.sin(k * x + phases)
        for world, row in enumerate(_NUMERATORS):
            decay = np.exp(-_numerator(row, k) * scale * t)
            u[world, 33:] += fields[:, None, :] * decay[None, :, None]
    return {"x": x, "t": t, "u": u, "coefficients": coefficients}


def _check(condition, description):
    if not condition:
        raise ArithmeticError(description)


def _stability_certificate():
    # Decompose each p(z) as a positive constant plus z^4 and nonnegative
    # multiples of squares on z >= 0. Check the polynomial identities exactly.
    from numpy.polynomial import Polynomial

    z = Polynomial([0, 1])
    positive = (
        179200 + z**4,
        448 * (z * (z - 12) ** 2 + 3 * (z - 10) ** 2 + 36) + z**4,
        560 * (2 * z - 17) ** 2 + 53200 + z**4,
        160 * (z - 8) ** 2 * (z + 16) + 480 * z + 45440 + z**4,
    )
    for row, decomposition in zip(_NUMERATORS, positive):
        _check(np.array_equal(row, decomposition.coef), "Decay certificate failed")
    return 36 * 448 * min(_SCALES) / _DENOMINATOR


def validate():
    """Return JSON-ready algebraic and array invariants, failing on mismatch."""
    lower_bound = _stability_certificate()
    rates = np.array([[_numerator(row, k) for k in range(1, 5)] for row in _NUMERATORS])
    for column, partition in enumerate(_PARTITIONS):
        labels = np.array(
            [next(i for i, g in enumerate(partition.split("|")) if w in g) for w in "ABCD"]
        )
        equal = rates[:, column, None] == rates[None, :, column]
        _check(np.array_equal(equal, labels[:, None] == labels), "Wrong response partition")

    # A fixed pair of actions has at most three distinct response vectors.
    # The root separates AB from CD. The left and right tests complete the
    # two respective branches, with four distinct leaves in total.
    max_fixed = max(len(set(zip(rates[:, i], rates[:, j]))) for i, j in combinations(range(4), 2))
    leaves = {(rates[i, 1], rates[i, 2 if i < 2 else 3]) for i in range(4)}
    _check(max_fixed == 3 and len(leaves) == 4, "Decision tree certificate failed")

    max_energy_error = 0.0
    max_spectral_error = 0.0
    for p, factor in enumerate(_SCALES):
        data = generate(p)
        u, t = data["u"], data["t"]
        coeffs = data["coefficients"]
        _check(len({frozenset(c) for c in coeffs}) == 4, "Identical structural supports")
        _check(np.isfinite(u).all(), "Non-finite field")
        for world in range(1, 4):
            _check(np.array_equal(u[0, :, 0], u[world, :, 0]), "Initial fields differ")
        _check(len(np.unique(u[0, :, 0], axis=0)) == 43, "Reused initial field")
        max_energy_error = max(max_energy_error, float(abs((u[:, :, 0] ** 2).mean(-1) - 1).max()))
        for index in range(33):
            column = max(0, (index - 1) // 8)
            for i, j in combinations(range(4), 2):
                equal = u[i, index].tobytes() == u[j, index].tobytes()
                _check(equal == (rates[i, column] == rates[j, column]), "Array partition mismatch")

        # Reconstruct independently from the returned physical coefficients
        # and Fourier transform of frame zero, including all hidden fields.
        k = np.arange(6)
        initial = np.fft.rfft(u[0, :, 0])[:, :6]
        _check(np.all(abs(initial[33:, 1:]) > 1), "Missing hidden validation mode")
        for world, coeff in enumerate(coeffs):
            symbol = sum(coeff.get(term, 0) * (-(k**2)) ** j for j, term in enumerate(_TERMS))
            _check(
                np.array_equal(symbol[1:5], -rates[world] * factor / _DENOMINATOR),
                "Coefficient convention mismatch",
            )
            spectrum = initial[:, None, :] * np.exp(t[:, None] * symbol)
            rebuilt = np.fft.irfft(spectrum, n=len(data["x"]))
            max_spectral_error = max(max_spectral_error, float(abs(rebuilt - u[world]).max()))
    _check(max_energy_error < 1e-13 and max_spectral_error < 1e-12, "Spectral check failed")
    return {
        "configurations": len(_SCALES),
        "worlds": len(_SCALES) * 4,
        "trajectories": len(_SCALES) * 4 * 43,
        "partitions_by_k": list(_PARTITIONS),
        "fixed_two_max_distinguishable": max_fixed,
        "feedback_two_leaves": len(leaves),
        "min_decay_bound": lower_bound,
        "max_initial_energy_error": max_energy_error,
        "max_spectral_reconstruction_error": max_spectral_error,
    }
