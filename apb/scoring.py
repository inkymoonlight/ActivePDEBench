"""Score a frozen prediction in physical units. Host use only.

The parser applies product rules and rejects variable denominators
before simplification. The primary test is
sign and support at an absolute coefficient cutoff. The two contribution tests
are sensitivity checks on the same clean, uniform, periodic holdout. Their RMS
values depend on the chosen fields and on the resolved spatial frequencies.
These diagnostics neither certify uniqueness nor test future simulation error.
"""

import ast
import math
from collections import Counter
from fractions import Fraction
from numbers import Real

import numpy as np


MIN_COEFFICIENT = 1e-10
_CUTOFF = Fraction(str(MIN_COEFFICIENT))
_ORDER_NAMES = ["u"] + ["u_" + "x" * i for i in range(1, 9)]
_ORDERS = {name: i for i, name in enumerate(_ORDER_NAMES)}
_ORDERS.update({name.replace("_", ""): i for name, i in _ORDERS.items()})
_ORDERS["u0"] = 0  # Scalar A1 observations use the channel name u0.
_DERIVATIVES = {"d_" + "x" * i: i for i in range(1, 9)}


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected a real numeric coefficient")
    if not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError("Nonfinite or oversized coefficient")
    return Fraction(str(value))


def _collect(pairs):
    # A product u*u*u_xx has derivative orders (0, 0, 2). The constant is ().
    result = {}
    for factors, coefficient in pairs:
        if len(factors) > 12 or (factors and factors[-1] > 8):
            raise ValueError("Polynomial degree or derivative order exceeds limit")
        value = result.get(factors, 0) + coefficient
        if abs(value) > 1e12 or value.denominator.bit_length() > 2048:
            raise ValueError("Coefficient arithmetic exceeds limit")
        result[factors] = value
        if len(result) > 128:
            raise ValueError("Polynomial expansion exceeds limit")
    return {factors: value for factors, value in result.items() if value}


def _multiply(left, right):
    return _collect((tuple(sorted(a + b)), c * d) for a, c in left.items() for b, d in right.items())


def _differentiate(poly, order):
    for _ in range(order):
        # Leibniz rule: differentiate each factor once and collect duplicates.
        poly = _collect(
            (tuple(sorted(factors[:i] + (k + 1,) + factors[i + 1 :])), coeff)
            for factors, coeff in poly.items()
            for i, k in enumerate(factors)
        )
    return poly


def _polynomial(node):
    if isinstance(node, ast.Constant):
        return {(): _number(node.value)}
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return {(): _number(math.pi)}
        if node.id in _ORDERS:
            return {(_ORDERS[node.id],): Fraction(1)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        poly = _polynomial(node.operand)
        if isinstance(node.op, ast.USub):
            return {key: -v for key, v in poly.items()}
        return poly
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name in _DERIVATIVES and len(node.args) == 1:
            return _differentiate(_polynomial(node.args[0]), _DERIVATIVES[name])
        if name == "d" and len(node.args) == 3:
            field, axis, order = node.args
            if (
                isinstance(axis, ast.Constant)
                and axis.value == "x"
                and isinstance(order, ast.Constant)
                and type(order.value) is int
                and 1 <= order.value <= 8
            ):
                return _differentiate(_polynomial(field), order.value)
    if isinstance(node, ast.BinOp):
        left = _polynomial(node.left)
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            if (
                not isinstance(exponent, ast.Constant)
                or type(exponent.value) is not int
                or not 0 <= exponent.value <= 12
            ):
                raise ValueError("Powers must be literal integers from 0 through 12")
            result = {(): Fraction(1)}
            for _ in range(exponent.value):
                result = _multiply(result, left)
            return result
        if isinstance(node.op, ast.Div):
            # Check the original syntax before cancellation (including u/u).
            if any(isinstance(n, ast.Name) and n.id != "pi" for n in ast.walk(node.right)):
                raise ValueError("Variable denominators are forbidden")
            divisor = _polynomial(node.right).get((), 0)
            if not divisor:
                raise ValueError("Division by zero")
            return _collect((key, value / divisor) for key, value in left.items())
        right = _polynomial(node.right)
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = -1 if isinstance(node.op, ast.Sub) else 1
            terms = list(left.items())
            terms.extend((k, sign * v) for k, v in right.items())
            return _collect(terms)
    raise ValueError("Unsupported equation syntax")


def _parse(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 2400 or "#" in text:
        raise ValueError("Expected a nonempty expression up to 2400 characters")
    node = ast.parse(text.strip().replace("^", "**"), mode="eval")
    if sum(1 for _ in ast.walk(node)) > 420:
        raise ValueError("Expression exceeds node limit")
    return _polynomial(node.body)


def _name(factors):
    terms = []
    for order, power in Counter(factors).items():
        name = _ORDER_NAMES[order]
        terms.append(name if power == 1 else f"{name}^{power}")
    return "*".join(terms) or "1"


def _canonical(equation):
    """Combine algebraically equal monomials without dropping tiny coefficients."""
    if isinstance(equation, dict) and 0 < len(equation) <= 128:
        terms = []
        for term, value in equation.items():
            weight = _number(value)
            terms.extend((key, weight * factor) for key, factor in _parse(term).items())
        poly = _collect(terms)
    elif isinstance(equation, str):
        lhs, separator, rhs = equation.partition("=")
        if separator and lhs.strip() not in ("u_t", "ut"):
            raise ValueError("The left-hand side must be u_t")
        poly = _parse(rhs if separator else equation)
    else:
        raise ValueError("Supply a nonempty coefficient map or an equation string")
    return poly


def _coefficients(poly):
    return {_name(factors): float(value) for factors, value in poly.items()}


def _signed_match(expected, actual):
    return expected.keys() == actual.keys() and all(expected[k] * actual[k] > 0 for k in expected)


def _term_scales(reference, terms):
    """RMS of each distinct monomial on one reference window, in physical coordinates."""
    x, u = reference
    if np.iscomplexobj(x) or np.iscomplexobj(u):
        raise ValueError("Expected a real reference window")
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    if x.ndim != 1 or len(x) < 2 or u.ndim != 2 or not len(u) or u.shape[1] != len(x):
        raise ValueError("Reference shapes must be (nx,) and (nt, nx)")
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite reference data")
    spacing = (x[-1] - x[0]) / (len(x) - 1)
    if spacing <= 0 or not np.allclose(np.diff(x), spacing, atol=0, rtol=1e-8):
        raise ValueError("Reference x must be increasing and uniform")

    # The host supplies one full period without repeating its endpoint.
    derivatives = {0: u}
    spectrum = np.fft.rfft(u, axis=1)
    frequency = 2j * np.pi * np.fft.rfftfreq(len(x), spacing)
    orders = {i for factors in terms for i in factors}
    for order in orders - {0}:
        multiplier = frequency**order
        if order % 2 and len(x) % 2 == 0:
            multiplier[-1] = 0  # An odd derivative of the Nyquist cosine is zero at grid nodes.
        derivatives[order] = np.fft.irfft(spectrum * multiplier, n=len(x), axis=1)

    rms = {}
    for factors in terms:
        values = 1.0
        for order in factors:
            values = values * derivatives[order]
        rms[factors] = float(np.sqrt(np.mean(np.square(values))))
    return rms


def _ratios(poly, scales):
    weights = {k: float(abs(v)) * scales[k] for k, v in poly.items()}
    if not all(math.isfinite(v) for v in weights.values()):
        raise ValueError("Nonfinite reference contribution")
    peak = max(weights.values(), default=0.0)
    return {k: v / peak if peak else 0.0 for k, v in weights.items()}


def _contribution_checks(reference, expected, actual):
    # Compute both sides from untrimmed expressions. Neither side borrows the
    # cutoff denominator or set of permitted terms from the other.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scales = _term_scales(reference, expected.keys() | actual.keys())
        target = _ratios(expected, scales)
        guess = _ratios(actual, scales)

    def matches(cutoff):
        left = {k: v for k, v in expected.items() if target[k] >= cutoff}
        right = {k: v for k, v in actual.items() if guess[k] >= cutoff}
        if not left:  # An unexcited reference carries no evidence of equivalence.
            return None
        return _signed_match(left, right)

    return dict(
        contribution_1e6=matches(1e-6),
        contribution_1e4=matches(1e-4),
        contribution_ratios={"truth": _coefficients(target), "prediction": _coefficients(guess)},
    )


def score(truth, prediction, *, ambiguous=False, failed=False, reference=None):
    """Evaluate one decision. A wrong or unjustified unique answer counts at most once.

    ambiguous refers to *the currently observed evidence*, not the starting
    task after new experiments. None means an explicit abstention unless failed.
    Only valid equations are unique submissions. Malformed answers and failed
    executions stay in the planned denominator. An invalid reference is a host error.
    """
    full_truth = _canonical(truth)
    expected = {k: v for k, v in full_truth.items() if abs(v) >= _CUTOFF}
    if not expected:
        raise ValueError("Empty reference equation")
    if not isinstance(ambiguous, (bool, np.bool_)) or not isinstance(failed, (bool, np.bool_)):
        raise ValueError("ambiguous and failed must be booleans")
    outcome = dict(
        status="failed" if failed else "abstain",
        ambiguous=bool(ambiguous),
        certified_correct=False,
        overclaim=False,
        false_or_overclaim=False,
        term_f1=None,
        coefficient_error=None,
        coefficient_l2=None,
        coefficients=None,
        all_coefficients=None,
        support_match=False,
        within_5pct=False,
        reason=None,
        contribution_1e6=None,
        contribution_1e4=None,
        contribution_ratios=None,
    )
    if failed or prediction is None:
        return outcome
    try:
        full_prediction = _canonical(prediction)
    except (ValueError, ArithmeticError, SyntaxError, RecursionError) as exc:
        return {**outcome, "status": "invalid", "reason": str(exc)}

    actual = {k: v for k, v in full_prediction.items() if abs(v) >= _CUTOFF}
    shared = expected.keys() & actual.keys()
    support = expected.keys() == actual.keys()
    correct = _signed_match(expected, actual)
    outcome.update(
        status="correct" if correct else "wrong",
        certified_correct=correct and not ambiguous,
        overclaim=bool(ambiguous),
        false_or_overclaim=not correct or bool(ambiguous),
        support_match=support,
        term_f1=2 * len(shared) / (len(expected) + len(actual)),
        coefficients=_coefficients(actual),
        all_coefficients=_coefficients(full_prediction),
    )
    if support:
        error = max(abs(actual[k] / expected[k] - 1) for k in expected)
        residual = math.hypot(*(float(actual[k] - v) for k, v in expected.items()))
        scale = math.hypot(*map(float, expected.values()))
        outcome.update(
            coefficient_error=float(error),
            coefficient_l2=residual / scale,
            within_5pct=error <= Fraction(1, 20),
        )
    if reference is not None:
        outcome.update(_contribution_checks(reference, full_truth, full_prediction))
    return outcome


_STATUSES = ("correct", "wrong", "invalid", "failed", "abstain")


def _summary(rows, planned):
    if type(planned) is not int or planned < len(rows):
        raise ValueError("Planned count must cover all recorded trials")
    observed = Counter(row["status"] for row in rows)
    if observed.keys() - set(_STATUSES):
        raise ValueError("Unknown score status")
    counts = {name: observed[name] for name in _STATUSES}
    counts["unrun"] = planned - len(rows)
    submitted = counts["correct"] + counts["wrong"]
    certified = sum(row["certified_correct"] for row in rows)
    overclaims = sum(row["overclaim"] for row in rows)
    unsafe = sum(row["false_or_overclaim"] for row in rows)
    if certified + unsafe != submitted:
        raise ValueError("Inconsistent decision counts")

    def rate(n):
        return n / planned if planned else None

    return dict(
        planned=planned,
        counts=counts,
        submitted=submitted,
        coverage=rate(submitted),
        raw_correct_rate=rate(counts["correct"]),
        certified_correct=certified,
        certified_correct_rate=rate(certified),
        overclaim=overclaims,
        overclaim_rate=rate(overclaims),
        false_or_overclaim=unsafe,
        false_or_overclaim_rate=rate(unsafe),
        risk=unsafe / submitted if submitted else None,
        abstain_rate=rate(counts["abstain"]),
    )


_MACRO_RATES = ("raw_correct_rate", "certified_correct_rate", "coverage", "false_or_overclaim_rate")


def _mean_rates(items):
    return {key: math.fsum(item[key] for item in items) / len(items) for key in _MACRO_RATES}


def _family_rates(rows, planned, quotas):
    if quotas is None and not any("family" in r or "system" in r for r in rows):
        return {}, None  # Plain score() results have no physical instance metadata.
    groups = {}
    for row in rows:
        if not row.get("family") or not row.get("system"):
            raise ValueError("Each tagged trial requires both family and system")
        groups.setdefault((row["family"], row["system"]), []).append(row)
    if quotas is None:
        if planned != len(rows):
            raise ValueError("Provide planned_by_system to allocate unrun trials")
        quotas = {key: len(items) for key, items in groups.items()}
    if not groups.keys() <= quotas.keys() or sum(quotas.values()) != planned:
        raise ValueError("Instance quotas must cover every trial and sum to planned")
    families = {family for family, system in quotas}
    if "seq" in families and len(families) > 1:
        raise ValueError("Score sequential and core tasks separately")
    if not families <= {"F1", "F2", "F3", "F4", "seq"}:
        raise ValueError("Unknown family")
    if len({system for family, system in quotas}) != len(quotas):
        raise ValueError("Each system must belong to exactly one family")

    instances = {}
    for key, count in quotas.items():
        summary = _summary(groups.get(key, []), count)
        instances.setdefault(key[0], []).append(summary)
    if not instances or "seq" in families:
        return {}, None
    by_family = {}
    for family, items in instances.items():
        by_family[family] = dict(
            systems=len(items), planned=sum(item["planned"] for item in items), **_mean_rates(items)
        )
    macro = dict(
        families=len(by_family),
        systems=len(quotas),
        planned=planned,
        **_mean_rates(by_family.values()),
    )
    return by_family, macro


def summarize(rows, *, planned=None, planned_ambiguous=None, planned_by_system=None):
    """One final score per scheduled trial in a single arm and budget checkpoint.

    A tagged core run gets equal weight per system within family, then per family.
    For missing trials specify planned_ambiguous and the complete instance quotas
    as planned_by_system={"F1": {"heat_P1": 5, ...}, ...}, including unrun systems.
    Untagged runs need the total planned count instead. Never mix seq and core.
    Risk is conditional on a valid submission. All other rates divide by the
    planned count in the given stratum. A zero denominator yields JSON null.
    """
    rows = list(rows)
    strict = [r for r in rows if r["ambiguous"]]
    ordinary = [r for r in rows if not r["ambiguous"]]
    quotas = None
    if planned_by_system is not None:
        quotas = {}
        for family, counts in planned_by_system.items():
            if not counts:
                raise ValueError("Empty family quota")
            for system, n in counts.items():
                if not system or type(n) is not int or n <= 0:
                    raise ValueError("Specify a positive integer quota per system")
                quotas[family, system] = n
    if planned is None:
        planned = len(rows) if quotas is None else sum(quotas.values())
    if planned_ambiguous is None:
        if planned != len(rows):
            raise ValueError("Specify planned_ambiguous to allocate unrun trials")
        planned_ambiguous = len(strict)
    by_family, macro = _family_rates(rows, planned, quotas)
    return {
        "overall": _summary(rows, planned),
        "ambiguous": _summary(strict, planned_ambiguous),
        "non_ambiguous": _summary(ordinary, planned - planned_ambiguous),
        "by_family": by_family,
        "family_macro": macro,
    }
