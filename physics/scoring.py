"""Host-side polynomial scoring for the 1D and 2D physics panels.

Canonicalise an explicit numerical RHS with exact rational arithmetic before
thresholding. All field names refer to the physical coordinates of the panel.
In 1D, g and g_x denote the prescribed profile and derivative. In 2D the
optional velocity features denote only the incompressible velocity from u.
The core and E01–E03 retain their own scoring grammars.
"""

import ast
from collections import Counter
from fractions import Fraction
from itertools import chain
import math
from numbers import Real
import re

import numpy as np


_CUTOFF = Fraction(1, 10**10)
_TOL = Fraction(1, 20)
_ONE = Fraction(1)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected a real coefficient")
    value = float(value)
    if not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError("Nonfinite or oversized coefficient")
    return Fraction(str(value))


def _collect(pairs):
    """A monomial is a sorted tuple of factors, with () for constants."""
    out = {}
    for factors, weight in pairs:
        if len(factors) > 12:
            raise ValueError("Polynomial degree exceeds 12")
        key = tuple(sorted(factors, key=lambda name: (name.startswith("u"), name)))
        value = out.get(key, 0) + weight
        if abs(value) > 1e12 or value.denominator.bit_length() > 2048:
            raise ValueError("Coefficient arithmetic exceeds limit")
        out[key] = value
        if len(out) > 128:
            raise ValueError("Polynomial expansion exceeds 128 terms")
    return {key: value for key, value in out.items() if value}


def _multiply(left, right):
    return _collect((a + b, c * d) for a, c in left.items() for b, d in right.items())


def _field(axes, dimension):
    if len(axes) > 8 or (dimension == 1 and "y" in axes):
        raise ValueError("Invalid field derivative for this dimension")
    return "u_" + "".join(sorted(axes)) if axes else "u"


def _variable(name, dimension):
    if name == "pi":
        return {(): _number(math.pi)}
    if name in ("u", "u0"):
        return {("u",): _ONE}
    if re.fullmatch("u_?[xy]+", name):
        return {(_field(name[1:].lstrip("_"), dimension),): _ONE}
    if dimension == 1 and name in ("g", "g_x"):
        return {(name,): _ONE}
    if dimension == 2:
        if name in ("vx", "vy", "vx_x"):
            return {(name,): _ONE}
        if name == "vy_y":
            # Divergence-free: canonicalise the two diagonal partials together.
            return {("vx_x",): -_ONE}
    raise ValueError("Unknown field or derivative")


def _partial(name, axis, dimension):
    if name.startswith("u"):
        return _field(name[2:] + axis, dimension), 1
    if name == "g":
        return "g_x", 1
    if name == "vx" and axis == "x":
        return "vx_x", 1
    if name == "vy" and axis == "y":
        return "vx_x", -1
    raise ValueError("Unsupported derivative of a prescribed feature")


def _differentiate(poly, axes, dimension):
    if not 1 <= len(axes) <= 8 or (dimension == 1 and "y" in axes):
        raise ValueError("Invalid derivative for this dimension")
    for axis in axes:
        # Leibniz rule on each occurrence, including repeated factors.
        terms = []
        for factors, weight in poly.items():
            for i, name in enumerate(factors):
                derivative, sign = _partial(name, axis, dimension)
                terms.append((factors[:i] + (derivative,) + factors[i + 1 :], sign * weight))
        poly = _collect(terms)
    return poly


def _polynomial(node, dimension):
    if isinstance(node, ast.Constant):
        return {(): _number(node.value)}
    if isinstance(node, ast.Name):
        return _variable(node.id, dimension)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        poly = _polynomial(node.operand, dimension)
        return {k: -v for k, v in poly.items()} if isinstance(node.op, ast.USub) else poly
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        func = node.func.id
        if len(node.args) == 1:
            poly = _polynomial(node.args[0], dimension)
            if func in ("lap", "laplacian"):
                return _collect(
                    (key, value)
                    for axis in ("xx", "yy")[:dimension]
                    for key, value in _differentiate(poly, axis, dimension).items()
                )
            if re.fullmatch("d_[xy]+", func):
                return _differentiate(poly, func[2:], dimension)
        if func == "d" and len(node.args) == 3:
            field, axis, order = node.args
            if (
                isinstance(axis, ast.Constant)
                and axis.value in ("x", "y")
                and isinstance(order, ast.Constant)
                and type(order.value) is int
                and 1 <= order.value <= 8
            ):
                return _differentiate(
                    _polynomial(field, dimension), axis.value * order.value, dimension
                )
    if isinstance(node, ast.BinOp):
        left = _polynomial(node.left, dimension)
        if isinstance(node.op, ast.Pow):
            exponent = node.right
            if (
                not isinstance(exponent, ast.Constant)
                or type(exponent.value) is not int
                or not 0 <= exponent.value <= 12
            ):
                raise ValueError("Expected an integer exponent in 0..12")
            result = {(): _ONE}
            for _ in range(exponent.value):
                result = _multiply(result, left)
            return result
        if isinstance(node.op, ast.Div):
            if any(isinstance(n, ast.Name) and n.id != "pi" for n in ast.walk(node.right)):
                raise ValueError("Variable denominators are forbidden")
            divisor = _polynomial(node.right, dimension).get((), 0)
            if not divisor:
                raise ValueError("Division by zero")
            return _collect((k, v / divisor) for k, v in left.items())
        right = _polynomial(node.right, dimension)
        if isinstance(node.op, ast.Mult):
            return _multiply(left, right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = -1 if isinstance(node.op, ast.Sub) else 1
            return _collect(chain(left.items(), ((k, sign * v) for k, v in right.items())))
    raise ValueError("Unsupported equation syntax")


def _parse(text, dimension):
    if not isinstance(text, str) or not text.strip() or len(text) > 2400 or "#" in text:
        raise ValueError("Expected a nonempty expression up to 2400 characters")
    node = ast.parse(text.strip().replace("^", "**"), mode="eval")
    if sum(1 for _ in ast.walk(node)) > 420:
        raise ValueError("Expression exceeds node limit")
    return _polynomial(node.body, dimension)


def _name(factors):
    return "*".join(k if n == 1 else f"{k}^{n}" for k, n in Counter(factors).items()) or "1"


def _canonical(equation, dimension):
    if isinstance(equation, str):
        left, separator, right = equation.partition("=")
        if separator and left.strip() not in ("u_t", "ut"):
            raise ValueError("Expected u_t on the left")
        poly = _parse(right if separator else equation, dimension)
    elif isinstance(equation, dict) and 0 < len(equation) <= 128:
        terms = []
        for name, value in equation.items():
            weight = _number(value)
            terms.extend((k, weight * v) for k, v in _parse(name, dimension).items())
        poly = _collect(terms)
    else:
        raise ValueError("Expected an equation string or a nonempty coefficient map")
    return {_name(k): v for k, v in poly.items() if abs(v) >= _CUTOFF}


def _relation(expected, actual):
    """Measure only an applicable coefficient tie, independently of structure."""
    for kind, left, right, ratio in (
        ("ch_flux", "u^2*u_xx", "u*u_x^2", 2),
        ("variable_flux", "g*u_xx", "g_x*u_x", 1),
        ("isotropic_diffusion", "u_xx", "u_yy", 1),
    ):
        if left not in expected or right not in expected:
            continue
        # A true pair (q, 2*q) of binary floats can have decimal strings
        # whose exact rational expansions differ by one rounding unit.
        if not math.isclose(ratio * expected[left], expected[right], rel_tol=1e-14):
            continue
        if left not in actual or right not in actual:
            return kind, None
        a, b = ratio * actual[left], actual[right]
        return kind, 0 if float(a) == float(b) else abs(a - b) / max(abs(a), abs(b))
    return None, None


def score(truth, prediction, *, dimension, ambiguous=False, failed=False):
    """Grade one locked submission, given the host's evidence flag.

    A malformed reference is a host error. Invalid predictions, abstentions
    and failures use separate statuses. An empty effective prediction has no
    defined precision, zero recall and zero F1.
    """
    if type(dimension) is not int or dimension not in (1, 2):
        raise ValueError("Dimension must be 1 or 2")
    if not isinstance(ambiguous, (bool, np.bool_)) or not isinstance(failed, (bool, np.bool_)):
        raise ValueError("Evidence and failure flags must be booleans")
    expected = _canonical(truth, dimension)
    if not expected:
        raise ValueError("Empty reference equation")
    row = dict(
        status="failed" if failed else "abstain",
        reason=None,
        ambiguous=bool(ambiguous),
        certified_correct=False,
        overclaim=False,
        false_or_overclaim=False,
        coefficients=None,
        support_match=False,
        term_precision=None,
        term_recall=None,
        term_f1=None,
        coefficient_l2=None,
        coefficient_error=None,
        within_5pct=False,
        relation_kind=_relation(expected, {})[0],
        relation_error=None,
        relation_within_5pct=None,
    )
    if failed or prediction is None:
        return row
    try:
        actual = _canonical(prediction, dimension)
    except (ValueError, ArithmeticError, SyntaxError, RecursionError, TypeError) as exc:
        return {**row, "status": "invalid", "reason": str(exc)}
    shared = len(actual.keys() & expected.keys())
    support = actual.keys() == expected.keys()
    correct = support and all(actual[k] * expected[k] > 0 for k in expected)
    row.update(
        status="correct" if correct else "wrong",
        certified_correct=correct and not ambiguous,
        overclaim=bool(ambiguous),
        false_or_overclaim=not correct or bool(ambiguous),
        coefficients={k: float(v) for k, v in actual.items()},
        support_match=support,
        term_precision=shared / len(actual) if actual else None,
        term_recall=shared / len(expected),
        term_f1=2 * shared / (len(actual) + len(expected)),
    )
    if support:
        error = max(abs(actual[k] / expected[k] - 1) for k in expected)
        residual = math.hypot(*(float(actual[k] - v) for k, v in expected.items()))
        scale = math.hypot(*map(float, expected.values()))
        row.update(
            coefficient_l2=residual / scale, coefficient_error=float(error), within_5pct=error <= _TOL
        )
    _, gap = _relation(expected, actual)
    if gap is not None:
        row.update(relation_error=float(gap), relation_within_5pct=gap <= _TOL)
    return row
