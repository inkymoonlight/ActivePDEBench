"""Host-side scalar PDE scorer. The syntax is a bounded arithmetic AST, never executable input."""

import ast
import math
from numbers import Real

import numpy as np
from sympy.polys.domains import QQ
from sympy.polys.rings import ring


_NAMES = ["u"] + ["u_" + "x" * i for i in range(1, 9)]
_QNAME = "u/(1+k*u)"
_BASIS = _NAMES + ["sin(u)", "cos(u)", "exp(u)", "exp(-u)", _QNAME]
_RING, *_GENS = ring(",".join(_NAMES + ["S", "C", "E", "M", "Q"]), QQ)
_JETS = _GENS[:9]
_U = _JETS[0]
_S, _C, _E, _M, _Q = _GENS[9:]
_ORDERS = {s: i for i, s in enumerate(_NAMES)}
_ORDERS.update({s.replace("_", ""): i for i, s in enumerate(_NAMES)})
_ORDERS["u0"] = 0
_DERIVATIVES = {"d_" + "x" * i: i for i in range(1, 9)}
_CUTOFF = QQ(1, 10**10)
_EXCEPTIONS = (ArithmeticError, ValueError, SyntaxError, RecursionError)


def _number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or abs(value) > 1e12
    ):
        raise ValueError("Expected a finite scalar with absolute value <= 1e12")
    return QQ(str(value))


def _tree(submission):
    """Parse a string or coefficient map into one arithmetic expression."""
    if isinstance(submission, str):
        lhs, sep, rhs = submission.partition("=")
        if sep and lhs.strip() not in ("u_t", "ut"):
            raise ValueError("Use u_t = RHS")
        submission = {rhs if sep else lhs: 1}
    if not isinstance(submission, dict) or not 1 <= len(submission) <= 128:
        raise ValueError("Expected a nonempty RHS or coefficient map")
    total = ast.Constant(0)
    nodes = 0
    for text, coefficient in submission.items():
        # Widen once so QQ(str(value)) and the numerical AST see the same value.
        if isinstance(coefficient, np.generic):
            if coefficient.dtype.kind not in "iuf":
                raise ValueError("Expected a real numeric coefficient")
            coefficient = float(coefficient)
        _number(coefficient)
        if not isinstance(text, str) or len(text) > 2400 or "#" in text:
            raise ValueError("Invalid expression text")
        term = ast.parse(text.strip().replace("^", "**"), mode="eval").body
        nodes += 4 + sum(1 for _ in ast.walk(term))
        if nodes > 512:
            raise ValueError("Expression too large")
        total = ast.BinOp(total, ast.Add(), ast.BinOp(ast.Constant(coefficient), ast.Mult(), term))
    return total


def _derivative(call):
    if not isinstance(call.func, ast.Name) or call.keywords:
        raise ValueError("Expected a named operator")
    name = call.func.id
    if name in _DERIVATIVES and len(call.args) == 1:
        return _DERIVATIVES[name]
    if name == "d" and len(call.args) == 3:
        _, axis, order = call.args
        if (
            isinstance(axis, ast.Constant)
            and axis.value == "x"
            and isinstance(order, ast.Constant)
            and type(order.value) is int
            and 1 <= order.value <= 8
        ):
            return order.value
    if name in ("sin", "cos", "exp") and len(call.args) == 1:
        return 0
    raise ValueError("Unsupported function or derivative")


def _bounded(poly):
    if len(poly) > 128:
        raise ValueError("Too many monomials")
    for exps, value in poly.items():
        if sum(exps) > 12 or abs(value) > 10**12 or value.denominator.bit_length() > 2048:
            raise ValueError("Polynomial degree or coefficient size exceeded")
    return poly


def _term(exps):
    names = []
    for name, n in zip(_BASIS, exps):
        if not n:
            continue
        if name == _QNAME and (n > 1 or names):
            name = f"({name})"
        names.append(name if n == 1 else f"{name}^{n}")
    return "*".join(names) or "1"


class _Equation:
    """Exact polynomial arithmetic over a jet basis and one rational generator Q."""

    def __init__(self, submission):
        self.k = None
        self.tree = _tree(submission)
        self.poly = self._parse(self.tree)
        self.active = {_term(m): v for m, v in self.poly.items() if abs(v) >= _CUTOFF}
        self.effective_k = (
            self.k if any(m[-1] and abs(v) >= _CUTOFF for m, v in self.poly.items()) else None
        )

    def _reduced(self, p):
        # Lexicographic leading terms u*Q, S² and E*M share no generators.
        # Q = u/(1+k*u), S = sin(u), C = cos(u), E/M = exp(±u).
        if len(p) > 1024:
            raise ValueError("Intermediate polynomial too large")
        rules = [_S**2 + _C**2 - 1, _E * _M - 1]
        if self.k is not None:
            rules.insert(0, _U * _Q - (_U - _Q) / self.k)
        return _bounded(p.rem(rules))

    def _differentiate(self, p):
        if p.degree(_JETS[-1]) > 0:
            raise ValueError("Spatial derivatives stop at order 8")
        ux = _JETS[1]
        result = sum((p.diff(a) * b for a, b in zip(_JETS, _JETS[1:])), _RING.zero)
        result += ux * (p.diff(_S) * _C - p.diff(_C) * _S + p.diff(_E) * _E - p.diff(_M) * _M)
        if self.k is not None:
            result += ux * p.diff(_Q) * (1 - self.k * _Q) ** 2
        return self._reduced(result)

    def _divide(self, numerator, denominator):
        if not denominator:
            raise ValueError("Zero denominator")
        if denominator.is_ground:
            return _bounded(numerator / denominator.LC)
        constant, slope = denominator.const(), denominator.coeff(_U)
        if not constant or denominator != constant + slope * _U:
            raise ValueError("Only affine denominators with nonzero constant are supported")
        k = slope / constant
        if not _CUTOFF <= abs(k) <= 10**12:
            raise ValueError("Ill-conditioned normalized denominator")
        if 1 + 8 * k <= 0:
            raise ValueError("Denominator singular on [0, 8]")
        if self.k is not None and k != self.k:
            raise ValueError("Use at most one distinct normalized affine denominator")
        self.k = k
        return self._reduced((numerator / constant) * (1 - k * _Q))

    def _parse(self, node):
        if isinstance(node, ast.Constant):
            return _RING.ground_new(_number(node.value))
        if isinstance(node, ast.Name):
            if node.id in _ORDERS:
                return _JETS[_ORDERS[node.id]]
            if node.id == "pi":
                return _RING.ground_new(_number(math.pi))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._parse(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call):
            n = _derivative(node)
            arg = self._parse(node.args[0])
            if n:
                for _ in range(n):
                    arg = self._differentiate(arg)
                return arg
            if arg not in (_U, -_U):
                raise ValueError("Functions take u or -u")
            pos = arg == _U
            return {"sin": _S if pos else -_S, "cos": _C, "exp": _E if pos else _M}[node.func.id]
        if isinstance(node, ast.BinOp):
            left = self._parse(node.left)
            if isinstance(node.op, ast.Pow):
                rhs = node.right
                if (
                    not isinstance(rhs, ast.Constant)
                    or type(rhs.value) is not int
                    or not 0 <= rhs.value <= 12
                ):
                    raise ValueError("Only literal integer powers 0 through 12 are supported")
                value = _RING.one
                for _ in range(rhs.value):
                    value = self._reduced(value * left)
                return value
            right = self._parse(node.right)
            if isinstance(node.op, ast.Mult):
                return self._reduced(left * right)
            if isinstance(node.op, ast.Div):
                return self._divide(left, right)
            if isinstance(node.op, ast.Add):
                return _bounded(left + right)
            if isinstance(node.op, ast.Sub):
                return _bounded(left - right)
        raise ValueError("Unsupported expression syntax")

    def canonical(self):
        return dict(
            coefficients={key: float(value) for key, value in self.active.items()},
            denominator_k=float(self.effective_k) if self.effective_k is not None else None,
        )


def canonicalize(prediction):
    """Public syntax and support inspection. No truth or evaluation state is required."""
    try:
        return _Equation(prediction).canonical()
    except _EXCEPTIONS as exc:
        raise ValueError(str(exc)) from exc


def _field_jet(reference):
    x, u = reference
    if np.iscomplexobj(x) or np.iscomplexobj(u):
        raise ValueError("Reference must be real")
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    if x.ndim != 1 or x.size < 3 or u.ndim != 2 or len(u) == 0 or u.shape[1] != x.size:
        raise ValueError("Expected x[nx] and u[nfields,nx]")
    dx = x[1] - x[0]
    if not (
        np.isfinite(x).all()
        and np.isfinite(u).all()
        and dx > 0
        and np.allclose(np.diff(x), dx, rtol=1e-8, atol=0)
    ):
        raise ValueError("Expected clean data on an increasing uniform grid")
    freq = 2j * np.pi * np.fft.rfftfreq(x.size, dx)
    spec = np.fft.rfft(u, axis=-1)
    fields = [u]
    for j in range(1, 9):
        symbol = freq**j
        if j % 2 and x.size % 2 == 0:
            symbol[-1] = 0
        fields.append(np.fft.irfft(spec * symbol, n=x.size, axis=-1))
    return fields


def _product(a, b):
    return [sum(a[j] * b[n - j] for j in range(n + 1)) for n in range(len(a))]


def _direct(node, fields, order=0):
    """Evaluate the original arithmetic numerically as spatial Taylor coefficients.

    This route applies chain/product rules independently of SymPy reduction.
    It never differentiates an aliased pointwise product by FFT.
    """
    if order > 8:
        raise ValueError("Spatial derivatives stop at order 8")
    if isinstance(node, ast.Constant):
        return [float(node.value)] + [0.0] * order
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return [math.pi] + [0.0] * order
        k = _ORDERS[node.id]
        if k + order > 8:
            raise ValueError("Spatial derivatives stop at order 8")
        return [fields[k + j] / math.factorial(j) for j in range(order + 1)]
    if isinstance(node, ast.UnaryOp):
        a = _direct(node.operand, fields, order)
        return [-v for v in a] if isinstance(node.op, ast.USub) else a
    if isinstance(node, ast.Call):
        k = _derivative(node)
        a = _direct(node.args[0], fields, order + k)
        if k:
            return [a[j + k] * (math.factorial(j + k) // math.factorial(j)) for j in range(order + 1)]
        if node.func.id == "exp":
            e = [np.exp(a[0])]
            for n in range(1, order + 1):
                e.append(sum(j * a[j] * e[n - j] for j in range(1, n + 1)) / n)
            return e
        sine, cosine = [np.sin(a[0])], [np.cos(a[0])]
        for n in range(1, order + 1):
            sine.append(sum(j * a[j] * cosine[n - j] for j in range(1, n + 1)) / n)
            cosine.append(-sum(j * a[j] * sine[n - j] for j in range(1, n + 1)) / n)
        return sine if node.func.id == "sin" else cosine
    a = _direct(node.left, fields, order)
    if isinstance(node.op, ast.Pow):
        value = [1.0] + [0.0] * order
        for _ in range(node.right.value):
            value = _product(value, a)
        return value
    b = _direct(node.right, fields, order)
    if isinstance(node.op, ast.Mult):
        return _product(a, b)
    if isinstance(node.op, ast.Div):
        values = []
        for n in range(order + 1):
            values.append((a[n] - sum(b[j] * values[n - j] for j in range(1, n + 1))) / b[0])
        return values
    sign = -1 if isinstance(node.op, ast.Sub) else 1
    return [x + sign * y for x, y in zip(a, b)]


def _check(equation, fields, bounds):
    if equation.k is not None:
        k = float(equation.k)
        if min(1 + k * x for x in bounds) <= 0:
            raise ValueError("Affine denominator has a pole on the reference domain")
    if fields is None:
        return None, None
    u = fields[0]
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        raw = np.broadcast_to(_direct(equation.tree, fields)[0], u.shape)
        basis = fields + [np.sin(u), np.cos(u), np.exp(u), np.exp(-u)]
        if equation.k is not None:
            basis.append(u / (1 + float(equation.k) * u))
        canonical = np.zeros_like(u)
        for powers, weight in equation.poly.items():
            term = float(weight)
            for value, n in zip(basis, powers):
                if n:
                    term = term * value**n
            canonical += term
        error = float(np.max(abs(raw - canonical)) / max(1.0, np.max(abs(raw))))
        if not math.isfinite(error) or error > 1e-8:
            raise ValueError("Numerical cross-check of the normalized equation failed")
    return raw, error


def _support(poly):
    values = poly.active.copy()
    if poly.effective_k is not None:
        values["k"] = poly.effective_k
    return values


def score(truth, prediction, *, ambiguous=False, failed=False, reference=None, domain=(0, 8)):
    """Grade one frozen explicit RHS. Unsupported input is invalid, None denotes abstention.

    The rational saturation has a single structural term and two fitted
    parameters, the prefactor and k. Numerical closeness alone never earns a hit.
    """
    if not isinstance(ambiguous, (bool, np.bool_)) or not isinstance(failed, (bool, np.bool_)):
        raise ValueError("Evidence and failure flags must be booleans")
    target = _Equation(truth)
    if not target.active:
        raise ValueError("Empty truth")
    fields = _field_jet(reference) if reference is not None else None
    lo, hi = map(float, domain)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("Invalid reference domain")
    bounds = [min(lo, 0.0), max(hi, 8.0)]
    if fields is not None:
        bounds.extend([float(fields[0].min()), float(fields[0].max())])
    ref, _ = _check(target, fields, bounds)
    outcome = dict(
        status="failed" if failed else "abstain",
        reason=None,
        ambiguous=bool(ambiguous),
        certified_correct=False,
        overclaim=False,
        false_or_overclaim=False,
        coefficients=None,
        denominator_k=None,
        term_f1=None,
        support_match=False,
        coefficient_l2=None,
        coefficient_error=None,
        within_5pct=False,
        relation_error=None,
        relation_within_5pct=None,
        normalization_error=None,
        reference_relative_l2=None,
    )
    if failed or prediction is None:
        return outcome
    try:
        candidate = _Equation(prediction)
        estimated, error = _check(candidate, fields, bounds)
        rel = None
        if ref is not None:
            rel = float(np.linalg.norm(estimated - ref) / max(np.linalg.norm(ref), 1e-12))
            if not math.isfinite(rel):
                raise ValueError("Nonfinite field diagnostic")
    except _EXCEPTIONS as exc:
        return {**outcome, "status": "invalid", "reason": str(exc)}
    expected, actual = _support(target), _support(candidate)
    support = expected.keys() == actual.keys()
    correct = support and all(actual[k] * expected[k] > 0 for k in actual)
    shared = target.active.keys() & candidate.active.keys()
    outcome.update(
        **candidate.canonical(),
        status="correct" if correct else "wrong",
        support_match=support,
        term_f1=2 * len(shared) / (len(target.active) + len(candidate.active)),
        certified_correct=correct and not ambiguous,
        overclaim=bool(ambiguous),
        false_or_overclaim=not correct or bool(ambiguous),
        normalization_error=error,
        reference_relative_l2=rel,
    )
    if support:
        highest = max(abs(actual[k] / expected[k] - 1) for k in expected)
        delta = math.hypot(*(float(actual[k] - expected[k]) for k in expected))
        norm = math.hypot(*(float(v) for v in expected.values()))
        outcome.update(
            coefficient_error=float(highest),
            coefficient_l2=delta / norm,
            within_5pct=highest <= QQ(1, 20),
        )
    if {"u*u_xx", "u_x^2"} <= shared:
        a, b = actual["u*u_xx"], actual["u_x^2"]
        gap = abs(a - b) / max(abs(a), abs(b))
        outcome.update(relation_error=float(gap), relation_within_5pct=gap <= QQ(1, 20))
    return outcome
