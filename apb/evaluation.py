"""Post-freeze evaluation only. Never expose its outputs to the acquisition loop."""

import numpy as np

from .design import CFG, X, spread
from .scoring import score


def _post_freeze_only(session):
    if session._phase in ("source", "validation"):
        raise PermissionError("No official scoring or holdout access in development")


def evidence(session, actions):
    """Post-freeze separability for each registered rival using acquired readings.

    Noisy independent readings accumulate in quadrature. On noise-free data,
    a probe must clear a relative numerical floor on its own. Both rules are
    monotone in the observed set, including with unequal readout sizes.
    """
    _post_freeze_only(session)
    system = session._system
    bank = session._bank
    # Initial preparations are given exactly and shared by the rival worlds.
    first = np.arange(len(session._t))[:: session._stride][1:]
    probes = [(session._start, first, np.arange(len(X))[:: session._stride])]
    for action in actions:
        probes.append((int(session._order[action]), session._frames, session._sensors))
    rule = "joint_sigma" if session._noise else "relative_rms"
    threshold = CFG["evidence"][rule]
    margins = []
    for alternative in bank.systems.values():
        if (
            alternative["group"] != system["group"]
            or alternative["profile"] != system["profile"]
            or alternative["system"] == system["system"]
        ):
            continue
        signal = 0.0
        for slot, frames, sensors in probes:
            idx = np.ix_(frames, sensors)
            shifted = slot == 50
            target = bank.reference(system["system"], shifted=shifted)[slot % 50]
            rival = bank.reference(alternative["system"], shifted=shifted)[slot % 50]
            delta = target[idx] - rival[idx]
            # Use the full prepared fluctuation. The local tail itself can be
            # arbitrarily small; dividing by that tail would amplify roundoff.
            scale = float(spread(target[0]))
            if not np.isfinite(scale) or scale <= 0:
                raise ArithmeticError("Invalid preparation scale")
            normalized_squared = float(np.sum((delta / scale) ** 2))
            if session._noise:
                signal += normalized_squared / (session._noise / 100) ** 2
            else:
                signal = max(signal, normalized_squared / delta.size)
        if not np.isfinite(signal):
            raise ArithmeticError("Invalid reference separation")
        margins.append(signal**0.5)
    nearest = min(margins, default=None)
    return dict(
        registered_alternatives=len(margins),
        tied_alternatives=sum(d == 0 for d in margins),
        unresolved_alternatives=sum(d < threshold for d in margins),
        evidence_rule=rule,
        evidence_threshold=threshold,
        nearest_pair_sigma=nearest if session._noise else None,
        nearest_pair_relative=None if session._noise else nearest,
    )


def ambiguity(session, actions):
    """Count unresolved rivals, including subthreshold nonzero differences."""
    assessment = evidence(session, actions)
    return assessment["unresolved_alternatives"], assessment["nearest_pair_sigma"]


def evaluate(session, prediction, *, failed=False):
    """One immutable observation checkpoint. Return only to the private grader."""
    actions = session.queries
    assessment = evidence(session, actions)
    # All members of a comparison share the same ten clean initial fields.
    window = session._values[-10:, 0]
    metrics = score(
        session._system["coefficients"],
        prediction,
        ambiguous=assessment["unresolved_alternatives"] > 0,
        failed=failed,
        reference=(X, window),
    )
    n_readings = len(session._frames) * len(session._sensors)
    first = (len(session._t[:: session._stride]) - 1) * len(X[:: session._stride])
    metrics.update(
        **assessment,
        family=session._system["family"],
        system=session._system["system"],
        group=session._group,
        actions=list(actions),
        purchases=len(actions),
        measured_values=first + len(actions) * n_readings,
    )
    return metrics


def _rollout_targets(session, distribution):
    _post_freeze_only(session)
    if distribution == "standard":
        return session._values[-10:]
    if distribution == "ood_ic":
        return session._bank.reference(session._system["system"], shifted=True)[1:]
    raise ValueError("Unknown rollout distribution")


def hidden_initials(session, distribution="standard"):
    return np.array(_rollout_targets(session, distribution)[:, 0], copy=True)


def rollout_errors(session, predictions, distribution="standard"):
    """10 freshly propagated fields; failed integrations remain in the denominator."""
    _post_freeze_only(session)
    targets = _rollout_targets(session, distribution)
    estimates = np.asarray(predictions)
    if estimates.shape != targets.shape or estimates.dtype.kind not in "fiu":
        raise ValueError(f"Expecting real rollouts of shape {targets.shape}")
    errors = []
    for pred, truth in zip(estimates, targets, strict=True):
        if not np.isfinite(pred).all() or not np.allclose(pred[0], truth[0], atol=1e-10, rtol=1e-7):
            errors.append(None)
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.sum((pred[1:] - truth[1:]) ** 2) / (np.sum(truth[1:] ** 2) + 1e-10)
        errors.append(float(error) if np.isfinite(error) else None)
    valid = [e for e in errors if e is not None]
    return dict(
        distribution=distribution,
        nmse=errors,
        valid=len(valid),
        planned=10,
        median_nmse=float(np.median(valid)) if valid else None,
    )
