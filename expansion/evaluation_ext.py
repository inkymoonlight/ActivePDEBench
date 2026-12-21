"""Trusted post-freeze decisions. No scores are returned to discovery methods."""

from collections import Counter, defaultdict
from math import fsum

import numpy as np

from expansion.design_ext import CFG, HOLDOUT, T, X
from expansion.operator_protocol import audit_arm
from expansion.scoring_ext import score


def _frozen(session):
    if session._system["profile"] == "P1":
        raise PermissionError("P1 is restricted to interface development without official scoring")


def evidence(session, actions=None):
    """Joint distance to the nearest registered counterfactual, on acquired data only."""
    _frozen(session)
    prefix = session.queries
    if actions is None:
        actions = prefix
    if tuple(actions) != prefix[: len(actions)]:
        raise ValueError("Evidence must use a purchased prefix")
    seen = [(session._task["start"], np.s_[1:, :])]
    for i in actions:
        seen.append((int(session._order[i]), np.ix_(session._frames, session._columns)))
    rule = "joint_sigma" if session._noise else "relative_rms"
    threshold = CFG["evidence"][rule]
    margins = {}
    for key, world in session._bank.systems.items():
        if session._task["system"] == key or session._system["cluster"] != world["cluster"]:
            continue
        rival = session._bank.reference(key)
        magnitude = 0.0
        for slot, window in seen:
            known = session._values[slot]
            sigma0 = float(known[0].std())
            deviation = (known[window] - rival[slot][window]) / sigma0
            power = float(np.sum(deviation**2))
            if session._noise:
                magnitude += power / (session._noise / 100) ** 2
            else:
                magnitude = max(magnitude, power / deviation.size)
        if not np.isfinite(magnitude):
            raise ArithmeticError("Invalid reference evidence")
        margins[key] = magnitude**0.5
    nearest = min(margins.values())
    return dict(
        ambiguous=nearest < threshold,
        registered_alternatives=len(margins),
        unresolved_alternatives=sum(m < threshold for m in margins.values()),
        tied_alternatives=sum(m == 0.0 for m in margins.values()),
        nearest_pair_sigma=nearest if session._noise else None,
        nearest_pair_relative=None if session._noise else nearest,
        evidence_rule=rule,
        evidence_threshold=threshold,
        rival_margins=margins,
    )


def _budget_key(budget_cap, checkpoint, purchases, stopped_early):
    """Keep acquisition limits, nominal checkpoints and paid counts distinct."""
    if type(budget_cap) is not int or type(checkpoint) is not int or type(purchases) is not int:
        raise ValueError("Budgets and purchases must be integer counts")
    if type(stopped_early) is not bool or not 0 <= purchases <= checkpoint <= budget_cap:
        raise ValueError("Inconsistent acquisition counts")
    if (purchases < checkpoint) != stopped_early:
        raise ValueError("A shorter prefix requires an explicit early stop at a named checkpoint")
    return budget_cap, checkpoint


def evaluate(
    session, prediction, *, failed=False, arm=None, events=None, checkpoint=None, stopped_early=False
):
    """Evaluate the locked terminal submission. Supply paired arm and event log for ablations."""
    actions = session.queries
    if checkpoint is None:
        checkpoint = len(actions)
    _budget_key(session._budget, checkpoint, len(actions), stopped_early)
    margins = evidence(session, actions)
    group = session._task["group"]
    # Standard holdout preparations are identical across all matched worlds.
    reference = (X, session._values[HOLDOUT["standard"], 0])
    raw_score = score(
        session._system["rhs"],
        prediction,
        failed=failed,
        ambiguous=margins["ambiguous"],
        reference=reference,
        domain=(-8, 8) if group == "E03" else (0, 8),
    )
    record = {**raw_score, **margins}
    record.update(
        group=group,
        system=session._task["system"],
        kind=session._task["kind"],
        pair=session._task["pair"],
        role=session._task["role"],
        split=session._split,
        budget_cap=session._budget,
        budget=checkpoint,
        stopped_early=stopped_early,
        actions=list(actions),
        purchases=len(actions),
        noise_percent=session._noise,
        measured_values=(len(T) - 1) * len(X)
        + len(actions) * len(session._columns) * len(session._frames),
    )
    if arm is not None or events is not None:
        if arm is None:
            raise ValueError("An audit requires a registered arm")
        record["arm"] = arm
        record["audit"] = audit_arm(
            arm,
            events,
            final_terms=record["coefficients"] or {},
            status=record["status"],
            overclaim=record["overclaim"],
            is_null=session._task["kind"] != "positive",
            strict=False,
        )
        audit = record["audit"]
        record["outside_catalog_terms"] = audit["outside_catalog_terms"]
        record["policy_violation"] = audit["policy_violation"]
        if record["policy_violation"]:
            # Preserve the raw mathematical judgement for diagnosis only.
            record["raw_score"] = raw_score
            record.update(
                score(session._system["rhs"], None, failed=True, ambiguous=record["ambiguous"])
            )
            record["reason"] = audit["policy_reason"]
    return record


def _targets(session, distribution):
    _frozen(session)
    if distribution not in HOLDOUT:
        raise ValueError("Expected standard or ood_amplitude")
    return session._values[HOLDOUT[distribution]]


def hidden_initials(session, distribution="standard"):
    return np.array(_targets(session, distribution)[:, 0], copy=True)


def rollout_errors(session, predictions, distribution="standard"):
    targets = _targets(session, distribution)
    estimates = np.asarray(predictions)
    if estimates.shape != targets.shape or estimates.dtype.kind not in "fiu":
        raise ValueError(f"Expected real trajectories of shape {targets.shape}")
    errors = []
    for y, truth in zip(estimates, targets, strict=True):
        if not np.isfinite(y).all() or not np.allclose(y[0], truth[0], atol=1e-10, rtol=1e-7):
            errors.append(None)
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            err = np.sum((y[1:] - truth[1:]) ** 2) / (np.sum(truth[1:] ** 2) + 1e-10)
        errors.append(float(err) if np.isfinite(err) else None)
    valid = [e for e in errors if e is not None]
    return dict(
        distribution=distribution,
        nmse=errors,
        planned=len(errors),
        valid=len(valid),
        median_nmse=float(np.median(valid)) if valid else None,
    )


def _stratum(record):
    purchases = record["purchases"]
    actions = record["actions"]
    if len(actions) != purchases or len(set(actions)) != purchases:
        raise ValueError("Purchase count does not match the distinct action prefix")
    # Older rows did not store a cap or an explicit checkpoint. Treat their
    # paid count as the checkpoint, never pool them with a new-format run.
    budget = record.get("budget", purchases)
    cap = record.get("budget_cap", budget)
    _budget_key(cap, budget, purchases, record.get("stopped_early", False))
    return record.get("arm"), record["noise_percent"], record.get("split"), cap, budget


def _null_stats(rows, kind, arm):
    """Report confirmed events per planned row, with unknowns separate from N/A."""
    reasons = ("null_proposal", "null_activation", "null_false_accept", "null_false_accept_with_extra")
    metrics = {}
    completed = [r for r in rows if r and r["status"] != "failed" and not r.get("policy_violation")]
    known_rows = [r["audit"] for r in completed if r.get("audit")]
    applicable = kind in ("null", "extra_null")
    n = len(rows)
    metrics["null_unknown_n"] = (
        n - sum(a.get("null_false_accept") is not None for a in known_rows) if applicable else None
    )
    for name in reasons:
        adaptive_only = name in ("null_proposal", "null_activation")
        eligible = applicable and (not adaptive_only or arm == "Ours-Full")
        if name == "null_false_accept" and applicable:
            # The decision itself is observable even for an uninstrumented baseline.
            values = [r["false_or_overclaim"] for r in completed]
        else:
            eligible = eligible and arm is not None
            values = [a[name] for a in known_rows if eligible and a.get(name) is not None]
        hits = sum(values)
        metrics[name + "_n"] = len(values)
        metrics[name + "_unknown_n"] = n - len(values) if eligible else None
        metrics[name + "_hits"] = hits if eligible else None
        metrics[name + "_rate"] = hits / n if eligible else None
    return metrics


def summarize(records, planned_tasks):
    """One arm, noise, split and budget. Lists absences and separates negative controls.

    records maps each task_id to one final result. planned_tasks maps keys to
    trusted task metadata, including tasks never run.
    """
    if not set(records) <= set(planned_tasks):
        raise ValueError("Unplanned trial")
    groups = defaultdict(list)
    strata = {_stratum(r) for r in records.values()}
    if len(strata) > 1:
        raise ValueError("Split results by arm, noise level, task split, budget cap and checkpoint")
    arm, noise, split, cap, budget = next(iter(strata), (None,) * 5)
    for key, task in planned_tasks.items():
        row = records.get(key)
        if task["profile"] == "P1":
            raise ValueError("Development must stay separate")
        if split is not None:
            if (
                task.get("split", split) != split
                or int(task.get("budget", cap)) != cap
                or int(task.get("noise_percent", noise)) != noise
            ):
                raise ValueError("Plan and result strata differ")
            if split.endswith("active") and task["role"] != "weak":
                raise ValueError("Active plans require weak starts")
            if split.startswith("extra_") != (task["kind"] == "extra_null"):
                raise ValueError("Extra controls must be reported separately")
        if row and any(row[tag] != task[tag] for tag in ("group", "system", "kind", "pair", "role")):
            raise ValueError("Task/result mismatch")
        groups[(task["group"], task["kind"], task["role"])].append(row)
    out = []
    for (group, kind, role), rows in sorted(groups.items()):
        n = len(rows)
        statuses = Counter(r["status"] if r else "unrun" for r in rows)
        available = [r for r in rows if r]
        metrics = {
            k + "_rate": sum(bool(r[k]) for r in available) / n
            for k in ("certified_correct", "overclaim", "false_or_overclaim")
        }
        metrics.update(_null_stats(rows, kind, arm))
        relation = [
            r["relation_within_5pct"] for r in available if r.get("relation_within_5pct") is not None
        ]
        out.append(
            dict(
                group=group,
                kind=kind,
                role=role,
                arm=arm,
                split=split,
                budget=budget,
                budget_cap=cap,
                noise_percent=noise,
                policy_violation_n=sum(bool(r.get("policy_violation")) for r in available),
                early_stop_n=sum(bool(r.get("stopped_early")) for r in available),
                planned=n,
                counts=dict(statuses),
                raw_correct_rate=statuses["correct"] / n,
                coverage=(statuses["correct"] + statuses["wrong"]) / n,
                relation_eligible=len(relation),
                relation_rate=fsum(relation) / len(relation) if relation else None,
                **metrics,
            )
        )
    return out
