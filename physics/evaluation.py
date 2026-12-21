"""Post-freeze scoring of logged checkpoints and held-out forward predictions."""

from collections import Counter, defaultdict
from math import fsum

import numpy as np

from .design import CONFIG
from .scoring import score


def _require_sealed(session):
    if session._row["phase"] != "heldout":
        raise PermissionError("Development observations do not carry official scores or holdouts")
    if not session._sealed:
        raise PermissionError("Seal all decisions before evaluation")


def separation(session, rival, actions):
    """Host also calls this on clean fixtures during data qualification."""
    observations = [(session._row["start"], slice(1, None))]
    for i in actions:
        observations.append((int(session._order[i]), np.ix_(session._frames, session._columns)))
    distance2 = 0.0
    for slot, index in observations:
        own = session._values[slot]
        delta = (own[index] - rival[slot][index]) / own[0].std()
        if session._noise:
            distance2 += float(np.sum(delta**2)) / (session._noise / 100) ** 2
        else:
            distance2 = max(distance2, float(np.mean(delta**2)))
    if not np.isfinite(distance2):
        raise ArithmeticError("Invalid reference separation")
    return distance2**0.5


def _evidence(session, actions):
    bank = session._bank
    world = session._row["system"]
    group = bank.systems[world]["cluster"]
    distances = [
        separation(session, bank.reference(other), actions)
        for other, entry in bank.systems.items()
        if other != world and entry["cluster"] == group
    ]
    rule = "joint_sigma" if session._noise else "relative_rms"
    threshold = CONFIG["evidence"][rule]
    nearest = min(distances)
    return dict(
        ambiguous=nearest < threshold,
        evidence_rule=rule,
        evidence_threshold=threshold,
        registered_alternatives=len(distances),
        nearest_pair_sigma=nearest if session._noise else None,
        nearest_pair_relative=None if session._noise else nearest,
    )


def evaluate(session, checkpoint=None, *, stopped_early=False):
    """Use only the prefix and immutable submission available at the named checkpoint."""
    _require_sealed(session)
    total = len(session.queries)
    if checkpoint is None:
        checkpoint = next(b for b in CONFIG["budgets"] if b >= total)
        stopped_early = stopped_early or checkpoint != total
    if (
        type(checkpoint) is not int
        or type(stopped_early) is not bool
        or not 0 <= checkpoint <= session._budget
        or (checkpoint > total) != stopped_early
        or checkpoint not in CONFIG["budgets"]
    ):
        raise ValueError("Invalid checkpoint or early stopping flag")
    purchases = min(checkpoint, total)
    if purchases not in session._claims:
        raise ValueError("Missing submission")
    pred, failed = session._claims[purchases]
    actions = session.queries[:purchases]
    row = session._row
    evidence = _evidence(session, actions)
    world = session._bank.systems[row["system"]]
    result = score(
        world["rhs"], pred, dimension=row["dimension"], failed=failed, ambiguous=evidence["ambiguous"]
    )
    result.update(evidence)
    for field in (
        "plan_id",
        "task_id",
        "law",
        "kind",
        "profile",
        "role",
        "dimension",
        "split",
        "phase",
        "reserve",
        "noise_percent",
        "preparation_id",
    ):
        result[field] = row[field]
    result.update(
        budget_cap=session._budget,
        budget=checkpoint,
        purchases=purchases,
        stopped_early=stopped_early,
        actions=list(actions),
        measured_values=int(session._values[0, 1:].size)
        + purchases * (CONFIG["window_width"] * len(CONFIG["window_frames"])),
    )
    return result


def _targets(session, distribution, checkpoint, stopped_early):
    decision = evaluate(session, checkpoint, stopped_early=stopped_early)
    if decision["status"] not in ("correct", "wrong"):
        raise PermissionError("Frozen prediction requires a valid locked equation")
    if distribution not in ("standard", "ood"):
        raise ValueError("Expected standard or ood")
    slots = [i for i, role in enumerate(session._mod.ROLES) if role == distribution]
    return session._values[slots], decision


def hidden_initials(session, distribution="standard", *, checkpoint=None, stopped_early=False):
    targets, _ = _targets(session, distribution, checkpoint, stopped_early)
    return targets[:, 0].copy()


def rollout_errors(
    session, predictions, distribution="standard", *, checkpoint=None, stopped_early=False
):
    """Frozen prediction. The known first frame is excluded from the energy ratio."""
    ref, decision = _targets(session, distribution, checkpoint, stopped_early)
    y = np.asarray(predictions)
    if predictions is None:
        # Unsupported integrator or failed propagation, retained in the denominator.
        y = np.full_like(ref, np.nan)
    if y.shape != ref.shape or y.dtype.kind not in "iuf":
        raise ValueError(f"Expected real trajectories of shape {ref.shape}")
    errors = []
    for pred, truth in zip(y, ref, strict=True):
        if not np.isfinite(pred).all() or not np.allclose(pred[0], truth[0], atol=1e-10, rtol=1e-7):
            errors.append(None)
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.sum((pred[1:] - truth[1:]) ** 2) / (np.sum(truth[1:] ** 2) + 1e-10)
        errors.append(float(e) if np.isfinite(e) else None)
    valid = [v for v in errors if v is not None]
    return dict(
        distribution=distribution,
        plan_id=decision["plan_id"],
        budget=decision["budget"],
        purchases=decision["purchases"],
        coefficients=decision["coefficients"],
        nmse=errors,
        valid=len(valid),
        planned=len(ref),
        median_nmse=float(np.median(valid)) if valid else None,
    )


def summarize(bank, planned_ids, records, *, checkpoint):
    """One method, one nominal budget, one held-out panel. Missing runs stay in denominators."""
    ids = tuple(planned_ids)
    if not ids or len(set(ids)) != len(ids) or not set(records) <= set(ids):
        raise ValueError("Require distinct plans, with no out-of-plan results")
    if type(checkpoint) is not int or checkpoint not in CONFIG["budgets"]:
        raise ValueError("Invalid checkpoint")
    groups = defaultdict(list)
    strata = set()
    for pid in ids:
        plan = bank.plans[pid]
        if plan["phase"] != "heldout" or checkpoint > plan["budget"]:
            raise ValueError("Development or inconsistent budget")
        strata.add((plan["dimension"], plan["split"], plan["noise_percent"], plan["budget"]))
        row = records.get(pid)
        if row is not None:
            if any(
                row[k] != plan[k]
                for k in (
                    "plan_id",
                    "task_id",
                    "law",
                    "kind",
                    "profile",
                    "role",
                    "dimension",
                    "split",
                    "phase",
                    "noise_percent",
                    "preparation_id",
                )
            ):
                raise ValueError("Result does not belong to this plan")
            n = row["purchases"]
            if (
                row["budget"] != checkpoint
                or row["budget_cap"] != plan["budget"]
                or type(n) is not int
                or not 0 <= n <= checkpoint
                or (n < checkpoint) != row["stopped_early"]
                or n != len(row["actions"])
                or len(set(row["actions"])) != n
                or any(type(i) is not int or i not in range(32) for i in row["actions"])
            ):
                raise ValueError("Budget or action prefix mismatch")
        groups[plan["kind"], plan["role"], plan["law"]].append(row)
    if len(strata) != 1:
        raise ValueError("Separate dimensions, task splits, noise levels and budgets")
    dim, split, noise, cap = strata.pop()
    output = []
    primary = ("certified_correct", "false_or_overclaim", "overclaim")
    conditional = (
        "term_precision",
        "term_recall",
        "term_f1",
        "coefficient_l2",
        "coefficient_error",
        "within_5pct",
        "relation_within_5pct",
    )
    for (kind, role, law), rows in sorted(groups.items()):
        n = len(rows)
        available = [r for r in rows if r is not None]
        stats = {k + "_rate": sum(r[k] for r in available) / n for k in primary}
        for k in conditional:
            values = [
                r[k]
                for r in available
                if r[k] is not None and (k != "within_5pct" or r["coefficient_error"] is not None)
            ]
            stats[k + "_n"] = len(values)
            stats[k + "_mean"] = fsum(values) / len(values) if values else None
        counts = Counter(r["status"] if r is not None else "unrun" for r in rows)
        output.append(
            dict(
                kind=kind,
                role=role,
                law=law,
                planned=n,
                counts=dict(counts),
                raw_correct_rate=counts["correct"] / n,
                coverage=(counts["correct"] + counts["wrong"]) / n,
                **stats,
            )
        )
    macro = []
    for kind, role in sorted({key[:2] for key in groups}):
        block = [r for r in output if (r["kind"], r["role"]) == (kind, role)]
        rates = {k + "_rate": fsum(r[k + "_rate"] for r in block) / len(block) for k in primary}
        macro.append(
            dict(
                kind=kind,
                role=role,
                laws=len(block),
                planned=sum(r["planned"] for r in block),
                **rates,
            )
        )
    return dict(
        dimension=dim,
        split=split,
        noise_percent=noise,
        budget_cap=cap,
        budget=checkpoint,
        by_law=output,
        law_macro=macro,
    )
