"""Private manifest linking tasks, independent streams and experiment permissions."""

from collections import Counter
from .design import CFG, token

BUDGETS = "0/1/2/3/5/10"


def condition(task):
    """Use common random numbers for matched comparisons, never as public identifiers."""
    p = task["profile"]
    if task["code"].startswith("I"):
        p -= 3
    anchor = 0 if task["start"] == 50 else task["start"]
    return task["group"], p, anchor


def row(
    tasks, key, tier, subset, noise, repeat=0, *, split="", phase="independent", shift="core", stride=1
):
    task = tasks[key]
    group, p, anchor = condition(task)
    active = subset == "active"
    sequential = subset == "sequential"
    # Replicate a single factor at a time. Reuse all physical observations
    # for the clean algorithm repeats. Main replicate 0 preserves 2.1.
    axis = "none"
    if tier == "extended":
        axis = "observation" if noise else "algorithm"
    elif tier in ("sensor", "pool", "sampling", "algorithm"):
        axis = tier
    observation = repeat if axis == "observation" else 0
    sensor = repeat if axis == "sensor" else 0
    pool = repeat if axis == "pool" else 0

    # Use separate domains for the consumer's two PRNGs. Neither controls the observations.
    def runtime_seed(domain):
        change = repeat if axis == domain else 0
        return int(token(domain, group, p, anchor, change)[:8], 16)

    # These IDs are private host metadata. Numerical seeds never enter prompts.
    checkpoints = "0/1/2" if sequential else BUDGETS if active else "0"
    return dict(
        plan_id=token(
            "plan", CFG["version"], tier, subset, split, phase, key, noise, repeat, stride, shift
        ),
        tier=tier,
        subset=subset,
        split=split,
        phase=phase,
        distribution=shift,
        task_id=key,
        physics_id=task["physics_id"],
        trajectory_id=task["trajectory_id"],
        observation_id=token("reading", key, noise, observation, stride),
        matched_item_id=token("item-match", task["equation"], p, anchor),
        cluster_id=token("cluster", group, p),
        family=task["family"],
        system=task["system"],
        parameter_set=task["code"],
        start=task["start"],
        kind=task["kind"],
        parameter_seed=None,
        trajectory_seed=task["trajectory_seed"],
        repeat_id=repeat,
        repeat_axis=axis,
        observation_seed=observation,
        sensor_seed=sensor,
        pool_seed=pool,
        sampling_seed=runtime_seed("sampling"),
        algorithm_seed=runtime_seed("algorithm"),
        noise_percent=noise,
        stride=stride,
        checkpoints=checkpoints,
        budget=int(checkpoints.split("/")[-1]),
        mode="feedback" if sequential else "window" if active else "fixed",
    )


def plans(tasks, splits):
    """A plan is a view, not an instruction to run every row."""
    for tier, settings in CFG["plans"].items():
        for noise in settings["noise_percent"]:
            for repeat in settings["replicates"]:
                for subset in ("fixed", "active"):
                    for key in splits[subset]:
                        yield row(tasks, key, tier, subset, noise, repeat, stride=settings["stride"])
    for noise in CFG["feedback_noise_percent"]:
        for key in splits["sequential"]:
            yield row(
                tasks,
                key,
                "feedback" if noise == 0 else "feedback_noise",
                "sequential",
                noise,
                shift="feedback",
            )
    # Optional one-factor diagnostics, all relative to core 1%, repeat 0.
    for key in splits["active"]:
        for axis in ("sensor", "pool", "sampling", "algorithm"):
            for repeat in range(1, 5):
                yield row(tasks, key, axis, "active", 1, repeat)
    for subset in ("fixed", "active"):
        for key in splits[subset]:
            for stride in (2, 4):
                yield row(tasks, key, "density", subset, 1, stride=stride)
    for phase, keys in splits["generalization"].items():
        for key in keys:
            is_challenge = tasks[key]["start"] == 4
            subset = "active" if is_challenge else "fixed"
            if phase in ("source", "validation"):
                for n in (0, 1):
                    yield row(
                        tasks,
                        key,
                        "development",
                        subset,
                        n,
                        split="generalization",
                        phase=phase,
                        shift="development",
                    )
                continue
            dist = (
                "ood_param"
                if phase.startswith("ood_param")
                else "ood_ic"
                if phase == "ood_ic"
                else "id"
            )
            for n in (0, 1):
                yield row(
                    tasks,
                    key,
                    "generalization",
                    subset,
                    n,
                    split="generalization",
                    phase=phase,
                    shift=dist,
                )
                if phase in ("id_ordinary", "ood_ic"):
                    # Matched IC-only active panel: same pool, window and pre-query budget.
                    yield row(
                        tasks,
                        key,
                        "ic_active",
                        "active",
                        n,
                        split="generalization",
                        phase=phase,
                        shift=dist,
                    )
            if dist == "id":
                for n in (5, 10):
                    yield row(
                        tasks,
                        key,
                        "noise_shift",
                        subset,
                        n,
                        split="generalization",
                        phase=phase,
                        shift="ood_noise",
                    )
    for split in ("parameter_transfer", "family_transfer", "family_ood"):
        folds = {"": splits[split]} if split == "parameter_transfer" else splits[split]
        for f, parts in folds.items():
            name = split + "/" + f if f else split
            for phase, keys in parts.items():
                for key in keys:
                    subset = "active" if tasks[key]["start"] == 4 else "fixed"
                    dist = "ood_param" if split == "parameter_transfer" else "ood_family"
                    if phase in ("source", "validation"):
                        dist = "development"
                    for n in (0, 1):
                        yield row(tasks, key, split, subset, n, split=name, phase=phase, shift=dist)


def counts(rows):
    return Counter(r["tier"] + "/" + r["subset"] for r in rows)
