"""Generate the core and sequential datasets in a fresh atomic directory."""

import csv
from hashlib import file_digest
import json
from pathlib import Path
import tempfile

import numpy as np

from .design import CFG, FAMILY, PROFILES, equations, generate, token
from .shift_fields import prepare_shift, solve_shift
from .registry import plans
from . import sequential


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def json_out(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def csv_out(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def role(group, index):
    if group == "sequential":
        if index == 0:
            return "sequential"
        return "probe" if index <= 32 else "hidden"
    if index >= 50:
        return "ic_shift" if index == 50 else "hidden_shift"
    if index < 4:
        return "ordinary"
    if index < 8:
        return {"wave": "exact", "decay": "exact", "chaos": "weak"}.get(group, "near")
    return "probe" if index < 40 else "hidden"


def split(tasks):
    core = {
        k: t
        for k, t in tasks.items()
        if t["group"] != "sequential" and t["profile"] <= 5 and t["start"] < 8
    }
    fixed = sorted(k for k, t in core.items() if t["start"] in (0, 4))
    primary = {k: tasks[k] for k in fixed}

    def select(condition):
        return [k for k, t in primary.items() if condition(t)]

    parameter = {
        "source": select(lambda t: t["profile"] <= 3),
        "validation": select(lambda t: t["profile"] == 4),
        "target_ordinary": select(lambda t: t["profile"] == 5 and t["start"] == 0),
        "target_challenge": select(lambda t: t["profile"] == 5 and t["start"] == 4),
    }
    families = {}
    for family in CFG["families"]:
        exclude = {t["group"] for t in primary.values() if t["family"] == family}
        families[family] = {
            "source": select(lambda t: t["group"] not in exclude and t["profile"] <= 3),
            "validation": select(lambda t: t["group"] not in exclude and t["profile"] == 4),
            "target_ordinary": select(lambda t: t["family"] == family and t["start"] == 0),
            "target_challenge": select(lambda t: t["family"] == family and t["start"] == 4),
        }

    def targets(codes, start, family=None):
        return sorted(
            k
            for k, t in tasks.items()
            if t["group"] != "sequential"
            and t["code"] in codes
            and t["start"] == start
            and (family is None or family == t["family"])
        )

    id_codes = ("I1", "I2", "I3")
    test = {
        "source": parameter["source"],
        "validation": parameter["validation"],
        "id_ordinary": targets(id_codes, 0),
        "id_challenge": targets(id_codes, 4),
        "ood_param_ordinary": targets(("P5", "P6", "P7"), 0),
        "ood_param_challenge": targets(("P5", "P6", "P7"), 4),
        "ood_ic": targets(id_codes, 50),
    }
    # Same exact ID targets as the within-family history control, different history.
    family_ood = {
        f: dict(
            source=v["source"],
            validation=v["validation"],
            target_ordinary=targets(id_codes, 0, f),
            target_challenge=targets(id_codes, 4, f),
        )
        for f, v in families.items()
    }
    return {
        "fixed": fixed,
        "ordinary": select(lambda t: t["start"] == 0),
        "active": select(lambda t: t["start"] == 4),
        "additional_starts": sorted(k for k, t in core.items() if t["start"] not in (0, 4)),
        "sequential": sorted(k for k, t in tasks.items() if t["group"] == "sequential"),
        "parameter_transfer": parameter,
        "family_transfer": families,
        "generalization": test,
        "family_ood": family_ood,
    }


def trajectory_seed(group, p, index):
    if group == "sequential":
        return sequential.SEED
    if index >= 50:
        return int(token("ood-ic", group, PROFILES[p]), 16)
    if index == 0 and PROFILES[p].startswith("I"):
        p -= 3
    return int(token("fields", group, p), 16)


def populate(root):
    (root / "private").mkdir(parents=True)
    tasks, systems, inventory = {}, {}, []
    for group in [*CFG["groups"], "sequential"]:
        seq = group == "sequential"
        for p in range(5 if seq else len(PROFILES)):
            code = PROFILES[p]
            if seq:
                bundle = sequential.generate(p)
                names = ["branch_" + letter for letter in "ABCD"]
                sols = dict(zip(names, bundle["u"], strict=True))
                params = dict(zip(names, bundle["coefficients"], strict=True))
            else:
                sols = generate(group, p)
                params = equations(group, p)
                shifted = prepare_shift(group, code)
            for eq, u in sols.items():
                if not np.isfinite(u).all() or u.shape != (43 if seq else 50, 101, 256):
                    raise ValueError(f"Invalid data in {group}/{p}/{eq}")
                name = f"{eq}_{code}"
                path = f"private/{name}.npy"
                np.save(root / path, u, allow_pickle=False)
                shift_path = None
                if not seq:
                    shift_path = f"private/{name}_shift.npy"
                    extra = solve_shift(eq, shifted, params[eq])
                    if not np.isfinite(extra).all() or extra.shape != (11, 101, 256):
                        raise ValueError(f"Invalid IC extension {name}")
                    np.save(root / shift_path, extra, allow_pickle=False)
                record = dict(
                    system=name,
                    group=group,
                    family=FAMILY.get(eq, "seq"),
                    profile=p + 1,
                    code=code,
                    physics_id=token("physics", name),
                )
                systems[name] = dict(
                    **record, equation=eq, coefficients=params[eq], file=path, shift_file=shift_path
                )
                for i in range(43 if seq else 61):
                    kind = role(group, i)
                    identity = token("item", name, i)
                    meta = dict(
                        **record,
                        equation=eq,
                        trajectory_id=token("trajectory", name, i),
                        trajectory_seed=trajectory_seed(group, p, i),
                        parameter_seed=None,
                    )
                    inventory.append(
                        dict(
                            **meta,
                            index=i,
                            role=kind,
                            id=identity,
                            file=path if i < 50 else shift_path,
                            file_row=i if i < 50 else i - 50,
                        )
                    )
                    if kind in ("probe", "hidden", "hidden_shift"):
                        continue
                    if kind == "ic_shift" and not code.startswith("I"):
                        continue  # Non-ID shift anchors are sealed reserves, never an input.
                    tasks[identity] = dict(**meta, start=i, kind=kind)
    json_out(root / "systems.json", systems)
    json_out(root / "tasks.json", tasks)
    splits = split(tasks)
    json_out(root / "splits.json", splits)
    csv_out(root / "plans.csv", list(plans(tasks, splits)))
    csv_out(
        root / "rollout_pairs.csv",
        [
            dict(
                system=s["system"],
                physics_id=s["physics_id"],
                family=s["family"],
                code=s["code"],
                position=i,
                standard_id=token("trajectory", s["system"], i + 40),
                ood_ic_id=token("trajectory", s["system"], i + 51),
                ic_test="primary" if s["code"].startswith("I") else "sealed_extra",
            )
            for s in systems.values()
            if s["group"] != "sequential"
            for i in range(10)
        ],
    )
    csv_out(root / "inventory.csv", inventory)
    json_out(root / "protocol.json", CFG)
    json_out(
        root / "checksums.json",
        {
            file.relative_to(root).as_posix(): digest(file)
            for file in sorted(root.rglob("*"))
            if file.is_file()
        },
    )


def build(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Choose an unused directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        root = Path(stage) / "bundle"
        populate(root)
        root.rename(destination)
