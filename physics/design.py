"""Deterministic host inventory. The discovery process never sees these keys."""

import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent / "physics_data"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
CATALOG = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
NEW = {r["key"]: r for r in CATALOG if r["module"] == "physics"}
NOISE = CONFIG["primary_noise_percent"] + CONFIG["stress_noise_percent"]


def engine(dimension):
    from . import one, two

    if dimension not in (1, 2):
        raise ValueError("Unsupported dimension")
    return one if dimension == 1 else two


def key(*parts):
    value = json.dumps([CONFIG["seed"], *parts], separators=(",", ":"))
    return sha256(value.encode()).hexdigest()[:24]


def rng(*parts):
    return np.random.default_rng(int(key(*parts), 16))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def manifest(root):
    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "checksums.json"
    }


def configurations():
    """The 2D laws share every preparation in each profile, including the reserves."""
    for law, entry in NEW.items():
        dim = entry["dimension"]
        mod = engine(dim)
        for p, profile in enumerate(CONFIG["profiles"]):
            group = f"{law}_{profile}" if dim == 1 else f"field2d_{profile}"
            for null in [False, True] if dim == 1 else [False]:
                args = (law, p, null) if dim == 1 else (law, p)
                name = f"{law}_{profile}" + ("_null" if null else "")
                yield (
                    name,
                    dict(
                        law=law,
                        dimension=dim,
                        profile=profile,
                        cluster=group,
                        kind="control" if null else "target",
                        phase="development" if profile in CONFIG["development"] else "heldout",
                        params=mod.spec(*args),
                        rhs=mod.rhs(*args),
                        file=f"private/{name}.npy",
                    ),
                )


def registry():
    systems = dict(configurations())
    tasks, inventory, plans = {}, [], []
    for name, world in systems.items():
        dim = world["dimension"]
        mod = engine(dim)
        for slot, role in enumerate(mod.ROLES):
            trajectory = key("trajectory", name, slot)
            paired = key("preparation", world["cluster"], slot)
            inventory.append(
                dict(
                    trajectory_id=trajectory,
                    system=name,
                    slot=slot,
                    role=role,
                    file=world["file"],
                    preparation_id=paired,
                )
            )
            if role not in ("ordinary", "weak"):
                continue
            tid = key("task", name, slot)
            task = dict(
                task_id=tid,
                system=name,
                trajectory_id=trajectory,
                preparation_id=paired,
                dimension=dim,
                law=world["law"],
                profile=world["profile"],
                phase=world["phase"],
                kind=world["kind"],
                role=role,
                start=slot,
                reserve=(slot % 2 == 1),
            )
            tasks[tid] = task
            if task["reserve"]:
                continue
            for split in ["fixed", "active"] if role == "weak" else ["fixed"]:
                budgets = CONFIG["budgets"] if split == "active" else [0]
                for noise in NOISE:
                    plans.append(
                        dict(
                            plan_id=key("plan", tid, split, noise),
                            **task,
                            split=split,
                            tier="primary" if noise in CONFIG["primary_noise_percent"] else "stress",
                            noise_percent=noise,
                            budget=budgets[-1],
                            checkpoints="/".join(map(str, budgets)),
                            observation_seed=0,
                            pool_seed=0,
                            sampling_seed=int(key("sample", paired)[:8], 16),
                            algorithm_seed=int(key("algorithm", paired)[:8], 16),
                        )
                    )
    return systems, tasks, inventory, plans


def transfer_rows(plans):
    """Overlay on existing rows, no extra draws or truth labels in method packets."""
    rows = []
    for row in plans:
        if row["tier"] != "primary" or row["split"] != "fixed" or row["role"] != "ordinary":
            continue
        if row["kind"] != "target":
            continue
        if row["phase"] == "development" and row["dimension"] == 1:
            phase = "source"
        elif row["phase"] == "heldout":
            phase = "target_1d" if row["dimension"] == 1 else "target_2d"
        else:
            continue
        rows.append(
            dict(
                plan_id=row["plan_id"],
                phase=phase,
                noise_percent=row["noise_percent"],
                supervision="unlabelled",
                budget=0,
            )
        )
    return rows


def _generate(root):
    from .dataset import Bank, export

    data = root / "data"
    (data / "private").mkdir(parents=True)
    systems, tasks, inventory, plans = registry()
    save(data / "systems.json", systems)
    save(data / "tasks.json", tasks)
    save(data / "protocol.json", CONFIG)
    write_rows(data / "inventory.csv", inventory)
    write_rows(data / "plans.csv", plans)
    write_rows(data / "transfer.csv", transfer_rows(plans))
    for name, world in systems.items():
        mod = engine(world["dimension"])
        p = CONFIG["profiles"].index(world["profile"])
        initial = mod.prepare(world["law"], p)
        values = mod.solve(world["law"], world["params"], initial)
        if not np.isfinite(values).all() or not np.array_equal(values[:, 0], initial):
            raise ValueError(f"Invalid numerical trajectory for {name}")
        np.save(data / world["file"], values, allow_pickle=False)
        print("Generated", name, len(values), flush=True)
    save(data / "checksums.json", manifest(data))
    export(Bank(root), root / "inputs")


def build(destination=DEFAULT):
    """Publish only a complete bank. Never modify a previous build."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Supply an unused bundle directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "bundle"
        _generate(root)
        root.rename(destination)
    return destination
