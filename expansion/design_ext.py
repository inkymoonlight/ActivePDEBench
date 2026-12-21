"""Independent expansion data and common-random-number design. Host use only."""

import csv
from decimal import Decimal
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "expansion_data" / "data"
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
X = np.arange(256) * (2 * np.pi / 256)
T = np.linspace(0.0, 1.0, 101)
POOL = slice(4, 36)
HOLDOUT = {"standard": slice(36, 41), "ood_amplitude": slice(41, 46)}
ROLES = ("ordinary",) * 2 + ("weak",) * 2 + ("pool",) * 32 + ("standard",) * 5 + ("ood_amplitude",) * 5


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8"
    )


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def token(*parts):
    msg = json.dumps([CFG["seed"], *parts], separators=(",", ":"))
    return sha256(msg.encode()).hexdigest()[:24]


def rng(*parts):
    return np.random.default_rng(int(token(*parts), 16))


def world_set(group, p):
    """All laws in one block see the same initial fields and window."""
    values = CFG["mechanisms"][group]["parameters"][p]
    d = values["D"]
    if group == "E01":
        b = values["b"]
        effective = Decimal(str(d)) + Decimal(str(b)) * Decimal(str(values["U"]))
        return [
            ("E01", {"D": d, "b": b}, f"{d}*u_xx+{b}*u*u_xx+{b}*u_x^2"),
            ("heat", {"D": float(effective)}, f"{effective}*u_xx"),
        ]
    r = values["r"]
    shared = {"D": d, "r": r}
    linear = ("linear", shared, f"{d}*u_xx+{r}*u")
    if group == "E03":
        return [("E03", shared, f"{d}*u_xx+{r}*sin(u)"), linear]
    k = values["k"]
    nonlinear = dict(shared, k=k)
    return [
        ("E02", nonlinear, f"{d}*u_xx+{r}*u/(1+{k}*u)"),
        ("fisher", nonlinear, f"{d}*u_xx+{r}*u-{r}*{k}*u^2"),
        linear,
    ]


def _pattern(generator):
    phases = generator.uniform(-np.pi, np.pi, 4)
    amplitude = generator.uniform(0.3, 1.0, 4)
    wave = np.cos(np.outer(X, np.arange(1, 5)) + phases) @ amplitude
    return wave / np.max(np.abs(wave))


def prepare(group, p):
    spec = CFG["mechanisms"][group]
    g = rng("fields", group, p)
    u = np.empty((46, len(X)))
    height = spec["peak"][p]
    for i in (0, 1, *range(36, 46)):
        # Ordinary and both held-out bands share a waveform law. Only the
        # peak interval changes between standard and OOD prediction.
        y = _pattern(g)
        if group == "E03":
            shape = y
        else:
            shape = 0.15 + 0.85 * (y - y.min()) / np.ptp(y)
        peak = spec["ood_peaks"][i - 41] if i >= 41 else height * g.uniform(0.6, 0.97)
        u[i] = peak * shape
    for j, weak in enumerate(spec["weak"]):
        y = _pattern(g)
        if group == "E01":
            u[j + 2] = spec["parameters"][p]["U"] + weak * y
        elif group == "E02":
            u[j + 2] = weak * (1 + 0.8 * y)
        else:
            u[j + 2] = weak * y
    # An integer centre makes the requested peak exact on every grid.
    location = g.integers(len(X))
    pulse = np.exp(12 * (np.cos(X - X[location]) - 1))
    base = spec["parameters"][p].get("U", 1e-5)
    probe = base + (height - base) * pulse
    u[POOL] = np.stack([np.roll(probe, 8 * i) for i in range(32)])
    return u


def generate(initial, law, params):
    from expansion.numerics_ext import solve

    # Solve one translated prototype, the four starts and the ten holdouts.
    # Periodic translation commutes with every registered autonomous law.
    chosen = [0, 1, 2, 3, 4, *range(36, 46)]
    sol = solve(X, T, initial[chosen], law, params)
    probes = np.stack([np.roll(sol[4], 8 * j, axis=1) for j in range(32)])
    values = np.concatenate([sol[:4], probes, sol[5:]])
    if values.shape != (46, len(T), len(X)) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid reference trajectory")
    if not np.array_equal(values[:, 0], initial):
        raise ArithmeticError("Initial fields changed by solver")
    return values


def _build(root):
    (root / "private").mkdir(parents=True)
    systems, tasks, inventory = {}, {}, []
    for group, spec in CFG["mechanisms"].items():
        for p, profile in enumerate(CFG["profiles"]):
            initial = prepare(group, p)
            cluster = f"{group}_{profile}"
            worlds = world_set(group, p)
            if [w[0] for w in worlds[1:]] != spec["rivals"]:
                raise ValueError("Configured rival mismatch")
            for rank, (law, params, rhs) in enumerate(worlds):
                name = f"{cluster}_{law}"
                path = f"private/{name}.npy"
                values = generate(initial, law, params)
                np.save(root / path, values, allow_pickle=False)
                kind = ("positive", "null", "extra_null")[rank]
                systems[name] = dict(
                    group=group,
                    profile=profile,
                    cluster=cluster,
                    law=law,
                    kind=kind,
                    params=params,
                    rhs=rhs,
                    file=path,
                )
                for index, role in enumerate(ROLES):
                    obs_id = token("trajectory", name, index)
                    inventory.append(
                        dict(
                            system=name,
                            cluster=cluster,
                            kind=kind,
                            role=role,
                            index=index,
                            trajectory_id=obs_id,
                            file=path,
                            observations=len(T) * len(X),
                        )
                    )
                    if index < 4:
                        key = token("task", name, index)
                        tasks[key] = dict(
                            system=name,
                            cluster=cluster,
                            group=group,
                            profile=profile,
                            kind=kind,
                            start=index,
                            role=role,
                            trajectory_id=obs_id,
                            pair=token("pair", cluster, index),
                        )
            print(f"{cluster} generated", flush=True)
    tasks = dict(sorted(tasks.items()))
    splits = {}
    for name, starts in (("fixed", (0, 2)), ("active", (2,)), ("reserve", (1, 3))):
        splits[name] = [
            k for k, t in tasks.items() if t["kind"] != "extra_null" and t["start"] in starts
        ]
        splits["extra_" + name] = [
            k for k, t in tasks.items() if t["kind"] == "extra_null" and t["start"] in starts
        ]
    save_json(root / "systems.json", systems)
    save_json(root / "tasks.json", tasks)
    save_json(root / "splits.json", splits)
    save_json(root / "protocol.json", CFG)
    save_csv(root / "inventory.csv", inventory)
    save_csv(root / "plans.csv", list(plans(tasks, splits)))
    save_json(
        root / "checksums.json",
        {f.relative_to(root).as_posix(): digest(f) for f in sorted(root.rglob("*")) if f.is_file()},
    )


def plans(tasks, splits):
    for split in ("fixed", "active", "extra_fixed", "extra_active"):
        is_active = split.endswith("active")
        for key in splits[split]:
            t = tasks[key]
            for noise in CFG["noise_percent"]:
                tier = "core" if noise in CFG["core_noise_percent"] else "stress"
                yield dict(
                    plan_id=token("plan", split, key, noise),
                    task_id=key,
                    split=split,
                    tier=tier,
                    phase="development" if t["profile"] == "P1" else "heldout",
                    **t,
                    noise_percent=noise,
                    observation_seed=0,
                    sensor_seed=0,
                    pool_seed=0,
                    sampling_seed=int(token("sampling", t["pair"])[:8], 16),
                    algorithm_seed=int(token("algorithm", t["pair"])[:8], 16),
                    budget=max(CFG["budgets"]) if is_active else 0,
                    checkpoints="/".join(map(str, CFG["budgets"])) if is_active else "0",
                )


def build(path=DATA):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"New directory required: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp) / "bank"
        _build(root)
        root.rename(path)
