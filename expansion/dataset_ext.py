"""Trusted extension host. Never expose a Bank, a Session, or the full package to a method."""

import csv
import json
from pathlib import Path
from secrets import token_hex
from threading import Lock
from tempfile import TemporaryDirectory

import numpy as np

from expansion.design_ext import CFG, DATA, POOL, T, X, digest, rng, save_json


def _check_index(value, allowed):
    if type(value) is not int or value not in allowed:
        raise ValueError(f"Expected an integer in {allowed}")
    return value


class Bank:
    def __init__(self, root=DATA):
        self.root = Path(root)
        self._checked = set()
        self.hashes = json.loads((self.root / "checksums.json").read_text(encoding="utf-8"))
        for filename in (
            "protocol.json",
            "tasks.json",
            "systems.json",
            "splits.json",
            "plans.csv",
            "inventory.csv",
        ):
            self.verify_file(filename)

        def load(name):
            return json.loads((self.root / name).read_text(encoding="utf-8"))

        if load("protocol.json") != CFG:
            raise ValueError("Configuration mismatch")
        self.systems = load("systems.json")
        self.tasks = load("tasks.json")
        self.splits = load("splits.json")
        with (self.root / "plans.csv").open(encoding="utf-8-sig", newline="") as src:
            self.plans = {r["plan_id"]: r for r in csv.DictReader(src)}

    def verify_file(self, name):
        if name not in self._checked:
            if digest(self.root / name) != self.hashes[name]:
                raise ValueError(f"Data integrity failure {name}")
            self._checked.add(name)

    def reference(self, system):
        name = self.systems[system]["file"]
        self.verify_file(name)
        return np.load(self.root / name, mmap_mode="r", allow_pickle=False)

    def ids(self, split="fixed"):
        return tuple(self.splits[split])

    def open(
        self, key, *, budget=0, noise=0, observation_seed=0, sensor_seed=0, pool_seed=0, offset=None
    ):
        return Session(self, key, budget, noise, observation_seed, sensor_seed, pool_seed, offset)

    def open_plan(self, plan_id):
        row = self.plans[plan_id]
        options = {k: int(row[k]) for k in ("budget", "observation_seed", "sensor_seed", "pool_seed")}
        return self.open(row["task_id"], noise=int(row["noise_percent"]), **options)


class Session:
    """Read-only task with a single purchase ledger shared by all callers."""

    def __init__(self, bank, key, budget, noise, observation_seed, sensor_seed, pool_seed, offset):
        task = bank.tasks[key]
        self._bank = bank
        self._task = task
        self._system = bank.systems[task["system"]]
        self._values = bank.reference(task["system"])
        self._budget = _check_index(budget, CFG["budgets"])
        self._noise = _check_index(noise, CFG["noise_percent"])
        if budget and task["role"] != "weak":
            raise PermissionError("Ordinary trials are fixed")
        split = "active" if budget else "fixed"
        if task["start"] in (1, 3):
            split = "reserve"
        self._split = ("extra_" if task["kind"] == "extra_null" else "") + split
        for seed in (observation_seed, sensor_seed, pool_seed):
            _check_index(seed, range(2**32))
        self._observation_seed = observation_seed
        pair = task["pair"]
        if offset is None:
            offset = int(rng("sensor", pair, sensor_seed).integers(CFG["window_offsets"]))
        self._offset = _check_index(offset, range(CFG["window_offsets"]))
        width = CFG["window_width"]
        columns = self._offset * (len(X) // CFG["window_offsets"]) + np.arange(width) - width // 2
        self._columns = columns % len(X)
        self._sensor_x = columns * (X[1] - X[0])
        self._frames = np.array(CFG["window_frames"])
        self._order = rng("order", pair, pool_seed).permutation(np.arange(POOL.start, POOL.stop))
        self._lock = Lock()
        self._actions = []

    @property
    def queries(self):
        with self._lock:
            return tuple(self._actions)

    def _read(self, slot, frames, sensors, coords):
        field = self._values[slot]
        values = np.array(field[np.ix_(frames, sensors)], copy=True)
        if self._noise:
            sigma = self._noise / 100 * np.std(field[0])
            noise = rng("noise", self._task["pair"], int(slot), self._observation_seed)
            pert = noise.standard_normal(field.shape)
            pert[0] = 0.0
            values += sigma * pert[np.ix_(frames, sensors)]
        return {"x": coords.copy(), "t": T[frames].copy(), "u": values}

    def initial(self):
        return self._read(self._task["start"], np.arange(len(T)), np.arange(len(X)), X)

    def public(self, *, first_only=False):
        result = {
            "boundary": "periodic",
            "period": float(2 * np.pi),
            "noise_percent": self._noise,
            "budget": 0 if first_only else self._budget,
        }
        if result["budget"]:
            result.update(
                action_x=X.tolist(),
                sensor_x=self._sensor_x.tolist(),
                sensor_t=T[self._frames].tolist(),
            )
        return result

    def handout(self, *, first_only=True):
        result = dict(
            alias=token_hex(16), metadata=self.public(first_only=first_only), initial=self.initial()
        )
        if not first_only and self._budget:
            result["pool"] = self.pool()
        return result

    def pool(self):
        if self._budget == 0:
            raise PermissionError("Fixed trial has no action pool")
        return np.array(self._values[self._order, 0], copy=True)

    def query(self, action):
        _check_index(action, range(len(self._order)))
        with self._lock:
            if action in self._actions:
                raise ValueError("Action already selected")
            if len(self._actions) >= self._budget:
                raise PermissionError("Budget exhausted")
            result = self._read(self._order[action], self._frames, self._columns, self._sensor_x)
            self._actions.append(action)
            return result


def export(bank, destination):
    """Host staging copies. Flat names hide families, but stable keys must stay private."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError("Use a fresh destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "packets"
        for folder in ("fixed", "pool"):
            (root / folder).mkdir(parents=True)
        for key in bank.ids("fixed") + bank.ids("extra_fixed"):
            np.savez(root / "fixed" / f"{key}.npz", **bank.open(key).initial())
        for key in bank.ids("active") + bank.ids("extra_active"):
            s = bank.open(key, budget=10)
            np.save(root / "pool" / f"{key}.npy", s.pool(), allow_pickle=False)
            save_json(root / "pool" / f"{key}.json", s.public())
        save_json(
            root / "checksums.json",
            {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.glob("*/*"))},
        )
        root.rename(destination)
