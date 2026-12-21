"""Host sessions with isolated handouts, immutable claims and a single query ledger."""

from copy import deepcopy
import json
from pathlib import Path
from secrets import token_hex
from threading import RLock

import numpy as np

from .design import (
    CONFIG,
    DEFAULT,
    NOISE,
    digest,
    engine,
    manifest,
    registry,
    rng,
    save,
    transfer_rows,
)


def _index(value, allowed):
    if type(value) is not int or value not in allowed:
        raise ValueError("Invalid index or protocol setting")
    return value


class Bank:
    """Open a trusted local bundle. Metadata and reference arrays stay on the host."""

    def __init__(self, root=DEFAULT):
        self.root = Path(root).resolve()
        data = self.root / "data"
        self._hashes = json.loads((data / "checksums.json").read_text(encoding="utf-8"))
        self._checked = set()
        self.systems, self.tasks, _, plans = registry()
        self.plans = {row["plan_id"]: row for row in plans}
        self.transfer = transfer_rows(plans)
        for name, expected in (("protocol", CONFIG), ("systems", self.systems), ("tasks", self.tasks)):
            if json.loads(self._check(name + ".json").read_text(encoding="utf-8")) != expected:
                raise ValueError(f"Different {name} registry")
        for name in ("inventory.csv", "plans.csv", "transfer.csv"):
            self._check(name)

    def _check(self, name):
        path = self.root / "data" / name
        if name not in self._checked:
            if digest(path) != self._hashes[name]:
                raise ValueError(f"Integrity check failed for {name}")
            self._checked.add(name)
        return path

    def reference(self, system):
        return np.load(self._check(self.systems[system]["file"]), mmap_mode="r", allow_pickle=False)

    def ids(self, *, dimension=1, split="fixed", phase="heldout", noise=1):
        """Host-side selection. Returns plan IDs, never stable keys for the method."""
        _index(dimension, (1, 2))
        _index(noise, NOISE)
        if split not in ("fixed", "active") or phase not in ("development", "heldout"):
            raise ValueError("Invalid split or phase")
        if dimension == 2 and split != "fixed":
            raise ValueError("2D supports fixed observation only")
        return tuple(
            k
            for k, r in self.plans.items()
            if (r["dimension"], r["split"], r["phase"], r["noise_percent"])
            == (dimension, split, phase, noise)
        )

    def open_plan(self, plan_id):
        return Session(self, self.plans[plan_id])

    def open(self, task_id, *, budget=0, noise=0, observation_seed=0, pool_seed=0):
        """Non-primary runs (extra observation draws, reserve starts or alternate caps)."""
        return Session(
            self,
            dict(
                **self.tasks[task_id],
                plan_id=None,
                split="active" if budget else "fixed",
                budget=budget,
                noise_percent=noise,
                observation_seed=observation_seed,
                pool_seed=pool_seed,
            ),
        )


class Session:
    def __init__(self, bank, row):
        self._bank = bank
        self._row = dict(row)
        self._budget = _index(row["budget"], CONFIG["budgets"])
        self._noise = _index(row["noise_percent"], NOISE)
        if self._budget and (row["role"] != "weak" or row["dimension"] != 1):
            raise PermissionError("Only 1D weak starts permit purchases")
        for k in ("observation_seed", "pool_seed"):
            _index(row[k], range(2**32))
        self._values = bank.reference(row["system"])
        self._mod = engine(row["dimension"])
        self._lock = RLock()
        self._claims = {}
        self._sealed = False
        self._actions = []
        if self._budget:
            self._order = rng("order", row["preparation_id"], row["pool_seed"]).permutation(
                np.arange(4, 36)
            )
            width = CONFIG["window_width"]
            offset = self._mod.offset(row["law"], CONFIG["profiles"].index(row["profile"]))
            col = offset * (len(self._mod.X) // 32) + np.arange(width) - width // 2
            self._columns = col % len(self._mod.X)
            self._coords = col * (self._mod.X[1] - self._mod.X[0])
            self._frames = np.asarray(CONFIG["window_frames"])

    @property
    def queries(self):
        with self._lock:
            return tuple(self._actions)

    def _observed(self, slot):
        data = self._values[slot]
        u = np.array(data, copy=True)
        if self._noise:
            gen = rng("noise", self._row["preparation_id"], int(slot), self._row["observation_seed"])
            u[1:] += self._noise / 100 * np.std(u[0]) * gen.standard_normal(u[1:].shape)
        return u

    def initial(self):
        packet = dict(x=self._mod.X.copy(), t=self._mod.T.copy(), u=self._observed(self._row["start"]))
        if self._row["dimension"] == 2:
            packet["y"] = self._mod.Y.copy()
        return packet

    def _unlocked(self):
        if not self._budget or 0 not in self._claims or self._sealed:
            raise PermissionError("Requires an active session and a locked initial submission")

    def pool(self):
        with self._lock:
            self._unlocked()
            return np.array(self._values[self._order, 0], copy=True)

    def handout(self, *, first_only=True):
        meta = dict(
            boundary="periodic",
            period=float(2 * np.pi),
            noise_percent=self._noise,
            budget=0 if first_only else self._budget,
        )
        packet = dict(alias=token_hex(16), metadata=meta, initial=self.initial())
        if not first_only and self._budget:
            packet["pool"] = self.pool()
            meta.update(
                action_x=self._mod.X.tolist(),
                sensor_x=self._coords.tolist(),
                sensor_t=self._mod.T[self._frames].tolist(),
            )
        return packet

    def query(self, action):
        _index(action, range(32))
        with self._lock:
            self._unlocked()
            if action in self._actions:
                raise ValueError("Repeated action")
            if len(self._actions) >= self._budget:
                raise PermissionError("Budget exhausted")
            if len(self._actions) in CONFIG["budgets"] and len(self._actions) not in self._claims:
                raise PermissionError("Lock a prediction or abstain at the current checkpoint")
            slot = int(self._order[action])
            u = self._observed(slot)[np.ix_(self._frames, self._columns)]
            self._actions.append(action)
            return dict(x=self._coords.copy(), t=self._mod.T[self._frames].copy(), u=u)

    def lock(self, prediction, *, failed=False):
        """Append a submission. None denotes abstention. Never returns a score."""
        with self._lock:
            n = len(self._actions)
            if self._sealed or n in self._claims:
                raise PermissionError("This submission is locked")
            if type(failed) is not bool:
                raise ValueError("Expected boolean failure flag")
            if prediction is not None and not isinstance(prediction, (str, dict)):
                prediction = ""  # unsupported output, recorded as invalid by the scorer
            try:
                frozen = deepcopy(prediction)
            except (TypeError, ValueError, RecursionError):
                frozen = ""
            self._claims[n] = (frozen, failed)

    def seal(self):
        """Disable further queries and changes, including after voluntary early stopping."""
        with self._lock:
            if len(self._actions) not in self._claims:
                raise PermissionError("Lock the final decision before sealing")
            self._sealed = True


def export(bank, destination):
    """Private clean packets for host checks. Never distribute this directory to an entrant."""
    for folder in ("fixed", "pool"):
        (destination / folder).mkdir(parents=True)
    for tid, task in bank.tasks.items():
        if task["reserve"]:
            continue
        np.savez(destination / "fixed" / (tid + ".npz"), **bank.open(tid).initial())
        if task["role"] == "weak":
            session = bank.open(tid, budget=max(CONFIG["budgets"]))
            session.lock(None)
            packet = session.handout(first_only=False)
            np.save(destination / "pool" / (tid + ".npy"), packet["pool"], allow_pickle=False)
            save(destination / "pool" / (tid + ".json"), packet["metadata"])
    save(destination / "checksums.json", manifest(destination))
