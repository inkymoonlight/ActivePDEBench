"""Trusted orchestration. Send array copies and public metadata across an isolated boundary."""

from copy import deepcopy
import csv
import json
from pathlib import Path
from secrets import token_hex
from threading import Lock

import numpy as np

from .design import CFG, DATA, T, X, sensor_columns, spread, stream
from .build import digest
from .registry import condition


def _choice(value, choices):
    if type(value) is not int or value not in choices:
        raise ValueError(f"Expected an integer in {choices}")
    return value


class Bank:
    def __init__(self, root=DATA):
        self.root = Path(root)
        self.hashes = json.loads((self.root / "checksums.json").read_text(encoding="utf-8"))
        self.checked = set()

        def load(name):
            self.check(name)
            return json.loads((self.root / name).read_text(encoding="utf-8"))

        if load("protocol.json") != CFG:
            raise ValueError("Protocol mismatch")
        self.systems = load("systems.json")
        self.tasks = load("tasks.json")
        self.splits = load("splits.json")
        self._plans = None

    def check(self, name):
        if name not in self.checked:
            if digest(self.root / name) != self.hashes[name]:
                raise ValueError(f"Integrity check failed for {name}")
            self.checked.add(name)

    def ids(self, path):
        node = self.splits
        for part in path.split("/"):
            node = node[part]
        if not isinstance(node, list):
            raise ValueError(f"Specify a subset from {list(node)}")
        return tuple(node)

    def reference(self, system, *, shifted=False):
        name = self.systems[system]["shift_file" if shifted else "file"]
        if name is None:
            raise ValueError("No shifted initial conditions for this track")
        self.check(name)
        return np.load(self.root / name, allow_pickle=False, mmap_mode="r")

    def open(self, key, **options):
        return Session(self, key, **options)

    def plan(self, plan_id):
        """Read a trusted plan row. Use the returned seeds only in the host."""
        if self._plans is None:
            self.check("plans.csv")
            with (self.root / "plans.csv").open(encoding="utf-8-sig", newline="") as f:
                self._plans = {r["plan_id"]: r for r in csv.DictReader(f)}
        row = self._plans[plan_id].copy()
        for name in (
            "start",
            "repeat_id",
            "noise_percent",
            "stride",
            "budget",
            "parameter_seed",
            "trajectory_seed",
            "observation_seed",
            "sensor_seed",
            "pool_seed",
            "sampling_seed",
            "algorithm_seed",
        ):
            row[name] = int(row[name]) if row[name] else None
        return row

    def open_plan(self, plan_id, *, supervision="unlabelled"):
        row = self.plan(plan_id)
        options = dict(
            budget=row["budget"],
            noise=row["noise_percent"],
            stride=row["stride"],
            observation_seed=row["observation_seed"],
            sensor_seed=row["sensor_seed"],
            pool_seed=row["pool_seed"],
        )
        if row["phase"] == "independent":
            if supervision != "unlabelled":
                raise PermissionError("Supervised development requires a source split")
            return self.open(row["task_id"], **options), None
        return self.transfer(
            row["split"], row["phase"], row["task_id"], supervision=supervision, **options
        )

    def transfer(self, split, phase, key, *, supervision, **options):
        valid_splits = {"parameter_transfer", "generalization"}
        valid_splits.update(
            prefix + "/" + f for f in CFG["families"] for prefix in ("family_transfer", "family_ood")
        )
        if split not in valid_splits or "/" in phase:
            raise ValueError("Unknown transfer split or phase")
        if supervision not in ("unlabelled", "source_labelled"):
            raise ValueError("Declare the development supervision track")
        try:
            allowed = self.ids(f"{split}/{phase}")
        except KeyError as exc:
            raise ValueError("Unknown phase") from exc
        if key not in allowed:
            raise PermissionError("Task outside partition")
        if phase.endswith("_ordinary") and phase != "id_ordinary" and options.get("budget", 0) != 0:
            raise PermissionError("Ordinary transfer uses the fixed input")
        if phase.endswith("_challenge") and options.get("budget", 0) < 1:
            raise PermissionError("Active transfer requires a positive budget")
        if (
            phase in ("source", "validation")
            and options.get("noise", 0) not in CFG["plans"]["core"]["noise_percent"]
        ):
            raise PermissionError("5% and 10% are reserved for OOD evaluation")
        session = self.open(key, **options)
        session._phase = phase
        label = None
        if phase == "source" and supervision == "source_labelled":
            label = deepcopy(session._system["coefficients"])
        return session, label


class Session:
    """Budget is local to a host-owned session. Never give the method this object."""

    def __init__(
        self,
        bank,
        key,
        *,
        budget=0,
        noise=0,
        replicate=0,
        stride=1,
        mode=None,
        offset=None,
        observation_seed=None,
        sensor_seed=0,
        pool_seed=0,
    ):
        task = bank.tasks[key]
        self._system = bank.systems[task["system"]]
        self._group = task["group"]
        self._start = task["start"]
        self._seq = self._group == "sequential"
        self._bank = bank
        self._phase = "independent"
        self._values = bank.reference(task["system"])
        self._budget = _choice(budget, [0, 1, 2] if self._seq else CFG["budgets"])
        plan = CFG["plans"]["extended"]
        self._noise = _choice(
            noise, CFG["feedback_noise_percent"] if self._seq else plan["noise_percent"]
        )
        self._stride = _choice(stride, [1] if self._seq else CFG["density_strides"])
        # replicate is the compatibility alias of the observation stream only.
        repeat = _choice(replicate, plan["replicates"])
        if observation_seed is not None and repeat:
            raise ValueError("Pass either observation_seed or replicate")
        self._observation_seed = (
            repeat if observation_seed is None else _choice(observation_seed, range(2**32))
        )
        sensor_seed = _choice(sensor_seed, range(2**32))
        pool_seed = _choice(pool_seed, range(2**32))
        # Match random conditions across the ID/parameter pair and between
        # the ordinary and shifted starting state of a single physical system.
        group, profile, anchor = condition(task)
        self._key = (group, profile)
        self._t = np.linspace(0.0, 3.0, len(T)) if self._seq else T
        self.mode = ("feedback" if self._seq else "window") if mode is None else mode
        if self.mode not in (("feedback",) if self._seq else ("window", "full")):
            raise ValueError("Invalid action protocol")
        ic_control = task["code"].startswith("I") and self._start in (0, 50)
        if (
            self._budget
            and not ic_control
            and self._start not in ((0,) if self._seq else (4, 5, 6, 7))
        ):
            raise PermissionError("Ordinary starts are fixed")
        if self.mode == "window":
            if offset is None:
                offset = int(stream("window", *self._key, sensor_seed, anchor).integers(32))
            columns = sensor_columns(_choice(offset, range(32)))
            self._frames = np.array(CFG["window_frames"])
        else:
            if offset is not None:
                raise ValueError("Full readout has no aperture")
            columns = np.arange(len(X))
            self._frames = np.arange(1, len(T))
        columns = columns[::stride]
        self._sensors = columns % len(X)
        self._sensor_x = columns * (X[1] - X[0])
        self._frames = self._frames[::stride]
        self._order = stream("pool", *self._key, pool_seed, anchor).permutation(32) + (
            1 if self._seq else 8
        )
        self._lock = Lock()
        self._queries = []

    @property
    def queries(self):
        with self._lock:
            return tuple(self._queries)

    def _read(self, slot, frames, sensors, coordinates):
        if slot == 50:
            clean = self._bank.reference(self._system["system"], shifted=True)[0]
        else:
            clean = self._values[slot]
        u = np.array(clean[np.ix_(frames, sensors)], copy=True)
        if self._noise:
            sigma = self._noise / 100 * spread(clean[0])
            # Noise is anchored to the same physical readings for all subgrids.
            errors = stream(
                "noise", *self._key, self._observation_seed, int(slot) % 50
            ).standard_normal(clean.shape)
            errors[0] = 0.0
            u += sigma * errors[np.ix_(frames, sensors)]
        return dict(x=coordinates.copy(), t=self._t[frames].copy(), u=u)

    def initial(self):
        idx = np.arange(len(T))[:: self._stride]
        return self._read(self._start, idx, np.arange(len(X))[:: self._stride], X[:: self._stride])

    def public(self):
        result = dict(
            boundary="periodic",
            period=float(2 * np.pi),
            budget=self._budget,
            noise_percent=self._noise,
        )
        if self._budget:
            result.update(
                action_x=X.tolist(),
                sensor_x=self._sensor_x.tolist(),
                sensor_t=self._t[self._frames].tolist(),
            )
        if self._seq:
            worlds = [
                s["coefficients"]
                for s in self._bank.systems.values()
                if s["group"] == self._group and s["profile"] == self._system["profile"]
            ]
            result["candidates"] = deepcopy(worlds)
        return result

    def handout(self, *, first_only=False):
        """Hide the action pool and sensor coordinates until the B=0 submission."""
        metadata = self.public()
        if first_only:
            metadata["budget"] = 0
            for key in ("action_x", "sensor_x", "sensor_t"):
                metadata.pop(key, None)
        packet = dict(alias=token_hex(16), metadata=metadata, initial=self.initial())
        if self._budget and not first_only:
            packet["pool"] = self.pool()
        return packet

    def pool(self):
        if not self._budget:
            raise PermissionError("Pool access requires positive budget")
        return np.array(self._values[self._order, 0], copy=True)

    def query(self, action):
        _choice(action, range(32))
        with self._lock:
            if action in self._queries:
                raise ValueError("Duplicate action")
            if len(self._queries) >= self._budget:
                raise PermissionError("Budget exhausted")
            values = self._read(int(self._order[action]), self._frames, self._sensors, self._sensor_x)
            self._queries.append(action)
            return values
