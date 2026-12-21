"""Independent numerical, protocol, packet and evidence checks. No baseline runs."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .dataset import Bank
from .design import CATALOG, CONFIG, DEFAULT, NEW, engine, manifest, registry, save, write_rows
from .evaluation import _evidence
from .scoring import score


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def _check_tables(bank):
    for name in ("data", "inputs"):
        path = bank.root / name
        require(
            manifest(path) == json.loads((path / "checksums.json").read_text(encoding="utf8")),
            f"Contents of {name} differ from checksums",
        )
    systems, tasks, inventory, plans = registry()
    require(
        [r["id"] for r in CATALOG] == list(range(1, 21)) and len(set(r["key"] for r in CATALOG)) == 20,
        "Expected 20 distinct catalogue entries",
    )
    require(
        len(NEW) == 8
        and len(systems) == 36
        and len(inventory) == 1188
        and len(plans) == len(bank.plans) == 252,
        "Unexpected physics panel size",
    )
    require(
        len(tasks) == 120
        and len(bank.transfer) == 40
        and len({r["trajectory_id"] for r in inventory}) == 1188,
        "Invalid registered preparations",
    )
    for filename, expected in (
        ("inventory", inventory),
        ("plans", plans),
        ("transfer", bank.transfer),
    ):
        with (bank.root / "data" / (filename + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        require(rows == [{k: str(v) for k, v in row.items()} for row in expected], filename)
    for pid in bank.plans:
        bank.open_plan(pid)
    for tid, row in tasks.items():
        if row["reserve"]:
            continue
        fixed = bank.root / "inputs" / "fixed" / (tid + ".npz")
        expected = bank.open(tid).initial()
        with np.load(fixed, allow_pickle=False) as packet:
            require(
                set(packet.files) == set(expected)
                and all(np.array_equal(packet[k], v) for k, v in expected.items()),
                "Initial packet mismatch",
            )
        if row["role"] == "weak":
            pool = bank.root / "inputs" / "pool"
            session = bank.open(tid, budget=10)
            session.lock(None)
            packet = session.handout(first_only=False)
            require(
                np.array_equal(np.load(pool / (tid + ".npy"), allow_pickle=False), packet["pool"])
                and json.loads((pool / (tid + ".json")).read_text(encoding="utf8"))
                == packet["metadata"],
                "Pool packet mismatch",
            )
    require(
        len(manifest(bank.root / "inputs")) == 108,
        "Expected 60 first observations and 24 pools with geometry",
    )


def _check_fields(bank):
    hashes = {}
    reports = {}
    for name, world in bank.systems.items():
        dim = world["dimension"]
        mod = engine(dim)
        p = CONFIG["profiles"].index(world["profile"])
        values = bank.reference(name)
        if dim == 1:
            fields = values[[0, 1, *range(36, 46)], 0]
            amplitudes = 2 * np.abs(np.fft.rfft(fields, norm="forward")[:, 1:]).sum(axis=1)
            require(
                np.allclose(fields.mean(axis=1), 0.31, atol=1e-12, rtol=0)
                and np.allclose(amplitudes, 0.30, atol=1e-12, rtol=0),
                "1D initial amplitude fingerprint",
            )
        for i, field in enumerate(values[:, 0]):
            k = (world["cluster"], i)
            h = sha256(field.tobytes()).hexdigest()
            require(hashes.setdefault(k, h) == h, "Mismatched preparations")
        truth = world["rhs"]
        hit = score(truth, truth, dimension=dim)
        require(hit["certified_correct"] and hit["within_5pct"], "Reference scoring failure")
        extra = (world["kind"] == "control",) if dim == 1 else ()
        reports[name] = mod.check(world["law"], p, *extra, values)
        require(
            reports[name]["max_refinement_error"] < CONFIG["refinement_tolerance"], "Refinement error"
        )
        print("Verified", name, flush=True)
    require(len(set(hashes.values())) == len(hashes) == 573, "Unexpected repeated preparation")
    return reports


def _check_pairs(bank):
    rows = []
    for pid, plan in bank.plans.items():
        if plan["noise_percent"] != 1 or plan["kind"] != "target":
            continue
        s = bank.open_plan(pid)
        start = _evidence(s, ())
        if plan["role"] == "ordinary":
            require(not start["ambiguous"], "Ordinary trajectory below separation threshold")
            continue
        require(start["ambiguous"], "Expected unresolved challenge at 1% noise")
        if plan["split"] != "active":
            continue
        s.lock(None)
        pool = s.pool()
        spectrum = np.abs(np.fft.rfft(pool))
        energy = np.sum(pool**2, axis=1)
        power_span = float(np.ptp(energy) / energy.max())
        amplitude_span = float(np.max(np.ptp(spectrum, axis=0)) / spectrum.max())
        require(max(power_span, amplitude_span) < 1e-12, "Unequal probe energy or Fourier magnitudes")
        require(
            all(
                np.array_equal(s._values[4 + j, 0], np.roll(s._values[4, 0], 8 * j)) for j in range(32)
            ),
            "Not a translated pulse pool",
        )
        ds = [_evidence(s, (i,))["nearest_pair_sigma"] for i in range(32)]
        useful = sum(d >= start["evidence_threshold"] for d in ds)
        require(0 < useful < 32, "Require both discriminating and redundant choices")
        rows.append(
            dict(
                system=plan["system"],
                initial_sigma=start["nearest_pair_sigma"],
                min_sigma=min(ds),
                max_sigma=max(ds),
                useful_at_one=useful,
                relative_energy_span=power_span,
                relative_spectrum_span=amplitude_span,
            )
        )
    require(len(rows) == 12, "Incomplete paired panels")
    return rows


def verify(bundle=DEFAULT, report=None):
    dest = Path(report if report is not None else DEFAULT.parent / "audit_physics").resolve()
    if dest.exists() or dest.is_relative_to(Path(bundle).resolve()):
        raise FileExistsError("Use a new report directory outside the data bundle")
    bank = Bank(bundle)
    _check_tables(bank)
    rows = _check_pairs(bank)
    fields = _check_fields(bank)
    stats = dict(
        version=CONFIG["version"],
        numpy=np.__version__,
        configurations=len(NEW),
        total_catalogue=len(CATALOG),
        worlds=len(fields),
        unique_initial_fields=573,
        trajectories_1d=1104,
        trajectories_2d=84,
        trajectories=1188,
        plans=len(bank.plans),
        transfer_overlay=len(bank.transfer),
        packets=60,
        pools=24,
        max_refinement_error_by_dimension={
            str(dim): max(
                row["max_refinement_error"]
                for name, row in fields.items()
                if bank.systems[name]["dimension"] == dim
            )
            for dim in [1, 2]
        },
        max_weak_initial_sigma_1pct=max(r["initial_sigma"] for r in rows),
        useful_placements_1pct=[fn(r["useful_at_one"] for r in rows) for fn in (min, max)],
        max_relative_energy_span=max(r["relative_energy_span"] for r in rows),
        max_relative_spectrum_span=max(r["relative_spectrum_span"] for r in rows),
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as stage:
        path = Path(stage) / "report"
        path.mkdir()
        save(path / "validation.json", stats)
        save(path / "systems.json", fields)
        write_rows(path / "pairs.csv", rows)
        path.rename(dest)
    return stats
