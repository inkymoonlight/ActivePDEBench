"""Deterministic data qualification. Does not run a discovery or sampling method."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import csv
import json
from pathlib import Path
import platform

import numpy as np
import sympy

from expansion.dataset_ext import Bank
from expansion.design_ext import (
    CFG,
    POOL,
    ROLES,
    T,
    X,
    digest,
    plans,
    prepare,
    save_csv,
    save_json,
    token,
    world_set,
)
from expansion.numerics_ext import solve
from apb.observation import forward_residual
from expansion.scoring_ext import score


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def refine_all(values, law, params):
    """Double both grid and internal time resolution for every row, including shifts."""
    fx = np.arange(2 * len(X)) * np.pi / len(X)
    maximum = 0.0
    for start in range(0, len(values), 12):
        sample = values[start : start + 12]
        sp = np.fft.rfft(sample[:, 0], norm="forward")
        sp[:, -1] *= 0.5
        fine = np.fft.irfft(sp, n=len(fx), norm="forward")
        reference = solve(fx, T, fine, law, params, refine=2)[:, :, ::2]
        rel = np.linalg.norm(reference - sample, axis=(1, 2)) / np.linalg.norm(reference, axis=(1, 2))
        require(
            np.isfinite(rel).all() and rel.max() < 1e-5, f"{law} resolution discrepancy: {rel.max()}"
        )
        maximum = max(maximum, float(rel.max()))
    return maximum


def check_system(system, values, entry, initial):
    law, params = entry["law"], entry["params"]
    require(
        values.shape == (46, 101, 256) and values.dtype == np.float64 and np.isfinite(values).all(),
        system,
    )
    require(np.array_equal(values[:, 0], initial), "Initial-shape mismatch")
    for i in range(32):
        require(np.array_equal(np.roll(values[4], 8 * i, axis=1), values[i + 4]), "Translation defect")
    peaks = np.max(abs(initial), axis=1)
    require(peaks[41:].min() > peaks[:41].max(), "Initial OOD ranges overlap")
    require(peaks[2:4].max() < peaks[:2].min(), "Weak field contrast")
    record = dict(
        system=system,
        kind=entry["kind"],
        law=law,
        rows=len(values),
        rhs=entry["rhs"],
        vmin=float(values.min()),
        vmax=float(values.max()),
        pool_peak=float(peaks[4]),
        ood_peak_min=float(peaks[41:].min()),
        ood_peak_max=float(peaks[41:].max()),
        mean_drift=None,
        min_diffusivity=None,
        min_denominator=None,
        pool_ku=None,
    )
    if entry["group"] != "E03":
        require(values.min() > 0, "Reference field crossed zero")
    if law in ("E01", "heat"):
        drift = float(np.abs(values.mean(axis=-1) - values[:, 0].mean(axis=1)[:, None]).max())
        lower = params["D"] + params.get("b", 0) * record["vmin"]
        require(drift < 1e-10 and lower >= 0.05, "Heat invariant failed")
        record.update(mean_drift=drift, min_diffusivity=lower)
    if law == "E02":
        lower = 1 + params["k"] * record["vmin"]
        ku = params["k"] * peaks[4]
        require(
            lower >= 1 and 2 <= ku <= 5 and values.max() < 8, "E02 denominator or saturation bound"
        )
        record.update(min_denominator=lower, pool_ku=float(ku))
    if law == "E03":
        require(
            2 <= peaks[4] <= 2.6 and 3.2 <= peaks[41:].min() and peaks[41:].max() <= 3.8, "Sine ranges"
        )
    std = initial.std(axis=1)
    require(np.all(std > 0), "Noise scale")
    snr = np.sqrt(np.mean(values[2:4, 1:].std(axis=2) ** 2, axis=1)) / (0.01 * std[2:4])
    require(min(snr) > 10, "Reference variation is swamped")
    record["min_weak_fluctuation_snr_1pct"] = float(min(snr))
    record["max_refinement_error"] = refine_all(values, law, params)
    return record


def check_block(cluster, initial, matched):
    require(len(np.unique(initial, axis=0)) == 46, "Repeated preparation")
    fields = initial[POOL]
    energy = (fields**2).sum(axis=1)
    amplitude = np.abs(np.fft.rfft(fields, axis=1))
    relative_energy = float(np.ptp(energy) / energy[0])
    spectrum_diff = float(np.max(abs(amplitude - amplitude[0])) / amplitude.max())
    require(
        max(relative_energy, spectrum_diff) < 1e-12 and np.ptp(fields.mean(axis=1)) < 1e-12,
        "Static amplitude or spectral cue",
    )
    for (a, u), (b, v) in combinations(matched.items(), 2):
        sigmas = 0.01 * initial.std(axis=1)
        difference = u[:, 1:] - v[:, 1:]
        distance = np.linalg.norm(difference, axis=(1, 2)) / sigmas
        require(np.all(distance[2:4] < 1), "Weak pair fails the 1% criterion")
        require(
            min(distance[:2].min(), distance[36:].min()) > 10,
            "Insufficient contrast outside challenge",
        )
        block = difference[POOL][:, np.array(CFG["window_frames"]) - 1]
        by_offset = []
        for offset in range(32):
            sensors = (offset * 8 + np.arange(-8, 8)) % len(X)
            by_offset.append(np.linalg.norm(block[:, :, sensors], axis=(1, 2)) / sigmas[POOL])
        all_windows = np.array(by_offset)
        require(
            np.allclose(
                np.sort(all_windows, axis=0),
                np.sort(all_windows[:, 0])[:, None],
                rtol=1e-10,
                atol=1e-10,
            ),
            "Aperture imbalance",
        )
        require(
            np.all(all_windows.min(axis=1) < 1) and np.all(all_windows.max(axis=1) > 10),
            "No weak or strong placement",
        )
        single = all_windows[0]
        yield dict(
            cluster=cluster,
            left=a,
            right=b,
            weak_joint_max_1pct=float(distance[2:4].max()),
            ordinary_joint_min_1pct=float(distance[:2].min()),
            window_joint_min_1pct=float(single.min()),
            window_joint_median_1pct=float(np.median(single)),
            window_joint_max_1pct=float(single.max()),
            windows_reaching_2sigma=int((single >= 2).sum()),
            windows_total=len(single),
            hidden_joint_min_1pct=float(distance[36:].min()),
            relative_energy_range=relative_energy,
            max_relative_spectrum_delta=spectrum_diff,
        )


def verify_files(root):
    hashes = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
    all_paths = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(all_paths == set(hashes) | {"checksums.json"}, "File inventory mismatch")
    for name, expected in hashes.items():
        require(digest(root / name) == expected, name)
    return len(all_paths)


def verify_handouts(bank, inputs):
    for key in bank.ids("fixed") + bank.ids("extra_fixed"):
        s = bank.open(key)
        with np.load(inputs / "fixed" / f"{key}.npz", allow_pickle=False) as arrays:
            require(set(arrays.files) == {"x", "t", "u"}, "Unexpected field")
            require(
                all(np.array_equal(arrays[k], v) for k, v in s.initial().items()), "Release mismatch"
            )
    for key in bank.ids("active") + bank.ids("extra_active"):
        s = bank.open(key, budget=10)
        require(
            np.array_equal(np.load(inputs / "pool" / f"{key}.npy", allow_pickle=False), s.pool()), key
        )
        require(
            s.public() == json.loads((inputs / "pool" / f"{key}.json").read_text(encoding="utf-8")),
            key,
        )
    for pair in {t["pair"] for t in bank.tasks.values()}:
        members = [k for k, row in bank.tasks.items() if row["pair"] == pair]
        sessions = [
            bank.open(key, budget=1 if bank.tasks[key]["role"] == "weak" else 0, noise=1)
            for key in members
        ]
        master = sessions[0]
        for other in sessions[1:]:
            require(master.public() == other.public(), "Unequal access")
            require(np.array_equal(master.initial()["u"][0], other.initial()["u"][0]), "Different IC")
            if master.public()["budget"]:
                require(np.array_equal(master.pool(), other.pool()), "Different action preview")
    for offset in range(32):
        s = bank.open(bank.ids("active")[0], budget=1, offset=offset)
        window = s.query(0)
        require(np.allclose(np.diff(window["x"]), X[1]), "Seam error")
        require(
            not forward_residual(X, T, s._values[s._order[0]], window).any(), "Projection mismatch"
        )


def verify(data, inputs, report):
    data, inputs, report = map(Path, (data, inputs, report))
    if report.exists():
        raise FileExistsError(report)
    bank = Bank(data)
    nfiles = verify_files(data)
    ninputs = verify_files(inputs)
    require((nfiles, ninputs) == (28, 85), "Incomplete file inventory")
    with (data / "inventory.csv").open(encoding="utf-8-sig", newline="") as f:
        inventory = list(csv.DictReader(f))
    require(len(inventory) == len({r["trajectory_id"] for r in inventory}) == 966, "Trajectory count")
    require(len(bank.systems) == 21 and len(bank.tasks) == 84, "System or start count")
    require(
        Counter(r["kind"] for r in inventory) == {"positive": 414, "null": 414, "extra_null": 138},
        "Truth or control count",
    )
    require(len(bank.plans) == 189, "Plan count")
    for expected in plans(bank.tasks, bank.splits):
        row = bank.plans[expected["plan_id"]]
        require(row == {k: str(v) for k, v in expected.items()}, "Plan mismatch")
        bank.open_plan(row["plan_id"])
    reach = Counter()
    rows = []
    pairs = []
    signatures = set()
    for group in CFG["mechanisms"]:
        for p, profile in enumerate(CFG["profiles"]):
            cluster = f"{group}_{profile}"
            initial = prepare(group, p)
            before = len(signatures)
            signatures.update(sha256(x.tobytes()).digest() for x in initial)
            require(len(signatures) - before == 46, "IC repeated across clusters")
            matched = {}
            for law, params, rhs in world_set(group, p):
                system = f"{cluster}_{law}"
                entry = bank.systems[system]
                require(entry["rhs"] == rhs and entry["params"] == params, "Label mismatch")
                values = matched[law] = bank.reference(system)
                record = check_system(system, values, entry, initial)
                # Integrity fixture using the analytic reference, never a discovery score.
                test = score(rhs, rhs, reference=(X, values[36:41, 0]))
                require(
                    test["status"] == "correct" and test["within_5pct"],
                    "Reference normalization error",
                )
                rows.append(record)
                for i in range(4):
                    key = token("task", system, i)
                    require(bank.tasks[key]["role"] == ROLES[i], "Task mismatch")
                    if i in (0, 2):
                        reach[entry["kind"] + "_" + ROLES[i]] += 1
            pairs.extend(check_block(cluster, initial, matched))
    verify_handouts(bank, inputs)
    stats = dict(
        version=CFG["version"],
        python=platform.python_version(),
        numpy=np.__version__,
        sympy=sympy.__version__,
        data_files=nfiles,
        input_files=ninputs,
        systems=len(rows),
        clusters=9,
        unique_initial_fields=len(signatures),
        trajectories=len(inventory),
        by_kind=Counter(item["kind"] for item in inventory),
        per_split={k: len(v) for k, v in bank.splits.items()},
        main_starts=reach,
        planned_by_tier=Counter(
            r["tier"] + "/" + r["split"] + "/" + r["phase"] for r in bank.plans.values()
        ),
        max_refinement_error=max(r["max_refinement_error"] for r in rows),
        max_energy_difference=max(r["relative_energy_range"] for r in pairs),
        max_spectrum_difference=max(r["max_relative_spectrum_delta"] for r in pairs),
        compared_pairs=len(pairs),
        worst_weak_margin_at_1pct=max(r["weak_joint_max_1pct"] for r in pairs),
        data_checksum=digest(data / "checksums.json"),
        input_checksum=digest(inputs / "checksums.json"),
    )
    report.mkdir(parents=True)
    save_csv(report / "systems.csv", rows)
    save_csv(report / "rival_checks.csv", pairs)
    save_json(report / "validation.json", stats)
    return stats
