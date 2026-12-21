"""Private design checks; no method, policy or fitted model is invoked."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import sequential
from .build import csv_out, digest, json_out
from .dataset import Bank
from .evaluation import evidence, evaluate
from .observation import forward_residual
from .design import CFG, PROFILES, T, X, STRIDE, distances, equations, prepare, sensor_indices, spread
from .registry import plans, counts
from .shift_fields import validate_shift
from .numerics import self_check, solve


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_partitions(bank):
    fixed, active, ordinary = [set(bank.ids(key)) for key in ("fixed", "active", "ordinary")]
    require(
        len(fixed) == 90 and len(active) == len(ordinary) == 45 and fixed == active | ordinary,
        "Expected 45+45 main tasks",
    )
    require(
        len(bank.ids("sequential")) == 20 and len(bank.ids("additional_starts")) == 270,
        "Auxiliary starts",
    )
    require(len(bank.tasks) == 767 and len(bank.systems) == 110, "Inventory")
    require(
        {(t["system"], t["start"]) for t in bank.tasks.values()}
        == {
            (s["system"], i)
            for s in bank.systems.values()
            for i in (
                [0]
                if s["group"] == "sequential"
                else [*range(8), 50]
                if s["code"].startswith("I")
                else range(8)
            )
        },
        "Unexpected start",
    )
    folds = {}
    for key in [
        "parameter_transfer",
        *(prefix + "/" + f for prefix in ("family_transfer", "family_ood") for f in CFG["families"]),
    ]:
        table = {
            part: bank.ids(key + "/" + part)
            for part in ("source", "validation", "target_ordinary", "target_challenge")
        }
        folds[key] = {part: len(ids) for part, ids in table.items()}
        id_targets = key.startswith("family_ood/")
        require(
            set(table["target_ordinary"])
            <= (set(bank.ids("generalization/id_ordinary")) if id_targets else ordinary)
            and set(table["target_challenge"])
            <= (set(bank.ids("generalization/id_challenge")) if id_targets else active),
            "Wrong target class",
        )
        sets = {part: {bank.tasks[k]["system"] for k in ids} for part, ids in table.items()}
        require(sets["target_ordinary"] == sets["target_challenge"], "Mismatched targets")
        grouped = []
        for part in ("source", "validation", "target_ordinary"):
            items = [bank.systems[k] for k in sets[part]]
            if key == "parameter_transfer":
                profiles = {"source": {1, 2, 3}, "validation": {4}, "target_ordinary": {5}}
                require({s["profile"] for s in items} == profiles[part], "Parameter split")
                grouped.append({(r["group"], r["profile"]) for r in items})
            else:
                if part == "target_ordinary":
                    require({r["family"] for r in items} == {key.split("/")[1]}, "Wrong family")
                grouped.append({(r["group"], r["profile"]) for r in items})
        require(sum(map(len, grouped)) == len(set.union(*grouped)), "Paired data crossing partitions")
        if key != "parameter_transfer":
            train = sets["source"] | sets["validation"]
            require(
                {bank.systems[k]["group"] for k in train}.isdisjoint(
                    {bank.systems[k]["group"] for k in sets["target_ordinary"]}
                ),
                "Paired family leak",
            )
    for part, valid in [("target_ordinary", ordinary), ("target_challenge", active)]:
        all_targets = [k for f in CFG["families"] for k in bank.ids(f"family_transfer/{f}/{part}")]
        require(len(all_targets) == 45 and set(all_targets) == valid, "Target fold coverage")
        id_targets = [k for f in CFG["families"] for k in bank.ids(f"family_ood/{f}/{part}")]
        require(
            len(id_targets) == 27
            and set(id_targets) == set(bank.ids("generalization/" + part.replace("target_", "id_"))),
            "OOD fold coverage",
        )
    for group, config in CFG["groups"].items():
        for eq in config["equations"]:
            rows = [equations(group, p)[eq] for p in range(len(PROFILES))]
            require(len({tuple(sorted(r.items())) for r in rows}) == len(PROFILES), "Repeated profile")
            for code, coeffs in zip(PROFILES[4:], rows[4:], strict=True):
                base = rows[:3] if code.startswith("I") else rows[:4]
                inside = all(
                    min(c[k] for c in base) <= v <= max(c[k] for c in base) for k, v in coeffs.items()
                )
                require(inside == code.startswith("I"), f"{eq} {code} wrong range")
    return folds


def reference_check(eq, u, coeff):
    """Seven predeclared slots, twice as many positions and finer steps."""
    slots = [0, 4, 8, 19, 39, 40, 49]
    initial = u[slots, 0]
    spectrum = np.fft.rfft(initial, norm="forward")
    spectrum[:, -1] /= 2
    fine_ic = np.fft.irfft(spectrum, n=2 * len(X), norm="forward")
    fine_x = np.arange(2 * len(X)) * np.pi / len(X)
    ref = solve(fine_x, T, fine_ic, coeff, refine=24 if eq == "kdv" else 4)[:, :, ::2]
    diff = np.linalg.norm(u[slots] - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
    require(max(diff) < 1e-5, f"{eq} refinement discrepancy {diff}")
    return float(max(diff))


def check_pool(u):
    fields = u[8:40, 0]
    power = np.abs(np.fft.rfft(fields - fields.mean(axis=1, keepdims=True), axis=-1))[:, 1:]
    deviation = np.max(abs(power - power[0])) / power.max()
    sigma_spread = np.ptp(spread(fields)) / spread(fields[0])
    require(deviation < 1e-12 and sigma_spread < 1e-12, "Non-matching pool spectra")
    for i in range(32):
        require(np.array_equal(u[8 + i], np.roll(u[8], i * STRIDE, axis=1)), "Translation mismatch")
    return float(deviation), float(sigma_spread)


def pair_geometry(group, p, left, right):
    require(np.array_equal(left[:, 0], right[:, 0]), "Nonidentical paired ICs")
    d = distances(left, right)
    if group in ("decay", "wave"):
        require(np.array_equal(left[4:8], right[4:8]), "Exact pair mismatch")
    else:
        require(min(d[4:8]) > 0 and max(d[4:8]) < 1, "Near pair is misclassified")
    require(min(d[:4]) > 10 and min(d[40:]) > 10, "Ordinary or holdout has insufficient contrast")
    diff = (left[8:40] - right[8:40])[:, CFG["window_frames"]]
    scales = 0.01 * spread(left[8:40, 0])
    all_windows = np.stack(
        [np.linalg.norm(diff[:, :, sensor_indices(i)], axis=(1, 2)) / scales for i in range(32)]
    )
    # All 32 variants of a fixed preselected action see the same utility spectrum.
    require(
        np.allclose(
            np.sort(all_windows, axis=0), np.sort(all_windows[:, 0])[:, None], rtol=1e-10, atol=1e-10
        ),
        "Aperture imbalance",
    )
    require(np.allclose(d[8:40], d[8], rtol=1e-10), "Control must be translation-invariant")
    window = all_windows[0]
    require(window.max() > 2 and window.min() < 1, "Missing probe contrast")
    return dict(
        group=group,
        profile=p + 1,
        initial_max_joint=float(d[4:8].max()),
        initial_max_per_value=float(d[4:8].max() / np.sqrt(100 * 256)),
        min_joint=float(window.min()),
        median_joint=float(np.median(window)),
        max_joint=float(window.max()),
        max_per_value=float(window.max() / np.sqrt(diff.shape[1] * CFG["window_width"])),
        full_joint=float(d[8]),
        rotations=32,
    )


def check_files(bank, inputs):
    for name in bank.hashes:
        bank.check(name)
    for root in [bank.root, inputs]:
        hashes = json.loads((root / "checksums.json").read_text(encoding="utf-8"))
        require(
            set(hashes)
            == {
                f.relative_to(root).as_posix()
                for f in root.rglob("*")
                if f.is_file() and f.name != "checksums.json"
            },
            "File list mismatch",
        )
        if root == inputs:
            require(all(digest(root / k) == v for k, v in hashes.items()), "Input digest mismatch")
    for track, limit in (("fixed", 0), ("active", 10), ("sequential", 2)):
        for key in bank.ids(track):
            session = bank.open(key, budget=limit)
            arrays = {} if track == "active" else session.initial()
            if limit:
                arrays["pool"] = session.pool()
                metadata = json.loads((inputs / track / (key + ".json")).read_text(encoding="utf-8"))
                require(metadata == session.public(), "Metadata mismatch")
            with np.load(inputs / track / (key + ".npz"), allow_pickle=False) as f:
                require(set(f.files) == set(arrays), "Unexpected input keys")
                require(
                    all(np.array_equal(f[k], v) for k, v in arrays.items()), "Incorrect data export"
                )
    for phase in (
        "id_ordinary",
        "id_challenge",
        "ood_param_ordinary",
        "ood_param_challenge",
        "ood_ic",
    ):
        for k in bank.ids("generalization/" + phase):
            with np.load(inputs / "generalization" / f"{k}.npz", allow_pickle=False) as f:
                require(set(f.files) == {"x", "t", "u"}, "Generalization input fields")
                require(
                    all(np.array_equal(f[n], v) for n, v in bank.open(k).initial().items()),
                    "Initial input drift",
                )
            if phase != "ood_param_ordinary":
                session = bank.open(k, budget=10)
                with np.load(inputs / "generalization_pool" / f"{k}.npz", allow_pickle=False) as f:
                    require(
                        f.files == ["pool"] and np.array_equal(f["pool"], session.pool()),
                        "Pool mismatch",
                    )
                meta = json.loads(
                    (inputs / "generalization_pool" / f"{k}.json").read_text(encoding="utf-8")
                )
                require(meta == session.public(), "Generalization metadata")
    require(len(hashes) == 572, "Missing or unexpected released files")
    return len(hashes)


def audit_registry(bank, matrix):
    def read(name):
        with (bank.root / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    inventory = read("inventory.csv")
    keys = {r["trajectory_id"]: r for r in inventory}
    require(len(keys) == len(inventory) == 6350, "Trajectory count")
    require(len({r["physics_id"] for r in inventory}) == 110, "Physics count")
    require(len({r["plan_id"] for r in matrix}) == len(matrix) == len(read("plans.csv")), "Plan count")
    for row in matrix:
        source = keys[row["trajectory_id"]]
        require(
            source["role"] not in ("probe", "hidden", "hidden_shift"), "A plan uses protected data"
        )
        require(
            source["physics_id"] == row["physics_id"] and source["id"] == row["task_id"],
            "Plan mismatched",
        )
        require(bank.plan(row["plan_id"]) == row, "Plan did not round trip")
        if row["phase"] in ("source", "validation"):
            require(
                row["noise_percent"] <= 1
                and row["parameter_set"] in PROFILES[:4]
                and row["start"] in (0, 4),
                "Development leak",
            )
        if row["subset"] == "active":
            require(row["start"] in (4, 50) or row["tier"] == "ic_active", "Active permissions")
    rollouts = read("rollout_pairs.csv")
    require(len(rollouts) == 900 and len({r["ood_ic_id"] for r in rollouts}) == 900, "OOD-IC holdouts")
    for row in rollouts:
        for field, role in (("standard_id", "hidden"), ("ood_ic_id", "hidden_shift")):
            obs = keys[row[field]]
            require(
                obs["role"] == role and row["physics_id"] == obs["physics_id"], "Hidden split mismatch"
            )
    for key in bank.ids("generalization/id_ordinary"):
        t = bank.tasks[key]
        a = bank.reference(t["system"])[0, 0]
        b = bank.reference(t["equation"] + "_P" + str(t["profile"] - 3))[0, 0]
        require(np.array_equal(a, b), "Parameter test control not paired")
    return dict(
        plans=len(matrix),
        rollout_pairs=len(rollouts),
        all_trajectories=len(keys),
        initial_discovery_ids=len(bank.tasks),
        profiles_in_test=27,
        profiles_outside=27,
    )


def protocol_checks(bank):
    """Data and scorer fixtures only. Never use these private diagnostics for action selection."""
    key = next(k for k in bank.ids("active") if bank.tasks[k]["system"] == "advection_P2")
    widths_checked = 0
    full = bank.open(key, budget=1, noise=1, mode="full").query(0)
    for stride in CFG["density_strides"]:
        for offset in range(32):
            session = bank.open(key, budget=1, noise=1, stride=stride, offset=offset)
            window = session.query(0)
            require(np.allclose(np.diff(window["x"]), stride * (X[1] - X[0])), "Irregular aperture")
            require(np.array_equal(session.public()["sensor_x"], window["x"]), "Metadata mismatch")
            require(
                not np.any(forward_residual(full["x"], full["t"], full["u"], window)),
                "Aperture samples lost alignment",
            )
            widths_checked += 1
    fixtures = []
    for noise in [0, 1]:
        for action in (None, 17, 15):
            session = bank.open(key, budget=int(action is not None), noise=noise)
            if action is not None:
                session.query(action)
            # Reference equality is a test fixture, not a submitted method.
            record = evaluate(session, session._system["coefficients"])
            require(record["certified_correct"] == (action == 15), "Unexpected certification")
            require(record["overclaim"] == (action != 15), "Unexpected overclaim")
            fixtures.append(
                dict(
                    noise_percent=noise,
                    action=action,
                    **{
                        k: record[k]
                        for k in (
                            "evidence_rule",
                            "evidence_threshold",
                            "nearest_pair_sigma",
                            "nearest_pair_relative",
                            "tied_alternatives",
                            "unresolved_alternatives",
                            "certified_correct",
                            "overclaim",
                        )
                    },
                )
            )
    fixed = {}
    for n in CFG["plans"]["extended"]["noise_percent"]:
        checks = [evidence(bank.open(k, noise=n), ()) for k in bank.ids("fixed")]
        fixed[str(n)] = dict(
            registered=sum(r["registered_alternatives"] > 0 for r in checks),
            tied=sum(r["tied_alternatives"] > 0 for r in checks),
            unresolved=sum(r["unresolved_alternatives"] > 0 for r in checks),
        )
    return dict(apertures_verified=widths_checked, advection_P2=fixtures, fixed_by_noise=fixed)


def verify(data, inputs, report):
    bank = Bank(data)
    exported = check_files(bank, Path(inputs))
    folds = check_partitions(bank)
    instances, geometry, seq_rows, shift_rows = [], [], [], []
    seen = {}
    for group, spec in CFG["groups"].items():
        for p, code in enumerate(PROFILES):
            values, shifted = [], []
            design = prepare(group, p)
            for eq, coeff in equations(group, p).items():
                name = f"{eq}_{code}"
                entry = bank.systems[name]
                require(entry["coefficients"] == coeff, "Parameter mismatch")
                u = bank.reference(name)
                require(u.shape == (50, 101, 256) and np.isfinite(u).all(), name)
                require(np.array_equal(u[[*range(9), *range(40, 50)], 0], design), name)
                for i, field in enumerate(u[:, 0]):
                    ic_key = (group, p - 3 if code.startswith("I") and i == 0 else p, i)
                    require(
                        seen.setdefault(sha256(field.tobytes()).digest(), ic_key) == ic_key,
                        "Reused initial conditions",
                    )
                extra = bank.reference(name, shifted=True)
                checks = validate_shift(group, code, eq, coeff, extra)
                for i, field in enumerate(extra[:, 0]):
                    ic_key = (group, p, 50 + i)
                    require(
                        seen.setdefault(sha256(field.tobytes()).digest(), ic_key) == ic_key,
                        "Shift leak",
                    )
                shift_rows.append(dict(system=name, profile=code, **checks))
                shifted.append(extra)
                if group != "growth":
                    require(np.max(np.ptp(u.mean(axis=-1), axis=1)) < 1e-9, "Mean drift")
                if eq == "fisher":
                    require(u.min() > -1e-12 and u.max() < 1 + 1e-12, "Concentration out of range")
                rel = reference_check(eq, u, coeff)
                spectrum, stdev = check_pool(u)
                fluctuation = np.sqrt(np.mean(spread(u[4:8, 1:]) ** 2, axis=1))
                snr = fluctuation / (0.01 * spread(u[4:8, 0]))
                require(min(snr) > 10, "Fluctuations swamped at 1%")
                instances.append(
                    dict(
                        system=name,
                        family=entry["family"],
                        equation="u_t = " + " ".join(f"{v:+.12g}*{k}" for k, v in coeff.items()),
                        profile=code,
                        refinement_max=rel,
                        min_fluctuation_snr_1pct=float(min(snr)),
                        max_fluctuation_snr_1pct=float(max(snr)),
                        relative_spectrum_diff=spectrum,
                        relative_std_diff=stdev,
                    )
                )
                values.append(u)
            if len(values) == 2:
                require(
                    np.array_equal(shifted[0][:, 0], shifted[1][:, 0]), "Unmatched OOD initial fields"
                )
                geometry.append({**pair_geometry(group, p, *values), "profile": code})
    for p in range(5):
        bundle = sequential.generate(p)
        for j, letter in enumerate("ABCD"):
            name = f"branch_{letter}_P{p + 1}"
            record = bank.systems[name]
            require(record["coefficients"] == bundle["coefficients"][j], "Feedback coefficients")
            require(np.array_equal(bank.reference(name), bundle["u"][j]), "Feedback file contents")
            seq_rows.append(name)
    require(len(seen) == 3035 and len(instances) == 90 and len(geometry) == 40, "Physical population")
    matrix = list(plans(bank.tasks, bank.splits))
    stats = dict(
        version=CFG["version"],
        core_systems=45,
        core_trajectories=2250,
        new_profile_systems=45,
        new_profile_trajectories=2250,
        shifted_trajectories=sum(r["checked"] for r in shift_rows),
        shifted_max_reference_error=max(r["max_rel_l2"] for r in shift_rows),
        registry=audit_registry(bank, matrix),
        feedback_systems=len(seq_rows),
        feedback_trajectories=860,
        grid=[101, 256],
        boundary="periodic",
        public_files=exported,
        primary=Counter(bank.tasks[k]["kind"] for k in bank.ids("fixed")),
        partitions=folds,
        planned_counts=counts(matrix),
        unique_nonsequential_fields=len(seen),
        refined_count=7 * len(instances),
        max_reference_error=max(r["refinement_max"] for r in instances),
        min_centered_snr_1pct=min(r["min_fluctuation_snr_1pct"] for r in instances),
        peak_relative_spectrum_diff=max(r["relative_spectrum_diff"] for r in instances),
        peak_relative_std_diff=max(r["relative_std_diff"] for r in instances),
        reference_tests=self_check(),
        protocol_checks=protocol_checks(bank),
        feedback=sequential.validate(),
        private_digest=digest(bank.root / "checksums.json"),
        public_digest=digest(Path(inputs) / "checksums.json"),
    )
    report = Path(report)
    report.mkdir(exist_ok=True, parents=True)
    json_out(report / "validation.json", stats)
    csv_out(report / "systems.csv", instances)
    csv_out(report / "shift_fields.csv", shift_rows)
    csv_out(report / "contrasts.csv", geometry)
    csv_out(report / "plan_counts.csv", [dict(panel=k, rows=v) for k, v in counts(matrix).items()])
    return stats
