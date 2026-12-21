"""Cross-dimensional comparison on a fixed, unlabelled pool of 1D sources."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .design import CONFIG, ROOT, digest, write_rows


def bridge(bank, core=ROOT.parent / "data", destination=ROOT.parent / "physics_bridge"):
    """Index a frozen core build without importing, modifying or duplicating its arrays."""
    core, destination = Path(core).resolve(), Path(destination).resolve()
    if destination.exists() or any(destination.is_relative_to(p) for p in (core, bank.root)):
        raise FileExistsError("Choose a fresh destination outside both banks")
    hashes = json.loads((core / "checksums.json").read_text(encoding="utf-8"))
    for name in ("plans.csv", "systems.json", "protocol.json"):
        if digest(core / name) != hashes[name]:
            raise ValueError("Core integrity failure")
    if json.loads((core / "protocol.json").read_text(encoding="utf-8"))["version"] != "2.2.0":
        raise ValueError("Expected ActivePDEBench 2.2.0")
    if hashes["plans.csv"] != "a732a6ae9e9aff0df28c5efefb4fef4216862b77df9bc177f1f20385b2dd2c5a":
        raise ValueError("Expected the frozen 2.2.0 plans")
    systems = json.loads((core / "systems.json").read_text(encoding="utf-8"))
    filename = systems["burgers_P1"]["file"]
    field = (core / filename).resolve()
    if not field.is_relative_to(core) or digest(field) != hashes[filename]:
        raise ValueError("Invalid Burgers source")
    with (core / "plans.csv").open(encoding="utf-8-sig", newline="") as f:
        core_rows = [
            r
            for r in csv.DictReader(f)
            if r["system"] == "burgers_P1"
            and r["tier"] == "development"
            and r["phase"] == "source"
            and r["subset"] == "fixed"
            and r["kind"] == "ordinary"
            and r["split"] == "generalization"
            and r["budget"] == "0"
            and r["start"] == "0"
            and r["stride"] == "1"
        ]
    rows = []
    for noise in CONFIG["primary_noise_percent"]:
        entries = [r for r in core_rows if int(r["noise_percent"]) == noise]
        if len(entries) != 1:
            raise ValueError("Missing or repeated 1D Burgers source")

        def add(source, pid, phase, mechanism):
            rows.append(
                dict(
                    bank=source,
                    plan_id=pid,
                    phase=phase,
                    mechanism=mechanism,
                    noise_percent=noise,
                    budget=0,
                    supervision="unlabelled",
                )
            )

        add("apb", entries[0]["plan_id"], "source", "burgers")
        for item in bank.transfer:
            if item["noise_percent"] != noise:
                continue
            pid = item["plan_id"]
            law = bank.plans[pid]["law"]
            if item["phase"] == "source" and law in ("ac", "adr"):
                add("physics", pid, "source", law)
            if item["phase"] == "target_2d" and law in ("burgers2d", "ac2d", "adr2d"):
                add("physics", pid, "target", law.removesuffix("2d"))
    if len(rows) != 18 or len({r["plan_id"] for r in rows}) != 18:
        raise ValueError("Expected three common sources and six targets at each noise level")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage:
        path = Path(stage) / "bridge"
        path.mkdir()
        write_rows(path / "cross_dimension.csv", rows)
        (path / "references.json").write_text(
            json.dumps(
                {
                    "core": digest(core / "checksums.json"),
                    "physics": digest(bank.root / "data" / "checksums.json"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf8",
            newline="\n",
        )
        path.rename(destination)
    return rows
