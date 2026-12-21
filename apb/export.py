"""Only array copies and anonymous metadata belong in method-facing inputs."""

from pathlib import Path
import tempfile

import numpy as np

from .build import digest, json_out


def export(bank, destination):
    dest = Path(destination).resolve()
    if dest.exists():
        raise FileExistsError("Use a new input directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        root = Path(staging) / "inputs"
        for folder in ("fixed", "active", "sequential", "generalization", "generalization_pool"):
            (root / folder).mkdir(parents=True)
        json_out(
            root / "fixed" / "boundary.json", {"boundary": "periodic", "period": float(2 * np.pi)}
        )
        for k in bank.ids("fixed"):
            np.savez(root / "fixed" / f"{k}.npz", **bank.open(k).initial())
        for phase in (
            "id_ordinary",
            "id_challenge",
            "ood_param_ordinary",
            "ood_param_challenge",
            "ood_ic",
        ):
            for key in bank.ids("generalization/" + phase):
                np.savez(root / "generalization" / f"{key}.npz", **bank.open(key).initial())
                if phase != "ood_param_ordinary":
                    session = bank.open(key, budget=10)
                    np.savez(root / "generalization_pool" / f"{key}.npz", pool=session.pool())
                    json_out(root / "generalization_pool" / f"{key}.json", session.public())
        for track, limit in (("active", 10), ("sequential", 2)):
            for k in bank.ids(track):
                session = bank.open(k, budget=limit)
                values = {"pool": session.pool()}
                if track == "sequential":
                    values.update(session.initial())
                np.savez(root / track / f"{k}.npz", **values)
                json_out(root / track / f"{k}.json", session.public())
        json_out(
            root / "checksums.json",
            {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.glob("*/*"))},
        )
        root.rename(dest)
