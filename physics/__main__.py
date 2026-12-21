"""Build and qualify the additional physics panels without changing the frozen banks."""

import argparse
import json
from pathlib import Path

from .design import DEFAULT, ROOT, CATALOG, build


def main():
    cli = argparse.ArgumentParser(prog="python -m physics", description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="list all 20 configurations and their modules")
    create = sub.add_parser("build", help="write a new numerical bank with plans and clean inputs")
    create.add_argument("destination", nargs="?", type=Path, default=DEFAULT)
    check = sub.add_parser("verify", help="check every reference on a refined grid")
    check.add_argument("--bundle", type=Path, default=DEFAULT)
    check.add_argument("--report", type=Path, default=ROOT.parent / "audit_physics")
    transfer = sub.add_parser("bridge", help="index the optional paired 1D to 2D study")
    transfer.add_argument("--bundle", type=Path, default=DEFAULT)
    transfer.add_argument("--core", type=Path, default=ROOT.parent / "data")
    transfer.add_argument("--out", type=Path, default=ROOT.parent / "physics_bridge")
    args = cli.parse_args()
    try:
        if args.action == "list":
            for row in CATALOG:
                name = row["name"].replace("–", "-")
                print(
                    f"{row['id']:02d}  {row['dimension']}D  {row['module']:10} {row['key']:16} {name}"
                )
        elif args.action == "build":
            build(args.destination)
            print("Added 1,104 one-dimensional trajectories and 84 two-dimensional trajectories.")
        elif args.action == "verify":
            from .verify import verify

            print(json.dumps(verify(args.bundle, args.report), indent=2))
        else:
            from .dataset import Bank
            from .transfer import bridge

            print(f"Indexed {len(bridge(Bank(args.bundle), args.core, args.out))} existing plans.")
    except FileNotFoundError as exc:
        cli.error(f"Missing data at {exc.filename}. Build the referenced bank first.")
    except FileExistsError as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
