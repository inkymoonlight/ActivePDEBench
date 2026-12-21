"""Trusted local generator, input exporter and data integrity checks."""

import argparse
import json
from pathlib import Path

from .build import build
from .dataset import Bank
from .design import DATA, ROOT
from .export import export
from .validation import verify


def main():
    parser = argparse.ArgumentParser(prog="python -m apb", description="ActivePDEBench v2.2 data tools")
    parser.add_argument("--data", type=Path, default=DATA, help="existing dataset root (default: data/)")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("build", help="generate 6,350 trajectories and the host registry").add_argument(
        "destination", type=Path, help="new dataset directory"
    )
    commands.add_parser("export", help="write clean observation packets").add_argument(
        "output", type=Path, help="new export directory"
    )
    check = commands.add_parser("verify", help="check data, observations and numerical consistency")
    check.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    check.add_argument("--report", type=Path, required=True)
    commands.add_parser("list", help="print the task IDs for one split").add_argument(
        "split", help="e.g. fixed, active, sequential or family_ood/F2/target_ordinary"
    )
    args = parser.parse_args()
    if args.action != "build" and not (args.data / "checksums.json").is_file():
        parser.error("Dataset missing. Run 'python -m apb build data' or use --data PATH.")
    if args.action == "verify" and not (args.inputs / "checksums.json").is_file():
        parser.error("Inputs missing. Run 'python -m apb export inputs' or use --inputs PATH.")
    if args.action == "build" and args.destination.exists():
        parser.error("Build destination already exists. Choose a new directory.")
    if args.action == "export" and args.output.exists():
        parser.error("Export destination already exists. Choose a new directory.")
    if args.action == "build":
        build(args.destination)
    elif args.action == "export":
        export(Bank(args.data), args.output)
    elif args.action == "list":
        print(*Bank(args.data).ids(args.split), sep="\n")
    else:
        if args.report.exists():
            parser.error("Choose a new report directory")
        print(json.dumps(verify(args.data, args.inputs, args.report), indent=2))


if __name__ == "__main__":
    main()
