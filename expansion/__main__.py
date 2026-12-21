"""Build the expansion bank or select the core's fourth-order diagnostic."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from expansion.dataset_ext import Bank, export
from expansion.design_ext import DATA, build
from expansion.operator_protocol import CORE, OUT, build_protocol


def build_bundle(destination):
    """Publish a new bundle once both the private bank and clean inputs exist."""
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new build directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage:
        bundle = Path(stage) / "bundle"
        build(bundle / "data")
        export(Bank(bundle / "data"), bundle / "inputs")
        bundle.rename(destination)


def main():
    parser = argparse.ArgumentParser(prog="python -m expansion", description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    generate = actions.add_parser(
        "build", help="generate 966 trajectories and export clean observations"
    )
    generate.add_argument("destination", nargs="?", type=Path, default=DATA.parent)
    check = actions.add_parser("verify", help="validate data, pair geometry and scoring fixtures")
    check.add_argument("--bundle", type=Path, default=DATA.parent)
    check.add_argument("--report", type=Path, default=DATA.parent.parent / "audit_expansion")
    order = actions.add_parser("order", help="select the 40 second-to-fourth-order conditions")
    order.add_argument("--core", type=Path, default=CORE, help="generated core dataset directory")
    order.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    if args.action == "build":
        if args.destination.exists():
            parser.error("Destination exists. Supply a new path or verify the existing build.")
        build_bundle(args.destination)
        print("Built 414 target and 552 matched control trajectories.")
    elif args.action == "order":
        if not (args.core / "checksums.json").is_file():
            parser.error(
                "Generate the core first with 'python -m apb build data' or supply --core PATH."
            )
        print(json.dumps(build_protocol(args.core, args.out), indent=2))
    else:
        if not (args.bundle / "data" / "checksums.json").is_file():
            parser.error("Run 'python -m expansion build' first or supply --bundle PATH.")
        if args.report.exists():
            parser.error("Choose a new report directory with --report PATH.")
        try:
            from expansion.verify_ext import verify
        except ModuleNotFoundError as error:
            if error.name not in ("sympy", "mpmath"):
                raise
            parser.error(
                "Install the scorer with 'python -m pip install -r requirements-expansion.txt'."
            )
        print(json.dumps(verify(args.bundle / "data", args.bundle / "inputs", args.report), indent=2))


if __name__ == "__main__":
    main()
