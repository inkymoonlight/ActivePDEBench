"""Inspect label access for each phase of a parameter-transfer task."""

from argparse import ArgumentParser

from apb.dataset import Bank
from ._demo import DemoBank


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Optional path to a complete local build")
    args = parser.parse_args()

    bank = Bank(args.data) if args.data else DemoBank()
    split = "parameter_transfer"
    for track in ("unlabelled", "source_labelled"):
        print(f"Supervision: {track}")
        for phase in ("source", "validation", "target_ordinary", "target_challenge"):
            keys = bank.ids(f"{split}/{phase}")
            budget = 1 if phase == "target_challenge" else 0
            # Start an isolated session for one task from each phase.
            _, label = bank.transfer(split, phase, keys[0], supervision=track, budget=budget)
            visible = "visible" if label is not None else "hidden"
            print(f"  {phase:<18} {len(keys):>2} tasks, first label {visible}")


if __name__ == "__main__":
    main()
