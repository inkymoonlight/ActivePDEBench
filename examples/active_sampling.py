"""Start with one observation and purchase one window at a fixed sensor array."""

from argparse import ArgumentParser

from apb.dataset import Bank
from ._demo import DemoBank


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Optional path to a complete local build")
    parser.add_argument("--action", type=int, default=0, choices=range(32))
    args = parser.parse_args()

    bank = Bank(args.data) if args.data else DemoBank()
    key = bank.ids("active")[0]
    session = bank.open(key, budget=1)
    first = session.handout(first_only=True)
    print(f"Initial observation: {first['initial']['u'].shape}")

    # After the initial decision, share only the available preparations and geometry.
    pool, geometry = session.pool(), session.public()
    print(f"Candidate fields: {pool.shape}")
    print(f"Fixed sensor positions: {len(geometry['sensor_x'])}")
    reading = session.query(args.action)
    print(f"Action {args.action} returned {reading['u'].shape} = {reading['u'].size} readings")
    print(f"Budget used: {len(session.queries)}/{geometry['budget']}")


if __name__ == "__main__":
    main()
