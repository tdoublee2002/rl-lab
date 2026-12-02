import argparse

from rl_lab.train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rl-lab",
        description="Reinforcement learning experimentation toolkit.",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Train a reinforcement learning agent.",
    )

    train_parser.set_defaults(handler=train)

    args = parser.parse_args()
    args.handler()
