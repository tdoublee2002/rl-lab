import argparse
from pathlib import Path

from rl_lab.config import load_config
from rl_lab.train import train


def train_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    train(config)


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

    train_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the experiment configuration.",
    )

    train_parser.set_defaults(handler=train_command)

    args = parser.parse_args()
    args.handler(args)
