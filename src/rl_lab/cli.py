import argparse
from pathlib import Path

from rl_lab.config import load_config
from rl_lab.evaluate import evaluate
from rl_lab.train import train
from rl_lab.visualize import visualize


def train_command(args: argparse.Namespace) -> None:
    train(load_config(args.config))


def evaluate_command(args: argparse.Namespace) -> None:
    evaluate(
        source_dir=args.source,
        model_name=args.model,
        n_episodes=args.episodes,
        seed=args.seed,
        device=args.device,
    )


def visualize_command(args: argparse.Namespace) -> None:
    visualize(
        source_dir=args.source,
        model_name=args.model,
        n_episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        record=args.record,
    )


def add_policy_arguments(
    parser: argparse.ArgumentParser,
    default_episodes: int,
) -> None:
    source = parser.add_mutually_exclusive_group(required=True)

    source.add_argument(
        "--run",
        dest="source",
        type=Path,
        help="Path to a training run directory.",
    )

    source.add_argument(
        "--pretrained",
        dest="source",
        type=Path,
        help="Path to a pretrained model directory.",
    )

    parser.add_argument(
        "--model",
        default="model.zip",
        help="Model path relative to the source directory.",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=default_episodes,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20042,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps", "auto"],
        default="cpu",
    )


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
    )

    train_parser.set_defaults(handler=train_command)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained reinforcement learning agent.",
    )

    add_policy_arguments(
        evaluate_parser,
        default_episodes=10,
    )

    evaluate_parser.set_defaults(handler=evaluate_command)

    visualize_parser = subparsers.add_parser(
        "visualize",
        help="Visualize or record a trained agent.",
    )

    add_policy_arguments(
        visualize_parser,
        default_episodes=1,
    )

    visualize_parser.add_argument(
        "--record",
        action="store_true",
        help="Record episodes as MP4 videos.",
    )

    visualize_parser.set_defaults(handler=visualize_command)

    args = parser.parse_args()
    args.handler(args)
