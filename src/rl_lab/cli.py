import argparse
from pathlib import Path

from rl_lab.config import load_config
from rl_lab.evaluate import evaluate
from rl_lab.train import train
from rl_lab.visualize import visualize


def train_command(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    train(config)


def evaluate_command(args: argparse.Namespace) -> None:
    evaluate(
        run_dir=args.run,
        model_name=args.model,
        n_episodes=args.episodes,
        seed=args.seed,
        device=args.device,
    )


def visualize_command(args: argparse.Namespace) -> None:
    visualize(
        run_dir=args.run,
        model_name=args.model,
        n_episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        record=args.record,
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

    # Training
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

    # Evaluation
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained reinforcement learning agent.",
    )

    evaluate_parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Path to the experiment run directory.",
    )

    evaluate_parser.add_argument(
        "--model",
        default="model.zip",
        help="Model path relative to the run directory.",
    )

    evaluate_parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes.",
    )

    evaluate_parser.add_argument(
        "--seed",
        type=int,
        default=20042,
        help="Evaluation random seed.",
    )

    evaluate_parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps", "auto"],
        default="cpu",
        help="Device used for inference.",
    )

    evaluate_parser.set_defaults(handler=evaluate_command)

    # Visualization
    visualize_parser = subparsers.add_parser(
        "visualize",
        help="Visualize or record a trained agent.",
    )

    visualize_parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Path to the experiment run directory.",
    )

    visualize_parser.add_argument(
        "--model",
        default="model.zip",
        help="Model path relative to the run directory.",
    )

    visualize_parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to visualize.",
    )

    visualize_parser.add_argument(
        "--seed",
        type=int,
        default=20042,
        help="Visualization random seed.",
    )

    visualize_parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps", "auto"],
        default="cpu",
        help="Device used for inference.",
    )

    visualize_parser.add_argument(
        "--record",
        action="store_true",
        help="Record episodes as MP4 videos.",
    )

    visualize_parser.set_defaults(handler=visualize_command)

    args = parser.parse_args()
    args.handler(args)
