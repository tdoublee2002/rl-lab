import argparse

from rl_lab.algorithms import ALGORITHMS
from rl_lab.train import train


def train_command(args: argparse.Namespace) -> None:
    train(
        algorithm=args.algo,
        env_id=args.env,
        total_timesteps=args.total_timesteps,
        seed=args.seed,
        device=args.device,
        n_envs=args.n_envs,
        vec_env=args.vec_env,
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
        "--algo",
        choices=sorted(ALGORITHMS),
        default="ppo",
    )

    train_parser.add_argument(
        "--env",
        default="Humanoid-v5",
    )

    train_parser.add_argument(
        "--total-timesteps",
        type=int,
        default=2048,
    )

    train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    train_parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps", "auto"],
        default="cpu",
    )

    train_parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Number of vectorized environments.",
    )

    train_parser.add_argument(
        "--vec-env",
        choices=["dummy", "subproc"],
        default="dummy",
        help="Vectorized environment backend.",
    )

    train_parser.set_defaults(handler=train_command)

    args = parser.parse_args()
    args.handler(args)
