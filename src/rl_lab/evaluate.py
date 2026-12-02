import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, pstdev

from stable_baselines3.common.evaluation import evaluate_policy

from rl_lab.algorithms import get_algorithm
from rl_lab.config import load_config
from rl_lab.environments import create_env


def evaluate(
    run_dir: Path,
    model_name: str = "model.zip",
    n_episodes: int = 10,
    seed: int = 20042,
    device: str = "cpu",
) -> None:
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")

    config = load_config(run_dir / "config.yaml")

    algorithm = config["algorithm"]
    environment = config["environment"]

    model_path = run_dir / model_name

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    env = create_env(
        env_id=environment["id"],
        n_envs=1,
        seed=seed,
        vec_env="dummy",
        env_kwargs={
            **environment.get("kwargs", {}),
            "render_mode": None,
        },
    )

    try:
        algorithm_class = get_algorithm(algorithm)

        model = algorithm_class.load(
            model_path,
            env=env,
            device=device,
        )

        env.seed(seed)

        episode_rewards, episode_lengths = evaluate_policy(
            model,
            env,
            n_eval_episodes=n_episodes,
            deterministic=True,
            return_episode_rewards=True,
        )

        rewards = [float(value) for value in episode_rewards]
        lengths = [int(value) for value in episode_lengths]

        report = {
            "algorithm": algorithm,
            "environment": environment["id"],
            "model": model_name,
            "training_timesteps": int(model.num_timesteps),
            "n_episodes": n_episodes,
            "seed": seed,
            "device": device,
            "deterministic": True,
            "mean_reward": fmean(rewards),
            "std_reward": pstdev(rewards),
            "mean_episode_length": fmean(lengths),
            "episode_rewards": rewards,
            "episode_lengths": lengths,
        }

        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

        output_dir = run_dir / "evaluations"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{model_path.stem}_seed{seed}_{timestamp}.json"

        output_path.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

        print(json.dumps(report, indent=2))
        print(f"Evaluation saved to: {output_path}")

    finally:
        env.close()
