import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, pstdev

from stable_baselines3.common.evaluation import evaluate_policy

from rl_lab.policies import load_policy


def evaluate(
    source_dir: Path,
    model_name: str = "model.zip",
    n_episodes: int = 10,
    seed: int = 20042,
    device: str = "cpu",
) -> None:
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")

    with load_policy(
        source_dir=source_dir,
        model_name=model_name,
        seed=seed,
        device=device,
    ) as (model, env, metadata):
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
            "algorithm": metadata["algorithm"],
            "environment": metadata["environment"]["id"],
            "model": model_name,
            "checkpoint_num_timesteps": int(model.num_timesteps),
            "n_episodes": n_episodes,
            "seed": seed,
            "device": device,
            "deterministic": True,
            "normalization": metadata.get("normalization"),
            "mean_reward": fmean(rewards),
            "std_reward": pstdev(rewards),
            "mean_episode_length": fmean(lengths),
            "episode_rewards": rewards,
            "episode_lengths": lengths,
        }

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    output_dir = source_dir / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{Path(model_name).stem}_seed{seed}_{timestamp}.json"

    output_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"Evaluation saved to: {output_path}")
