from datetime import UTC, datetime
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3.common.utils import check_for_correct_spaces

from rl_lab.algorithms import get_algorithm
from rl_lab.config import load_config


def visualize(
    run_dir: Path,
    model_name: str = "model.zip",
    n_episodes: int = 1,
    seed: int = 20042,
    device: str = "cpu",
    record: bool = False,
) -> None:
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")

    config = load_config(run_dir / "config.yaml")

    algorithm = config["algorithm"]
    environment = config["environment"]

    model_path = run_dir / model_name

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = get_algorithm(algorithm).load(
        model_path,
        device=device,
    )

    render_mode = "rgb_array" if record else "human"

    env = gym.make(
        environment["id"],
        **{
            **environment.get("kwargs", {}),
            "render_mode": render_mode,
        },
    )

    video_dir = None

    try:
        check_for_correct_spaces(
            env,
            model.observation_space,
            model.action_space,
        )

        if record:
            timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

            video_dir = run_dir / "videos" / f"{model_path.stem}_seed{seed}_{timestamp}"

            env = RecordVideo(
                env,
                video_folder=str(video_dir),
                episode_trigger=lambda _: True,
                name_prefix=model_path.stem,
                disable_logger=True,
            )

        for episode in range(n_episodes):
            observation, _ = env.reset(seed=seed if episode == 0 else None)

            terminated = False
            truncated = False
            episode_reward = 0.0
            episode_length = 0

            while not (terminated or truncated):
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                )

                observation, reward, terminated, truncated, _ = env.step(action)

                episode_reward += float(reward)
                episode_length += 1

            print(
                f"Episode {episode + 1}/{n_episodes} | "
                f"Reward: {episode_reward:.2f} | "
                f"Length: {episode_length}"
            )

    finally:
        env.close()

    if video_dir is not None:
        print(f"Videos saved to: {video_dir}")
