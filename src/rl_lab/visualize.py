from datetime import UTC, datetime
from pathlib import Path

from stable_baselines3.common.evaluation import evaluate_policy

from rl_lab.policies import load_policy


def visualize(
    source_dir: Path,
    model_name: str = "model.zip",
    n_episodes: int = 1,
    seed: int = 20042,
    device: str = "cpu",
    record: bool = False,
) -> None:
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")

    video_dir = None

    if record:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

        video_dir = (
            source_dir / "videos" / f"{Path(model_name).stem}_seed{seed}_{timestamp}"
        )

    with load_policy(
        source_dir=source_dir,
        model_name=model_name,
        seed=seed,
        device=device,
        render_mode="rgb_array" if record else "human",
        video_dir=video_dir,
        n_episodes=n_episodes,
    ) as (model, env, _):
        rewards, lengths = evaluate_policy(
            model,
            env,
            n_eval_episodes=n_episodes,
            deterministic=True,
            return_episode_rewards=True,
        )

    for index, (reward, length) in enumerate(
        zip(rewards, lengths, strict=True),
        start=1,
    ):
        print(f"Episode {index}/{n_episodes} | Reward: {reward:.2f} | Length: {length}")

    if video_dir is not None:
        print(f"Videos saved to: {video_dir}")
