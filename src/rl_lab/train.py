from pathlib import Path

import gymnasium as gym

from rl_lab.algorithms import create_model


def train(
    algorithm: str = "ppo",
    env_id: str = "Humanoid-v5",
    total_timesteps: int = 2048,
    seed: int = 42,
    device: str = "cpu",
) -> None:
    env = gym.make(env_id)

    try:
        hyperparameters = {
            "ppo": {
                "n_steps": 256,
                "batch_size": 64,
            },
            "sac": {
                "buffer_size": 10_000,
                "learning_starts": 100,
                "batch_size": 64,
            },
            "td3": {
                "buffer_size": 10_000,
                "learning_starts": 100,
                "batch_size": 64,
            },
        }

        model = create_model(
            algorithm=algorithm,
            env=env,
            device=device,
            seed=seed,
            verbose=1,
            **hyperparameters[algorithm],
        )

        model.learn(total_timesteps=total_timesteps)

        output_dir = Path("checkpoints")
        output_dir.mkdir(parents=True, exist_ok=True)

        model.save(output_dir / f"{algorithm}_{env_id}")

    finally:
        env.close()
