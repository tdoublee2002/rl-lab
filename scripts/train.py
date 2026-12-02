from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO


def main():
    env = gym.make("Humanoid-v5")

    try:
        model = PPO(
            policy="MlpPolicy",
            env=env,
            device="cpu",
            seed=42,
            n_steps=256,
            batch_size=64,
            verbose=1,
        )

        model.learn(total_timesteps=2048)

        output_dir = Path("checkpoints")
        output_dir.mkdir(parents=True, exist_ok=True)

        model.save(output_dir / "ppo_humanoid")

    finally:
        env.close()


if __name__ == "__main__":
    main()
