import gymnasium as gym


def main():
    env = gym.make(
        "Humanoid-v5",
        render_mode="human",
    )

    observation, info = env.reset(seed=42)

    try:
        for _ in range(1000):
            action = env.action_space.sample()

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                observation, info = env.reset()
    finally:
        env.close()


if __name__ == "__main__":
    main()