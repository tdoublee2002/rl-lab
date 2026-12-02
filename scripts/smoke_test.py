import gymnasium as gym


def main():
    env = gym.make("Humanoid-v5")

    observation, info = env.reset(seed=42)

    print("Environment:", env.spec.id)
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    print("Observation shape:", observation.shape)

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)

    env.close()


if __name__ == "__main__":
    main()