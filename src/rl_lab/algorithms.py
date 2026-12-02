from typing import Any

import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import VecEnv

ALGORITHMS: dict[str, type[BaseAlgorithm]] = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
}


def get_algorithm(name: str) -> type[BaseAlgorithm]:
    name = name.lower().strip()

    if name not in ALGORITHMS:
        supported = ", ".join(ALGORITHMS)
        raise ValueError(
            f"Unsupported algorithm '{name}'. Supported algorithms: {supported}"
        )

    return ALGORITHMS[name]


def create_model(
    algorithm: str,
    env: gym.Env | VecEnv,
    policy: str = "MlpPolicy",
    **kwargs: Any,
) -> BaseAlgorithm:
    algorithm_class = get_algorithm(algorithm)

    return algorithm_class(
        policy=policy,
        env=env,
        **kwargs,
    )
