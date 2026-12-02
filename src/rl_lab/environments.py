from typing import Any

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
)


def create_env(
    env_id: str,
    n_envs: int = 1,
    seed: int = 42,
    vec_env: str = "dummy",
    env_kwargs: dict[str, Any] | None = None,
) -> VecEnv:
    if n_envs < 1:
        raise ValueError("n_envs must be at least 1")

    if vec_env == "dummy":
        vec_env_cls = DummyVecEnv
    elif vec_env == "subproc":
        vec_env_cls = SubprocVecEnv
    else:
        raise ValueError(f"Unsupported VecEnv: {vec_env}")

    return make_vec_env(
        env_id,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=vec_env_cls,
        env_kwargs=env_kwargs,
        vec_env_kwargs=({"start_method": "spawn"} if vec_env == "subproc" else None),
    )
