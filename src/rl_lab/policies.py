from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from gymnasium.wrappers import RecordVideo
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

from rl_lab.algorithms import get_algorithm
from rl_lab.config import load_config


def load_policy_metadata(source_dir: Path) -> dict[str, Any]:
    policy_path = source_dir / "policy.yaml"

    if not policy_path.is_file():
        return load_config(source_dir / "config.yaml")

    with policy_path.open(encoding="utf-8") as file:
        metadata = yaml.safe_load(file)

    if not isinstance(metadata, dict):
        raise TypeError("Policy metadata must be a mapping")

    required = {"algorithm", "environment", "normalization"}
    missing = required - metadata.keys()

    if missing:
        raise ValueError(f"Missing policy metadata fields: {sorted(missing)}")

    get_algorithm(metadata["algorithm"])

    return metadata


@contextmanager
def load_policy(
    source_dir: Path,
    model_name: str = "model.zip",
    seed: int = 20042,
    device: str = "cpu",
    render_mode: str | None = None,
    video_dir: Path | None = None,
    n_episodes: int = 1,
) -> Iterator[tuple[BaseAlgorithm, VecEnv, dict[str, Any]]]:
    metadata = load_policy_metadata(source_dir)

    algorithm = metadata["algorithm"]
    environment = metadata["environment"]

    model_path = source_dir / model_name

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    normalization = metadata.get("normalization")

    normalize_path = source_dir / normalization if normalization is not None else None

    if normalize_path is not None and not normalize_path.is_file():
        raise FileNotFoundError(f"Normalization statistics not found: {normalize_path}")

    wrapper_kwargs = {}

    if video_dir is not None:
        wrapper_kwargs = {
            "wrapper_class": RecordVideo,
            "wrapper_kwargs": {
                "video_folder": str(video_dir),
                "episode_trigger": lambda episode: episode < n_episodes,
                "name_prefix": model_path.stem,
                "disable_logger": True,
            },
        }

    env_kwargs = {
        **environment.get("kwargs", {}),
        "render_mode": render_mode,
    }

    if render_mode is not None:
        env_kwargs.update(metadata.get("rendering", {}))

    env = make_vec_env(
        environment["id"],
        n_envs=1,
        seed=seed,
        env_kwargs=env_kwargs,
        **wrapper_kwargs,
    )

    try:
        if normalize_path is not None:
            env = VecNormalize.load(str(normalize_path), env)
            env.training = False
            env.norm_reward = False

        load_kwargs = {"buffer_size": 1} if algorithm in ("sac", "td3") else {}

        model = get_algorithm(algorithm).load(
            model_path,
            env=env,
            device=device,
            **load_kwargs,
        )

        env.seed(seed)

        yield model, env, metadata

    finally:
        env.close()
