from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rl_lab.algorithms import create_model
from rl_lab.environments import create_env


def create_run_directory(config: dict[str, Any]) -> Path:
    algorithm = config["algorithm"]
    env_id = config["environment"]["id"]
    seed = config["training"]["seed"]

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    run_dir = Path("runs") / algorithm / env_id / f"seed{seed}_{timestamp}"

    run_dir.mkdir(parents=True, exist_ok=False)

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    return run_dir


def train(config: dict[str, Any]) -> None:
    algorithm = config["algorithm"]
    environment = config["environment"]
    training = config["training"]
    hyperparameters = config["hyperparameters"]

    run_dir = create_run_directory(config)

    print(f"Run directory: {run_dir}")

    env = create_env(
        env_id=environment["id"],
        n_envs=environment["n_envs"],
        seed=training["seed"],
        vec_env=environment["vec_env"],
        env_kwargs={
            **environment.get("kwargs", {}),
            "render_mode": None,
        },
    )

    try:
        model = create_model(
            algorithm=algorithm,
            env=env,
            device=training["device"],
            seed=training["seed"],
            verbose=1,
            tensorboard_log=str(run_dir / "tensorboard"),
            **hyperparameters,
        )

        model.learn(
            total_timesteps=training["total_timesteps"],
        )

        model.save(run_dir / "model")

        print(f"Model saved to: {run_dir / 'model.zip'}")

    finally:
        env.close()
