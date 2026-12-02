from pathlib import Path
from typing import Any

from rl_lab.algorithms import create_model
from rl_lab.environments import create_env


def train(config: dict[str, Any]) -> None:
    algorithm = config["algorithm"]
    environment = config["environment"]
    training = config["training"]
    hyperparameters = config["hyperparameters"]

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
            **hyperparameters,
        )

        model.learn(
            total_timesteps=training["total_timesteps"],
        )

        output_dir = Path("checkpoints")
        output_dir.mkdir(parents=True, exist_ok=True)

        model.save(output_dir / f"{algorithm}_{environment['id']}")

    finally:
        env.close()
