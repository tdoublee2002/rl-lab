from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)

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

    n_envs = environment["n_envs"]

    env_kwargs = {
        **environment.get("kwargs", {}),
        "render_mode": None,
    }

    run_dir = create_run_directory(config)

    print(f"Run directory: {run_dir}")

    with ExitStack() as stack:
        env = create_env(
            env_id=environment["id"],
            n_envs=n_envs,
            seed=training["seed"],
            vec_env=environment["vec_env"],
            env_kwargs=env_kwargs,
        )

        stack.callback(env.close)

        callbacks: list[BaseCallback] = []

        if "checkpoint" in config:
            checkpoint = config["checkpoint"]

            callbacks.append(
                CheckpointCallback(
                    save_freq=max(checkpoint["every_timesteps"] // n_envs, 1),
                    save_path=str(run_dir / "checkpoints"),
                    name_prefix=algorithm,
                    verbose=2,
                )
            )

        if "evaluation" in config:
            evaluation = config["evaluation"]

            eval_env = create_env(
                env_id=environment["id"],
                n_envs=1,
                seed=evaluation["seed"],
                vec_env="dummy",
                env_kwargs=env_kwargs,
            )

            stack.callback(eval_env.close)

            callbacks.append(
                EvalCallback(
                    eval_env=eval_env,
                    eval_freq=max(evaluation["every_timesteps"] // n_envs, 1),
                    n_eval_episodes=evaluation["n_episodes"],
                    best_model_save_path=str(run_dir),
                    log_path=str(run_dir / "evaluations"),
                    deterministic=evaluation.get("deterministic", True),
                    render=False,
                    verbose=1,
                )
            )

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
            callback=callbacks or None,
        )

        model.save(run_dir / "model")

        print(f"Model saved to: {run_dir / 'model.zip'}")
