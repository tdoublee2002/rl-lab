from pathlib import Path
from typing import Any

import yaml

from rl_lab.algorithms import get_algorithm


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("Configuration must be a mapping")

    required_sections = {
        "algorithm",
        "environment",
        "training",
        "hyperparameters",
    }

    missing = required_sections - config.keys()

    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")

    for section in ("environment", "training", "hyperparameters"):
        if not isinstance(config[section], dict):
            raise TypeError(f"'{section}' must be a mapping")

    if not isinstance(config["algorithm"], str):
        raise TypeError("'algorithm' must be a string")

    config["algorithm"] = config["algorithm"].strip().lower()
    get_algorithm(config["algorithm"])

    required_fields = {
        "environment": {"id", "n_envs", "vec_env"},
        "training": {"total_timesteps", "seed", "device"},
    }

    for section, fields in required_fields.items():
        missing = fields - config[section].keys()

        if missing:
            raise ValueError(f"Missing fields in '{section}': {sorted(missing)}")

    optional_sections = {
        "checkpoint": ("every_timesteps",),
        "evaluation": ("every_timesteps", "n_episodes", "seed"),
    }

    for section, fields in optional_sections.items():
        if section not in config:
            continue

        if not isinstance(config[section], dict):
            raise TypeError(f"'{section}' must be a mapping")

        for field in fields:
            if field not in config[section]:
                raise ValueError(f"Missing field '{section}.{field}'")

            value = config[section][field]

            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"'{section}.{field}' must be an integer")

            if field != "seed" and value <= 0:
                raise ValueError(f"'{section}.{field}' must be positive")

    if "evaluation" in config:
        deterministic = config["evaluation"].get("deterministic", True)

        if not isinstance(deterministic, bool):
            raise TypeError("'evaluation.deterministic' must be a boolean")

    return config
