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

    return config
