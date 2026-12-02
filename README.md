# rl-lab

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-RL-orange)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Environments-green)
![MuJoCo](https://img.shields.io/badge/MuJoCo-Simulation-blue)
![uv](https://img.shields.io/badge/uv-Package%20Manager-purple)

A lightweight reinforcement learning experimentation toolkit
for training, evaluating, and visualizing agents in physics-based
simulation environments using Stable-Baselines3, Gymnasium,
and MuJoCo.

[Pretrained Model Collection](https://huggingface.co/collections/tdoublee2002/rl-lab-pretrained-policies)

## Demonstrations

Pretrained policies performing humanoid locomotion in MuJoCo.
Click an image to watch the corresponding simulation replay.

| PPO | SAC | TD3 |
|:---:|:---:|:---:|
| [![PPO](assets/ppo-humanoid.png)](https://huggingface.co/tdoublee2002/ppo-Humanoid-v5/blob/main/replay.mp4) | [![SAC](assets/sac-humanoid.png)](https://huggingface.co/tdoublee2002/sac-Humanoid-v5/blob/main/replay.mp4) | [![TD3](assets/td3-humanoid.png)](https://huggingface.co/tdoublee2002/td3-Humanoid-v5/blob/main/replay.mp4) |

## Pretrained Policy Performance

Evaluation results for previously trained Humanoid-v5 policies.

| Algorithm | Mean Reward | Std Reward | Mean Episode Length | Checkpoint |
|---|---:|---:|---:|---|
| PPO | 4,306.69 | 1,359.72 | 846.87 | [Model](https://huggingface.co/tdoublee2002/ppo-Humanoid-v5) |
| SAC | 6,727.76 | 564.04 | 985.10 | [Model](https://huggingface.co/tdoublee2002/sac-Humanoid-v5) |
| TD3 | 6,444.69 | 25.84 | 1,000.00 | [Model](https://huggingface.co/tdoublee2002/td3-Humanoid-v5) |

Evaluation protocol:

- Environment: Humanoid-v5
- Evaluation episodes: 30 per policy
- Evaluation seed: 20042
- Deterministic inference on CPU
- Raw environment rewards
- Saved observation normalization for PPO

Each model repository contains its checkpoint, policy metadata,
evaluation results, and simulation replay.

These results describe individual pretrained policies rather than
a controlled comparison of algorithm performance or sample efficiency.
The exact cumulative training budgets are unavailable.

## Features

- **Multi-algorithm support** — PPO, SAC, and TD3.
- **Configuration-driven training** — YAML-based experiment definitions.
- **Vectorized environments** — sequential and multiprocessing backends.
- **Experiment tracking** — isolated run directories and TensorBoard logging.
- **Checkpointing** — periodic checkpoints and best-model selection.
- **Policy evaluation** — deterministic evaluation with per-episode JSON reports.
- **Pretrained inference** — loading existing SB3 checkpoints.
- **Observation normalization** — restoration of saved VecNormalize statistics.
- **Visualization** — interactive simulation and MP4 recording.
- **Configurable rendering** — camera and resolution settings.

## Installation

Requirements:

- Python 3.11+
- uv

```bash
git clone https://github.com/tdoublee2002/rl-lab.git
cd rl-lab
uv sync
```

Check available commands:

```bash
uv run rl-lab --help
```

## Usage

### Training

Train agents using YAML configuration files:

```bash
# PPO — Humanoid
uv run rl-lab train --config configs/ppo/humanoid.yaml

# SAC — Ant
uv run rl-lab train --config configs/sac/ant.yaml

# TD3 — Hopper
uv run rl-lab train --config configs/td3/hopper.yaml
```

The provided configurations are lightweight examples intended
to demonstrate the training workflow, not fully tuned
locomotion benchmarks.

### Evaluation

Set RUN_DIR to the path of an existing training run.

```bash
uv run rl-lab evaluate --run "$RUN_DIR" --episodes 10
```

Evaluate the best checkpoint from a run:

```bash
uv run rl-lab evaluate --run "$RUN_DIR" --model best_model.zip
```

### Pretrained Policies

Download pretrained policies from the
[Hugging Face collection](https://huggingface.co/collections/tdoublee2002/rl-lab-pretrained-policies).

Place the required files in the corresponding directory:

```text
pretrained/
├── ppo/Humanoid-v5/
│   ├── model.zip
│   ├── policy.yaml
│   └── vecnormalize.pkl
├── sac/Humanoid-v5/
│   ├── model.zip
│   └── policy.yaml
└── td3/Humanoid-v5/
    ├── model.zip
    └── policy.yaml
```

Evaluate a pretrained policy:

```bash
uv run rl-lab evaluate \
    --pretrained pretrained/sac/Humanoid-v5 \
    --episodes 30 \
    --seed 20042
```

### Visualization

Open an interactive simulation:

```bash
uv run rl-lab visualize \
    --pretrained pretrained/sac/Humanoid-v5
```

Record a simulation video:

```bash
uv run rl-lab visualize \
    --pretrained pretrained/sac/Humanoid-v5 \
    --record
```

The same commands support PPO and TD3 by changing the model directory.

### TensorBoard

Monitor training metrics:

```bash
uv run tensorboard --logdir runs
```

Open http://localhost:6006 in your browser.

## Configuration

Experiments are defined using YAML.

```yaml
algorithm: ppo

environment:
  id: Humanoid-v5
  n_envs: 4
  vec_env: dummy
  kwargs: {}

training:
  total_timesteps: 8192
  seed: 42
  device: cpu

hyperparameters:
  learning_rate: 0.0003
  n_steps: 256
  batch_size: 64

checkpoint:
  every_timesteps: 2048

evaluation:
  every_timesteps: 2048
  n_episodes: 5
  seed: 10042
  deterministic: true
```

Algorithm-specific hyperparameters are passed directly to
Stable-Baselines3. Environment-specific parameters can be
configured through environment.kwargs.

## Project Structure

```text
rl-lab/
├── assets/             # Simulation previews
├── configs/            # Experiment definitions
│   ├── ppo/
│   ├── sac/
│   └── td3/
├── src/rl_lab/
│   ├── algorithms.py   # Algorithm registry
│   ├── environments.py # Environment factory
│   ├── config.py       # Configuration loading
│   ├── train.py        # Training workflow
│   ├── evaluate.py     # Policy evaluation
│   ├── visualize.py    # Rendering and recording
│   ├── policies.py     # Shared policy loading
│   └── cli.py          # Command-line interface
├── pyproject.toml
└── uv.lock
```

Generated runs, pretrained checkpoints, and release artifacts
are stored locally and excluded from Git.

## Experiment Outputs

Each training experiment creates an isolated run directory:

```text
runs/<algorithm>/<environment>/<run-id>/
├── config.yaml
├── model.zip
├── best_model.zip      # Optional
├── checkpoints/       # Optional
├── evaluations/
├── tensorboard/
└── videos/            # Generated on demand
```

## Limitations

- The published policies are validated in simulation, not on physical robots.
- Performance may vary across simulation versions and initial states.
- Training normalization and full-state training resumption are not
  currently supported.
- Only load serialized checkpoints from trusted sources.

## Author

Denpoom Rangsoi

[GitHub](https://github.com/tdoublee2002) |
[Hugging Face](https://huggingface.co/tdoublee2002)
