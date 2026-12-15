# Robotic World Model Lite

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)

Offline model-based reinforcement learning for legged locomotion, without a simulator. A recurrent world model
ensemble predicts the dynamics of the robot, and the policy is optimized with PPO on rollouts imagined by that model
from a recorded dataset. The only dependencies are PyTorch and [RSL-RL](https://github.com/leggedrobotics/rsl_rl_rwm).

This is the lightweight version of [Robotic World Model](https://github.com/leggedrobotics/robotic_world_model), which
adds online learning, the simulated tasks, and the play and evaluation of a policy with
[Isaac Lab](https://github.com/isaac-sim/IsaacLab).

**Quick start:** [Google Colab notebook](https://colab.research.google.com/drive/1SRL0ss59RxMp-MwY38Pi6iRW-VTFeku6?usp=sharing).

<table>
  <tr>
    <th width="48%">Robotic World Model (RWM)</th>
    <th width="52%">Uncertainty-Aware Robotic World Model (RWM-U)</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="docs/rwm.jpg" alt="Imagined rollouts of RWM, the simulated ground truth and the hardware deployment over time">
      <br>
      <sub>From the paper: imagination, ground truth and hardware deployment.</sub>
    </td>
    <td align="center" valign="top">
      <img src="docs/rwm_u.jpg" alt="Hardware deployment of policies learned offline with RWM-U for different uncertainty penalties">
      <br>
      <sub>From the paper: hardware deployment of policies learned offline.</sub>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>World model.</b> A recurrent network predicts the next state of the robot from a history of states and
      actions, and is rolled out autoregressively.
    </td>
    <td valign="top">
      <b>Offline.</b> The imagined rewards are penalized with the epistemic uncertainty of a world model ensemble, and
      the policy is optimized from a fixed dataset without any interaction (MOPO-PPO).
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://arxiv.org/abs/2501.10100">Paper</a> ·
      <a href="https://sites.google.com/view/roboticworldmodel">Project page</a>
    </td>
    <td align="center">
      <a href="https://arxiv.org/abs/2504.16680">Paper</a> ·
      <a href="https://sites.google.com/view/uncertainty-aware-rwm">Project page</a>
    </td>
  </tr>
</table>

## News

- **2026-12-07:** Released v2.0, which follows v2.0 of Robotic World Model with RSL-RL 6 and adds Unitree G1. The
  previous version is tagged v1.0 and kept on the `legacy` branch.
- **2026-01-09:** Initial release.

## Installation

Clone this project and install it in a Python environment of version 3.10 or newer:

```bash
git clone https://github.com/leggedrobotics/robotic_world_model_lite.git
cd robotic_world_model_lite
python -m pip install -e .
```

This installs PyTorch and `rsl_rl_rwm`, the fork of RSL-RL with the learning algorithm (`MBPOPPO` and
`RecurrentDynamics`).

## Offline learning

Offline learning optimizes a policy without a simulator, from a recorded dataset and a frozen world model ensemble of
five members. The policy is trained from scratch on imagined rollouts only. The rollouts start from the states of the
dataset, and the reward of every imagined step is penalized with the disagreement of the ensemble members, weighted by
`uncertainty_penalty_weight`.

```bash
python scripts/train.py --task anymal_d_flat
python scripts/train.py --task g1_flat
```

The run is logged to `logs/rsl_rl/<task>/<run>` for TensorBoard, with a checkpoint every 50 iterations. Add
`--logger wandb` to log to Weights & Biases, which needs `pip install wandb`. `--device cpu` runs without a GPU.

Offline learning can also continue a policy: `--checkpoint <checkpoint>` loads the policy of a checkpoint, while the
world model still comes from `load_path`.

### ANYmal D

The task takes the rewards, commands and events of Isaac Lab's `Isaac-Velocity-Flat-AnymalD`.

- **Iterations:** 8000.
- **Penalty:** `uncertainty_penalty_weight = -0.02`.
- **Limit on the imagined states:** they may leave the range of the dataset states by five times that range
  (`state_bound_margin = 5.0`).
- **Imagined commands:** they change every 2 to 2.4 s (`command_resampling_time_range = (2.0, 2.4)`).

### Unitree G1

The task takes the rewards, commands and events of Isaac Lab's `Isaac-Velocity-Flat-G1`.

- **Iterations:** 5000.
- **Penalty:** `uncertainty_penalty_weight = -0.001`.
- **Limit on the imagined states:** they may leave the range of the dataset states by half that range
  (`state_bound_margin = 0.5`).
- **Imagined commands:** they change every 5 to 6 s (`command_resampling_time_range = (5.0, 6.0)`), i.e. once at the
  start of an imagined episode.

### Dataset and world model

`src/rwm_lite/assets/data/anymal_d` and `src/rwm_lite/assets/data/g1` each hold a dataset and a world model:

| File | Content |
|---|---|
| `state_action_data_0.csv` | 10000 steps of one robot under a policy trained in simulation, recorded with Isaac Lab. |
| `world_model_ensemble.pt` | Ensemble of five members, fitted to simulated experience with Robotic World Model. |

Each row of a dataset holds one step at the control rate of 50 Hz:

| Columns | Content |
|---|---|
| 3 | Base linear velocity [m/s] in the base frame |
| 3 | Base angular velocity [rad/s] in the base frame |
| 3 | Gravity direction in the base frame |
| 3 × joints | Joint positions [rad] relative to the default ones, joint velocities [rad/s] and joint efforts [N m] |
| feet | Horizontal speed of each foot [m/s], Unitree G1 only |
| joints | Policy action that led to the state |
| labels | Contact of each undesired-contact body and of each foot, followed by the base contact that ends the episode |

ANYmal D has 12 joints, four undesired-contact bodies (the thighs) and four feet. Unitree G1 has 37 joints, no
undesired-contact body and two feet. `src/rwm_lite/config/<robot>.py` gives the order of the joints.

Use another dataset with `agent.dataset_path=<csv or directory>` and another world model with
`agent.algorithm.world_model_cfg.load_path=<checkpoint>`. A phase 1 checkpoint of Robotic World Model with five
members is such a world model. For a longer dataset, raise `agent.algorithm.world_model_cfg.replay_buffer_capacity`
to its number of steps, so that imagined rollouts start from all of its states.

### Evaluation

The checkpoints have the format of Robotic World Model. Play a policy in simulation there, or score it with
`--evaluate`:

```bash
uv run isaaclab play --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel \
    --agent rsl_rl_ppo_cfg_entry_point --checkpoint <checkpoint> [--evaluate]
```

For Unitree G1, replace `AnymalD` with `G1`.

## Configuration

The paths are relative to `src/rwm_lite`:

- `config/<robot>.py` holds the settings of a task: the imagined task (`TASK_CFG`) with its rewards, commands,
  observation noise and pushes, and the runner (`OFFLINE_CFG`) with the policy, the world model and the imagination
  settings, e.g. `num_imagined_envs` and `uncertainty_penalty_weight`.
- `rwm.py` computes the observations, rewards and terminations of imagined states from the task configuration.
- `dataset_env.py` replays the dataset, which provides the states that imagined rollouts start from.
- `rwm_cfg.py` documents every setting.

Every setting can be overridden on the command line as `agent.<key>=<value>`, e.g.
`agent.algorithm.uncertainty_penalty_weight=-0.05` or
`agent.algorithm.task_cfg.rewards.action_rate_l2.weight=-0.02`.

## Docker

`docker/` extends the [PyTorch image](https://hub.docker.com/r/pytorch/pytorch) with this project and RSL-RL. Build
the project image:

```bash
docker compose --file docker/docker-compose.yaml --env-file docker/.env.base build
```

Start the container and open a shell in it. The project is mounted from the host, so the container runs the code of
the checkout and writes its logs to `logs/` in the project directory:

```bash
docker compose --file docker/docker-compose.yaml --env-file docker/.env.base up --detach
docker exec --interactive --tty rwm-lite bash
```

Inside the container, the commands of this document run unchanged:

```bash
python scripts/train.py --task anymal_d_flat
```

The container uses the GPUs of the host, which needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and runs as the user with uid 1000. RSL-RL and the other dependencies are part of the image, so the image only has
to be rebuilt when `pyproject.toml` changes.

Stop the container with `docker compose --file docker/docker-compose.yaml --env-file docker/.env.base down`.

## Citation

```bibtex
@article{li2025robotic,
  title={Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics},
  author={Li, Chenhao and Krause, Andreas and Hutter, Marco},
  journal={arXiv preprint arXiv:2501.10100},
  year={2025}
}
@article{li2025uncertainty,
  title={Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots},
  author={Li, Chenhao and Krause, Andreas and Hutter, Marco},
  journal={arXiv preprint arXiv:2504.16680},
  year={2025}
}
```
