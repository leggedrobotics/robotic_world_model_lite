# Robotic World Model Lite

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)

Model-based reinforcement learning for legged locomotion, without a simulator. A recurrent world model predicts the
dynamics of the robot, and the policy is optimized with PPO on rollouts imagined by that model from recorded steps.
The steps come from a fixed dataset (offline) or from a dataset that is still being recorded, e.g. by the robot
(online). The only dependencies are PyTorch and [RSL-RL](https://github.com/leggedrobotics/rsl_rl_rwm).

This is the lightweight version of [Robotic World Model](https://github.com/leggedrobotics/robotic_world_model), which
adds the simulated tasks, the fitting of a world model in simulation, and the play and evaluation of a policy with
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

- **2026-12-15:** Added online learning for ANYmal D, which follows a dataset while it is recorded.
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
| `world_model.pt` | Single model fitted in the same way, with the policy of its run, for online learning. ANYmal D only. |
| `fall_data/fall_data_isaaclab.csv` | 30 falls of one robot under an early policy of a training in simulation, each with up to 160 steps before the fall, recorded with Isaac Lab, for online learning. ANYmal D only. |
| `fall_data/fall_data_gazebo.csv` | 30 falls of the robot during online learning in the Gazebo simulation of the ANYmal software, each with the 134 steps before the fall and their velocity commands, for online learning. ANYmal D only. |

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
| 3 | Velocity command of the step: linear x and y [m/s] and yaw rate [rad/s]. Optional, only in `fall_data/fall_data_gazebo.csv` of the provided datasets |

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

## Online learning

Online learning follows a dataset while it is recorded, e.g. by a robot that runs the latest policy. It is phase 2 of
Robotic World Model with the recording in place of the simulator. In every learner iteration, the run takes the next
recorded steps, updates the world model on all steps recorded so far, and trains the policy on imagined rollouts,
which start from the recorded states. The world model is a single model, so there is no uncertainty penalty.

```bash
python scripts/train.py --task anymal_d_flat --online
```

The run follows the directory `logs/online/data/train` (`agent.dataset_path`). A recorder appends one row per control
step to `state_action_data_<index>.csv` in that directory, in the format of the
[dataset](#dataset-and-world-model), and continues with the next index when a file is full. The run starts with the
oldest row in the directory and waits whenever it has caught up with the recorder. A row with the base contact label
ends an episode, and the next episode starts at the first following row without the label. The last row of a file
also ends an episode, so a recorder that starts a new file after an interruption keeps the steps before and after
it apart.

If the rows hold the velocity command that the robot followed, the run logs how the robot does, per learner
iteration: the reward of the recorded steps by the reward function of imagination (`Robot/reward`, with one entry
per reward term), the velocity tracking errors (`Robot/lin_vel_error`, `Robot/ang_vel_error`) and the share of
steps with a base contact (`Robot/termination`). Without the command, the run samples the commands and logs no
reward.

The run hands its policy back to the robot: it writes `policy_<index>.onnx` to `logs/online/policies`
(`agent.policy_export_dir`) when it starts and after every learner iteration (`agent.policy_export_interval`). The
index continues after the highest one in the directory, so a controller that loads the file with the highest index
always runs the latest policy. `agent.policy_export_dir=null` exports no policy.

The world model and the policy both start from the provided `world_model.pt`, a phase 1 checkpoint of Robotic World
Model. It also holds the policy of that run, which PPO trained in simulation. `--checkpoint <checkpoint>` continues
the policy of another checkpoint, and `agent.checkpoint=null` trains the policy from scratch. Start from another
world model, e.g. that of an earlier online run, with `agent.algorithm.world_model_cfg.load_path=<checkpoint>`.

The run combines a recorded dataset with the steps of the robot: it places the falls of the provided `fall_data`
directory (`agent.algorithm.world_model_cfg.dataset_path`) in the replay buffer before the first step. The world model
is then fitted to both, and the imagined rollouts start from both. This keeps falls in the replay buffer, which the
world model otherwise only sees when the robot falls, so that the robot falls less often during the run. Falls of the
robot itself help more than falls from another simulation alone: `fall_data_gazebo.csv` holds falls of the robot in the
Gazebo simulation of the ANYmal software, so replace it with falls from the recordings of your own robot. Use another
dataset in the format above with `agent.algorithm.world_model_cfg.dataset_path=<csv or directory>`, or none with
`agent.algorithm.world_model_cfg.dataset_path=null`. The share of the dataset shrinks as the robot records steps, so
keep the dataset small against the recording of a run: a large one slows the policy down.

To try online learning without a robot, replay the provided dataset as a recording from a second terminal. This
shows the mechanics only, as the replayed steps do not come from the policy that is being trained:

```bash
python scripts/replay_dataset.py --task anymal_d_flat --repeat 3
```

### ANYmal D

The settings that differ from offline learning are those of phase 2 of Robotic World Model, adapted to a single
robot:

- **Recorded steps per iteration:** 72 (`num_steps_per_env = 72`), i.e. 1.44 s of recording, instead of the 240 steps
  that the 10 simulated robots of phase 2 provide per iteration. A single robot records slowly, and the policy
  improves with the number of iterations, so shorter iterations raise the reward earlier. The computer must finish
  an iteration within its recording time, otherwise the policy on the robot falls behind.
- **Iterations:** 2000, i.e. 48 min of recording.
- **World model:** the single model, updated with 6 optimizer steps per iteration (`num_updates = 6`), i.e. as often
  per recorded step as in phase 2 (20 per 240 steps), and without uncertainty penalty
  (`uncertainty_penalty_weight = 0.0`).
- **Learning rate of the world model:** 1e-4 (`world_model_learning_rate = 1.0e-4`) instead of the 1e-3 of phase 2.
  A single robot records few steps in the first minutes, and larger updates on them degrade the provided world model
  before it has adapted to the robot.
- **Falls:** the 60 falls of `fall_data` are in the replay buffer from the start (`dataset_path`): 30 recorded with
  Isaac Lab and 30 of the robot in Gazebo. A robot that starts from a trained policy rarely falls, and a world model
  that is updated on its steps alone forgets falls, so that the policy falls more often. Falls of the robot itself
  reduce its falls further. More falls slow the policy down.
- **Limit on the imagined states:** they may leave the range of the recorded states by half that range
  (`state_bound_margin = 0.5`, the default).
- **Imagined episodes:** they last up to 64 steps (`max_imagined_episode_length = 64`).
- **Policy updates:** 48 imagined steps per environment (`horizon = 48`) and 10 learning epochs
  (`num_learning_epochs = 10`) per iteration, twice the values of phase 2. The computer waits for the robot most of an
  iteration, and using this time for policy optimization raises the reward earlier.

## Configuration

The paths are relative to `src/rwm_lite`:

- `config/<robot>.py` holds the settings of a task: the imagined task (`TASK_CFG`) with its rewards, commands,
  observation noise and pushes, and the runners (`OFFLINE_CFG` and, for ANYmal D, `ONLINE_CFG`) with the policy, the
  world model and the imagination settings, e.g. `num_imagined_envs` and `uncertainty_penalty_weight`.
- `rwm.py` computes the observations, rewards and terminations of imagined states from the task configuration.
- `dataset_env.py` replays a dataset (`DatasetEnv`) or follows it while it is recorded (`StreamEnv`). The recorded
  states are those that imagined rollouts start from.
- `online_runner.py` exports the policy during online learning.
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
