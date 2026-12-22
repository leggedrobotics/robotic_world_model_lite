# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Typed configuration for learning with a robotic world model, without a simulator.

The classes hold the settings that RSL-RL reads from the runner configuration. :func:`dataclasses.asdict` turns a
runner configuration into the dictionary that RSL-RL expects.
"""

from dataclasses import dataclass, field


@dataclass
class GaussianDistributionCfg:
    """Gaussian action distribution of the actor."""

    class_name: str = "GaussianDistribution"
    """The distribution class resolved by RSL-RL."""

    init_std: float = 1.0
    """Initial standard deviation of the actions."""

    std_type: str = "scalar"
    """Parameterization of the standard deviation, ``"scalar"`` or ``"log"``."""

    std_range: tuple[float, float] = (1e-6, 1e6)
    """Range the standard deviation is clamped to."""


@dataclass
class MLPModelCfg:
    """Feed-forward actor or critic."""

    class_name: str = "MLPModel"
    """The model class resolved by RSL-RL."""

    hidden_dims: list[int] = field(default_factory=lambda: [128, 128, 128])
    """Hidden widths of the network."""

    activation: str = "elu"
    """Activation of the network."""

    obs_normalization: bool = False
    """Whether the observations are normalized with running statistics."""

    distribution_cfg: GaussianDistributionCfg | None = None
    """Output distribution. None for a model without one, e.g. the critic."""


@dataclass
class VelocityTrackingTaskCfg:
    """Imagined velocity-tracking task of a legged robot.

    The task computes the observations, rewards and terminations of imagined states. It defines the whole MDP of the
    policy, since no simulator does.
    """

    class_name: str = "rwm_lite.rwm:VelocityTrackingTask"
    """The task class resolved by RSL-RL."""

    step_dt: float = 0.02
    """Control period [s]."""

    rewards: dict[str, dict] = field(default_factory=dict)
    """Reward terms by name. Each term holds its function (``func``), its ``weight`` and the parameters of the
    function: ``std`` [m/s or rad/s] of a tracking kernel, ``threshold`` [s] of an air time reward or ``joint_names``
    of a reward on a selection of joints. The reward of a step is the sum of the weighted terms times ``step_dt``."""

    command_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Ranges of the velocity command: ``lin_vel_x`` [m/s], ``lin_vel_y`` [m/s] and ``ang_vel_z`` [rad/s]."""

    command_resampling_time_range: tuple[float, float] = (2.0, 2.4)
    """Range of the time [s] between imagined command resamples."""

    observation_noise: dict[str, tuple[float, float]] | None = None
    """Range of the uniform noise added to each term of the policy observation, by term name. Terms without an entry
    are not corrupted, and None disables the noise."""

    push_velocity_range: dict[str, tuple[float, float]] | None = None
    """Ranges of the base velocity [m/s] added by an imagined push along ``x`` and ``y``. None disables the pushes."""

    push_interval_time_range: tuple[float, float] = (10.0, 15.0)
    """Range of the time [s] between imagined pushes."""

    num_feet: int = 4
    """Number of feet with a contact label."""

    num_undesired_contacts: int = 4
    """Number of undesired-contact bodies with a contact label."""

    feet_speed: bool = False
    """Whether the state ends with the horizontal speed [m/s] of each foot. The feet slide reward needs it."""

    joint_names: list[str] | None = None
    """Names of the joints in the order of the state. Rewards on a selection of joints need them."""

    soft_joint_pos_limits: dict[str, tuple[float, float]] | None = None
    """Soft position limits [rad] relative to the default positions, by joint name expression. The joint limit reward
    needs them."""


@dataclass
class RecurrentWorldModelCfg:
    """Recurrent ensemble predictions of the next state and optional event labels."""

    class_name: str = "RecurrentWorldModel"
    """The world-model class resolved by RSL-RL."""

    ensemble_size: int = 1
    """Number of prediction heads whose disagreement measures the epistemic uncertainty."""

    rnn_type: str = "gru"
    """Type of the recurrent networks, ``"gru"`` or ``"lstm"``."""

    rnn_hidden_dim: int = 256
    """Hidden width of the recurrent networks."""

    rnn_num_layers: int = 2
    """Number of layers of the recurrent networks."""

    hidden_dims: tuple[int, ...] = (128,)
    """Hidden widths of the state mean and standard deviation heads."""

    label_hidden_dims: tuple[int, ...] = (128,)
    """Hidden widths of the event-label heads."""

    activation: str = "relu"
    """Activation of the heads."""

    state_mean: list[float] | None = None
    """Mean of each state dimension used to normalize the states. None uses zero."""

    state_std: list[float] | None = None
    """Standard deviation of each state dimension used to normalize the states. None uses one."""

    action_mean: list[float] | None = None
    """Mean of each action dimension used to normalize the actions. None uses zero."""

    action_std: list[float] | None = None
    """Standard deviation of each action dimension used to normalize the actions. None uses one."""


@dataclass
class RecurrentDynamicsCfg:
    """Replay and training settings for the learned recurrent dynamics."""

    model: RecurrentWorldModelCfg = field(default_factory=RecurrentWorldModelCfg)
    """Predictor trained on physical transitions."""

    history_length: int = 32
    """Number of steps that condition a prediction."""

    window_length: int = 8
    """Autoregressive dynamics fitting horizon."""

    label_lookahead: int = 1
    """Number of steps, starting at the predicted one, whose labels the task turns into the label targets of a step.
    Above one, the task implements ``label_targets``."""

    num_warmup_iterations: int = 0
    """Learner iterations of a run fitting only dynamics."""

    num_updates: int = 20
    """Dynamics optimizer steps per learner iteration. Zero keeps the dynamics fixed."""

    batch_size: int = 5000
    """Replay windows per ensemble member and dynamics optimizer step."""

    loss_weights: dict[str, float] = field(default_factory=lambda: {"state": 1.0, "bound": 1.0, "label": 1.0})
    """Weights of the state, standard-deviation bound and event-label losses."""

    state_bound_margin: float | None = 0.5
    """Fraction of the range of the replayed states by which an imagined state may leave that range before its
    rollout terminates. None never terminates a rollout for leaving the range."""

    replay_buffer_capacity: int = 1_000_000
    """Replay capacity in transitions across all environments."""

    max_replay_memory_fraction: float | None = None
    """Optional fraction of free CUDA memory available to replay at first insertion."""

    num_eval_trajectories: int = 100
    """Replayed action sequences along which autoregressive forecasts are evaluated."""

    eval_trajectory_length: int = 400
    """Number of steps of the evaluated forecasts."""

    eval_interval: int = 50
    """Learner iterations between forecast evaluations."""

    load_path: str | None = None
    """Checkpoint from which the world model is initialized. A checkpoint given to the run then does not provide the
    world model."""

    dataset_path: str | None = None
    """CSV file or directory of CSV files with recorded steps that are combined with the steps of the run in the
    replay buffer, e.g. falls that the run itself rarely shows. The task reads them with ``load_dataset``."""


@dataclass
class MbpoPpoAlgorithmCfg:
    """PPO updates on rollouts imagined with learned dynamics."""

    class_name: str = "MBPOPPO"
    """The algorithm class resolved by RSL-RL."""

    num_learning_epochs: int = 5
    """Number of learning epochs per update."""

    num_mini_batches: int = 4
    """Number of mini-batches per update."""

    learning_rate: float = 1.0e-3
    """Learning rate of the policy."""

    schedule: str = "adaptive"
    """Learning rate schedule."""

    gamma: float = 0.99
    """Discount factor."""

    lam: float = 0.95
    """Lambda of the generalized advantage estimation."""

    entropy_coef: float = 0.005
    """Coefficient of the entropy bonus."""

    desired_kl: float = 0.01
    """Desired KL divergence of the adaptive schedule."""

    max_grad_norm: float = 1.0
    """Maximum gradient norm."""

    value_loss_coef: float = 1.0
    """Coefficient of the value loss."""

    use_clipped_value_loss: bool = True
    """Whether the value loss is clipped."""

    clip_param: float = 0.2
    """Clipping parameter of the policy."""

    task_cfg: VelocityTrackingTaskCfg = field(default_factory=VelocityTrackingTaskCfg)
    """Imagined task."""

    world_model_cfg: RecurrentDynamicsCfg = field(default_factory=RecurrentDynamicsCfg)
    """Learned dynamics configuration."""

    num_imagined_envs: int = 0
    """Number of imagined environments. Zero disables imagination."""

    horizon: int = 24
    """Number of imagined policy steps per learner iteration."""

    max_imagined_episode_length: int = 256
    """Number of steps after which an imagined episode restarts from replay."""

    uncertainty_penalty_weight: float = 0.0
    """Weight of the epistemic uncertainty added to the reward of each imagined step."""

    use_real_rollouts: bool = False
    """Whether the policy is also updated on the rollouts of the environment. They hold the actions of the dataset
    and no rewards, so the policy is updated on imagined rollouts only."""

    world_model_learning_rate: float = 1.0e-3
    """Learning rate of the world model."""

    world_model_weight_decay: float = 0.0
    """Weight decay of the world model."""

    load_policy: bool = False
    """Whether a checkpoint given to the run also provides the policy and its training state. False trains the policy
    from scratch."""

    load_world_model: bool = True
    """Whether a checkpoint given to the run also provides the world model. A world model with its own ``load_path``
    is never taken from that checkpoint, and False fits the world model from scratch."""


@dataclass
class RunnerCfg:
    """Policy optimization on recorded steps with a learned world model, without a simulator."""

    seed: int = 42
    """Seed of the run."""

    num_steps_per_env: int = 24
    """Number of recorded steps that a learner iteration takes from each environment."""

    max_iterations: int = 5000
    """Number of learner iterations."""

    save_interval: int = 50
    """Learner iterations between checkpoints."""

    experiment_name: str = "rwm_lite"
    """Name of the directory under ``logs/rsl_rl`` that holds the runs."""

    run_name: str = ""
    """Suffix of the run directory."""

    logger: str = "tensorboard"
    """Logging service, ``"tensorboard"`` or ``"wandb"``."""

    wandb_project: str = "rwm_lite"
    """Project of the runs logged to Weights & Biases."""

    obs_groups: dict[str, list[str]] = field(
        default_factory=lambda: {
            "actor": ["policy"],
            "critic": ["policy"],
            "state": ["state"],
            "goal": ["goal"],
            "labels": ["labels"],
            "prev_action": ["prev_action"],
        }
    )
    """Observation groups of the dataset that form the inputs of the actor, the critic and the world model."""

    actor: MLPModelCfg = field(default_factory=MLPModelCfg)
    """Actor configuration."""

    critic: MLPModelCfg = field(default_factory=MLPModelCfg)
    """Critic configuration."""

    algorithm: MbpoPpoAlgorithmCfg = field(default_factory=MbpoPpoAlgorithmCfg)
    """Learning, task and world model configuration."""

    dataset_path: str = ""
    """CSV file or directory of CSV files with one recorded step per row."""


@dataclass
class OfflineRunnerCfg(RunnerCfg):
    """Policy optimization on a recorded dataset, which is replayed in segments."""

    run_name: str = "offline"
    """Suffix of the run directory."""

    num_dataset_envs: int = 100
    """Number of dataset segments replayed in parallel."""


@dataclass
class OnlineRunnerCfg(RunnerCfg):
    """Policy optimization on a dataset while it is recorded, with the world model updated on its steps."""

    run_name: str = "online"
    """Suffix of the run directory."""

    dataset_path: str = "logs/online/data/train"
    """Directory to which a recorder appends one row per control step, in ``state_action_data_<index>.csv``."""

    checkpoint: str | None = None
    """Checkpoint whose policy the run continues. None trains the policy from scratch."""

    policy_export_dir: str | None = "logs/online/policies"
    """Directory to which the policy is exported as ``policy_<index>.onnx`` during training, for a robot that runs
    the latest policy. None exports no policy."""

    policy_export_interval: int = 1
    """Learner iterations between two exported policies."""
