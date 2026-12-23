# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline and online learning configurations for ANYmal-D velocity tracking on flat terrain.

The task settings are those of Isaac Lab's ``Isaac-Velocity-Flat-AnymalD`` environment.
"""

from dataclasses import replace

from rwm_lite.assets import RWM_LITE_ASSETS_DIR
from rwm_lite.rwm_cfg import (
    GaussianDistributionCfg,
    MbpoPpoAlgorithmCfg,
    MLPModelCfg,
    OfflineRunnerCfg,
    OnlineRunnerCfg,
    RecurrentDynamicsCfg,
    RecurrentWorldModelCfg,
    VelocityTrackingTaskCfg,
)

# Normalization statistics of the base linear velocity [m/s], base angular velocity [rad/s], projected gravity,
# joint positions [rad], joint velocities [rad/s] and joint efforts [N*m], with the joints ordered as
# LF, LH, RF, RH for each of HAA, HFE and KFE.
STATE_MEAN = (
    [0.0, 0.0, 0.0]
    + [0.0, 0.0, 0.0]
    + [0.0, 0.0, -1.0]
    + [0.0] * 12
    + [0.0] * 12
    + [-2.0, -2.0, 2.0, 2.0, -6.0, 8.0, -6.0, 8.0, 12.0, -12.0, 12.0, -12.0]
)
STATE_STD = (
    [0.5, 0.5, 0.1]
    + [0.3, 0.3, 0.5]
    + [0.02, 0.02, 0.04]
    + [0.15] * 12
    + [1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5]
    + [15.0] * 12
)

TASK_CFG = VelocityTrackingTaskCfg(
    step_dt=0.02,
    rewards={
        # -- task
        "track_lin_vel_xy_exp": {"func": "track_lin_vel_xy_exp", "weight": 1.0, "std": 0.5},
        "track_ang_vel_z_exp": {"func": "track_ang_vel_z_exp", "weight": 0.5, "std": 0.5},
        # -- penalties
        "lin_vel_z_l2": {"func": "lin_vel_z_l2", "weight": -2.0},
        "ang_vel_xy_l2": {"func": "ang_vel_xy_l2", "weight": -0.05},
        "dof_torques_l2": {"func": "joint_torques_l2", "weight": -2.5e-5},
        "dof_acc_l2": {"func": "joint_acc_l2", "weight": -2.5e-7},
        "action_rate_l2": {"func": "action_rate_l2", "weight": -0.01},
        "feet_air_time": {"func": "feet_air_time", "weight": 0.5, "threshold": 0.5},
        "undesired_contacts": {"func": "undesired_contacts", "weight": -1.0},
        "flat_orientation_l2": {"func": "flat_orientation_l2", "weight": -5.0},
    },
    command_ranges={"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.0, 1.0)},
    command_resampling_time_range=(2.0, 2.4),
    observation_noise={
        "base_lin_vel": (-0.1, 0.1),
        "base_ang_vel": (-0.2, 0.2),
        "projected_gravity": (-0.05, 0.05),
        "joint_pos": (-0.01, 0.01),
        "joint_vel": (-1.5, 1.5),
    },
    push_velocity_range={"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
    push_interval_time_range=(10.0, 15.0),
    # labels: contacts of the four thighs and the four feet, followed by the base contact
    num_feet=4,
    num_undesired_contacts=4,
    feet_speed=False,
)
"""Imagined velocity-tracking task of ANYmal-D."""

OFFLINE_CFG = OfflineRunnerCfg(
    num_steps_per_env=24,
    max_iterations=8000,
    save_interval=50,
    experiment_name="anymal_d_flat",
    run_name="offline",
    actor=MLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=GaussianDistributionCfg(init_std=1.0),
    ),
    critic=MLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
    ),
    algorithm=MbpoPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        task_cfg=TASK_CFG,
        world_model_cfg=RecurrentDynamicsCfg(
            model=RecurrentWorldModelCfg(ensemble_size=5, state_mean=STATE_MEAN, state_std=STATE_STD),
            history_length=32,
            window_length=8,
            label_lookahead=64,
            # the world model is fixed
            num_updates=0,
            batch_size=5000,
            # the dataset covers a narrower range of states than the experience of a run with a simulator
            state_bound_margin=5.0,
            replay_buffer_capacity=10000,
            load_path=str(RWM_LITE_ASSETS_DIR / "anymal_d" / "world_model_ensemble.pt"),
        ),
        num_imagined_envs=8192,
        horizon=24,
        max_imagined_episode_length=256,
        uncertainty_penalty_weight=-0.02,
    ),
    dataset_path=str(RWM_LITE_ASSETS_DIR / "anymal_d" / "state_action_data_0.csv"),
    num_dataset_envs=100,
)
"""Policy optimization on the provided dataset with the provided world model ensemble.

The policy is trained from scratch on imagined rollouts only. They start from the states of the dataset, and their
rewards are penalized with the epistemic uncertainty of the ensemble.
"""

ONLINE_CFG = OnlineRunnerCfg(
    # a single robot records slowly: fewer recorded steps per learner iteration than the 240 of the 10 robots of
    # phase 2 of Robotic World Model, so that the policy is updated more often
    num_steps_per_env=72,
    max_iterations=2000,
    save_interval=50,
    experiment_name="anymal_d_flat",
    run_name="online",
    actor=OFFLINE_CFG.actor,
    critic=OFFLINE_CFG.critic,
    algorithm=replace(
        OFFLINE_CFG.algorithm,
        world_model_cfg=RecurrentDynamicsCfg(
            model=RecurrentWorldModelCfg(state_mean=STATE_MEAN, state_std=STATE_STD),
            history_length=32,
            window_length=8,
            label_lookahead=64,
            # as many updates per recorded step as in phase 2 (20 per 240 steps)
            num_updates=6,
            batch_size=5000,
            load_path=str(RWM_LITE_ASSETS_DIR / "anymal_d" / "world_model.pt"),
            # the robot rarely falls, so that the world model forgets falls: falls recorded in simulation stay in
            # the replay buffer with the recorded steps and the robot falls less often
            dataset_path=str(RWM_LITE_ASSETS_DIR / "anymal_d" / "fall_data.csv"),
        ),
        max_imagined_episode_length=64,
        uncertainty_penalty_weight=0.0,
        # the computer waits for the robot most of an iteration: twice the imagined steps and twice the policy
        # updates of phase 2 per iteration raise the reward earlier and still fit into the recording time
        horizon=48,
        num_learning_epochs=10,
        # larger steps on the few recorded steps of the first minutes degrade the provided world model
        world_model_learning_rate=1.0e-4,
    ),
    # the checkpoint of the world model also holds the policy of its run, which PPO trained in simulation
    checkpoint=str(RWM_LITE_ASSETS_DIR / "anymal_d" / "world_model.pt"),
)
"""Policy optimization on a dataset while it is recorded, with the settings of phase 2 of Robotic World Model.

The provided world model is updated on the recorded steps and on the provided falls. The provided policy is
continued on imagined rollouts only, which start from the recorded states and from those of the falls.
"""
