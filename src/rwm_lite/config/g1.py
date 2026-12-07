# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline learning configuration for Unitree G1 velocity tracking on flat terrain.

The task settings are those of Isaac Lab's ``Isaac-Velocity-Flat-G1`` environment.
"""

from rwm_lite.assets import RWM_LITE_ASSETS_DIR
from rwm_lite.rwm import resolve_matching_names_values
from rwm_lite.rwm_cfg import (
    GaussianDistributionCfg,
    MbpoPpoAlgorithmCfg,
    MLPModelCfg,
    OfflineRunnerCfg,
    RecurrentDynamicsCfg,
    RecurrentWorldModelCfg,
    VelocityTrackingTaskCfg,
)

# Joints in the order of the state.
JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_elbow_roll_joint",
    "right_elbow_roll_joint",
    "left_five_joint",
    "left_three_joint",
    "left_zero_joint",
    "right_five_joint",
    "right_three_joint",
    "right_zero_joint",
    "left_six_joint",
    "left_four_joint",
    "left_one_joint",
    "right_six_joint",
    "right_four_joint",
    "right_one_joint",
    "left_two_joint",
    "right_two_joint",
]

# Soft position limits [rad] of the joints with a limit reward, relative to their default positions.
SOFT_JOINT_POS_LIMITS = {".*_ankle_pitch_joint": (-0.38, 0.89), ".*_ankle_roll_joint": (-0.24, 0.24)}


def _joint_values(default: float, values: dict[str, float]) -> list[float]:
    """Return one value per joint: the value of the joint name expression that matches it, or the default."""
    result = [default] * len(JOINT_NAMES)
    for index, value in zip(*resolve_matching_names_values(values, JOINT_NAMES), strict=True):
        result[index] = value
    return result


# Normalization statistics of the base linear velocity [m/s], base angular velocity [rad/s], projected gravity,
# joint positions [rad], joint velocities [rad/s], joint efforts [N*m] and feet speeds [m/s], rounded from a rollout
# of a trained policy.
STATE_MEAN = (
    [0.5, 0.0, 0.0]
    + [0.0, 0.0, 0.0]
    + [0.0, 0.0, -1.0]
    + _joint_values(0.0, {".*_hip_pitch_joint": -0.25, ".*_knee_joint": 0.5, ".*_ankle_pitch_joint": -0.15})
    + [0.0] * 37
    + _joint_values(
        0.0,
        {
            "left_hip_roll_joint": 8.0,
            "right_hip_roll_joint": -8.0,
            "left_hip_yaw_joint": -8.0,
            "right_hip_yaw_joint": 8.0,
            ".*_knee_joint": -20.0,
            "left_six_joint": 25.0,
            "right_six_joint": -25.0,
            "left_four_joint": 40.0,
            "right_four_joint": -40.0,
        },
    )
    + [0.6, 0.6]
)
STATE_STD = (
    [0.3, 0.3, 0.1]
    + [0.3, 0.15, 0.2]
    + [0.03, 0.06, 0.04]
    + _joint_values(
        0.05,
        {
            ".*_hip_(pitch|roll)_joint": 0.1,
            ".*_knee_joint": 0.15,
        },
    )
    + _joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 1.5,
            ".*_hip_(roll|yaw)_joint": 0.5,
            ".*_knee_joint": 3.5,
            ".*_ankle_pitch_joint": 2.5,
            ".*_ankle_roll_joint": 1.5,
            ".*_(shoulder_yaw|elbow_pitch|elbow_roll)_joint": 0.5,
        },
    )
    + _joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 15.0,
            ".*_hip_(roll|yaw)_joint": 12.0,
            ".*_knee_joint": 25.0,
            ".*_ankle_pitch_joint": 7.0,
            ".*_ankle_roll_joint": 5.0,
            "torso_joint": 12.0,
            ".*_shoulder_pitch_joint": 7.0,
            ".*_shoulder_roll_joint": 4.0,
            ".*_shoulder_yaw_joint": 1.5,
            ".*_elbow_pitch_joint": 3.0,
            ".*_six_joint": 15.0,
            ".*_four_joint": 25.0,
        },
    )
    + [0.8, 0.8]
)

TASK_CFG = VelocityTrackingTaskCfg(
    step_dt=0.02,
    rewards={
        # -- task
        "track_lin_vel_xy_exp": {"func": "track_lin_vel_xy_yaw_frame_exp", "weight": 1.0, "std": 0.5},
        "track_ang_vel_z_exp": {"func": "track_ang_vel_z_world_exp", "weight": 1.0, "std": 0.5},
        # -- penalties
        "lin_vel_z_l2": {"func": "lin_vel_z_l2", "weight": -0.2},
        "ang_vel_xy_l2": {"func": "ang_vel_xy_l2", "weight": -0.05},
        "dof_torques_l2": {
            "func": "joint_torques_l2",
            "weight": -2.0e-6,
            "joint_names": [".*_hip_.*", ".*_knee_joint"],
        },
        "dof_acc_l2": {"func": "joint_acc_l2", "weight": -1.0e-7, "joint_names": [".*_hip_.*", ".*_knee_joint"]},
        "action_rate_l2": {"func": "action_rate_l2", "weight": -0.005},
        "feet_air_time": {"func": "feet_air_time_positive_biped", "weight": 0.75, "threshold": 0.4},
        "flat_orientation_l2": {"func": "flat_orientation_l2", "weight": -1.0},
        # ankle joint limits
        "dof_pos_limits": {
            "func": "joint_pos_limits",
            "weight": -1.0,
            "joint_names": [".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
        },
        "termination_penalty": {"func": "is_terminated", "weight": -200.0},
        "feet_slide": {"func": "feet_slide", "weight": -0.1},
        # deviation from the default of the joints that are not essential for locomotion
        "joint_deviation_hip": {
            "func": "joint_deviation_l1",
            "weight": -0.1,
            "joint_names": [".*_hip_yaw_joint", ".*_hip_roll_joint"],
        },
        "joint_deviation_arms": {
            "func": "joint_deviation_l1",
            "weight": -0.1,
            "joint_names": [
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_roll_joint",
            ],
        },
        "joint_deviation_fingers": {
            "func": "joint_deviation_l1",
            "weight": -0.05,
            "joint_names": [
                ".*_five_joint",
                ".*_three_joint",
                ".*_six_joint",
                ".*_four_joint",
                ".*_zero_joint",
                ".*_one_joint",
                ".*_two_joint",
            ],
        },
        "joint_deviation_torso": {"func": "joint_deviation_l1", "weight": -0.1, "joint_names": ["torso_joint"]},
    },
    command_ranges={"lin_vel_x": (0.0, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
    # one command per imagined episode, which reduces the falls of the resulting policy
    command_resampling_time_range=(5.0, 6.0),
    observation_noise={
        "base_lin_vel": (-0.1, 0.1),
        "base_ang_vel": (-0.2, 0.2),
        "projected_gravity": (-0.05, 0.05),
        "joint_pos": (-0.01, 0.01),
        "joint_vel": (-1.5, 1.5),
    },
    push_velocity_range={"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
    push_interval_time_range=(10.0, 15.0),
    # labels: contacts of the two feet, followed by the torso contact
    num_feet=2,
    num_undesired_contacts=0,
    feet_speed=True,
    joint_names=JOINT_NAMES,
    soft_joint_pos_limits=SOFT_JOINT_POS_LIMITS,
)
"""Imagined velocity-tracking task of Unitree G1."""

OFFLINE_CFG = OfflineRunnerCfg(
    num_steps_per_env=24,
    max_iterations=5000,
    save_interval=50,
    experiment_name="g1_flat",
    run_name="offline",
    actor=MLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=GaussianDistributionCfg(init_std=1.0),
    ),
    critic=MLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
    ),
    algorithm=MbpoPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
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
            label_lookahead=1,
            # the world model is fixed
            num_updates=0,
            batch_size=5000,
            loss_weights={"state": 1.0, "bound": 1.0, "label": 10.0},
            state_bound_margin=0.5,
            replay_buffer_capacity=10000,
            load_path=str(RWM_LITE_ASSETS_DIR / "g1" / "world_model_ensemble.pt"),
        ),
        num_imagined_envs=8192,
        horizon=24,
        max_imagined_episode_length=256,
        uncertainty_penalty_weight=-0.001,
    ),
    dataset_path=str(RWM_LITE_ASSETS_DIR / "g1" / "state_action_data_0.csv"),
    num_dataset_envs=100,
)
"""Policy optimization on the provided dataset with the provided world model ensemble.

The policy is trained from scratch on imagined rollouts only. They start from the states of the dataset, and their
rewards are penalized with the epistemic uncertainty of the ensemble.
"""
