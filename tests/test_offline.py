# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for offline learning on the provided datasets."""

from dataclasses import asdict

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner

from rwm_lite.config import TASKS
from rwm_lite.dataset_env import DatasetEnv


@pytest.mark.parametrize("task", list(TASKS))
def test_offline_learning(task, tmp_path):
    """Learner iterations on the provided dataset and world model must update the policy and save it."""
    agent_cfg = asdict(TASKS[task])
    agent_cfg["algorithm"]["num_imagined_envs"] = 64
    env = DatasetEnv(
        agent_cfg["algorithm"]["task_cfg"], agent_cfg["dataset_path"], agent_cfg["num_dataset_envs"], "cpu"
    )
    runner = OnPolicyRunner(env, agent_cfg, log_dir=str(tmp_path), device="cpu")
    initial = [parameter.clone() for parameter in runner.alg.actor.parameters()]
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)

    assert (tmp_path / "model_1.pt").is_file()
    assert any(
        not torch.equal(before, after) for before, after in zip(initial, runner.alg.actor.parameters(), strict=True)
    )
    assert all(torch.isfinite(parameter).all() for parameter in runner.alg.actor.parameters())
