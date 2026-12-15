# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for online learning on a dataset while it is recorded."""

import threading
import time
from dataclasses import asdict

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from rwm_lite.config import ONLINE_TASKS, TASKS
from rwm_lite.dataset_env import StreamEnv


def record(directory, rows, rows_per_file, delay=0.0):
    """Append the rows to the directory as a recorder does, each in two writes, and return the recording thread."""

    def run():
        for index, row in enumerate(rows):
            line = ",".join(str(value) for value in row) + "\n"
            for part in (line[:20], line[20:]):
                with open(directory / f"state_action_data_{index // rows_per_file}.csv", "a") as file:
                    file.write(part)
                time.sleep(delay)

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def provided_rows(num_rows):
    """Return the first rows of the provided dataset."""
    return np.loadtxt(TASKS["anymal_d_flat"].dataset_path, delimiter=",", dtype=np.float32, max_rows=num_rows)


def test_stream_env_follows_the_recording(tmp_path):
    """The environment must return every recorded row in order and start a new episode after a termination."""
    rows = provided_rows(40)
    # the base is in contact for three steps
    rows[20:23, -1] = 1.0
    thread = record(tmp_path, rows, rows_per_file=16, delay=0.002)
    env = StreamEnv(asdict(TASKS["anymal_d_flat"].algorithm.task_cfg), str(tmp_path), poll_interval=0.01)
    state_dim = env.get_observations()["state"].shape[-1]

    starts, successors, dones = [], [], []
    for _ in range(36):
        starts.append(env.get_observations()["state"][0])
        _, _, done, extras = env.step(torch.zeros(1, env.num_actions))
        successors.append(extras["final_obs"]["state"][0])
        dones.append(done.item())
    thread.join()

    # transitions lead from every row to the next one, except from the rows in contact
    start_ids = [index for index in range(39) if not 20 <= index < 23]
    assert torch.equal(torch.stack(starts), torch.from_numpy(rows[start_ids, :state_dim]))
    assert torch.equal(torch.stack(successors), torch.from_numpy(rows[[index + 1 for index in start_ids], :state_dim]))
    assert dones == [index == 19 for index in start_ids]


def test_online_learning(tmp_path):
    """Learner iterations on a recording must update the world model and the policy and save them."""
    (tmp_path / "data").mkdir()
    thread = record(tmp_path / "data", provided_rows(120), rows_per_file=100)
    agent_cfg = asdict(ONLINE_TASKS["anymal_d_flat"])
    agent_cfg["num_steps_per_env"] = 48
    agent_cfg["algorithm"]["num_imagined_envs"] = 64
    agent_cfg["algorithm"]["world_model_cfg"]["num_updates"] = 2
    agent_cfg["algorithm"]["world_model_cfg"]["batch_size"] = 64
    env = StreamEnv(agent_cfg["algorithm"]["task_cfg"], str(tmp_path / "data"), poll_interval=0.01)
    runner = OnPolicyRunner(env, agent_cfg, log_dir=str(tmp_path / "run"), device="cpu")
    models = {"actor": runner.alg.actor, "world_model": runner.alg.dynamics.world_model}
    initial = {name: [parameter.clone() for parameter in model.parameters()] for name, model in models.items()}
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
    thread.join()

    assert (tmp_path / "run" / "model_1.pt").is_file()
    for name, model in models.items():
        parameters = list(model.parameters())
        assert any(not torch.equal(before, after) for before, after in zip(initial[name], parameters, strict=True))
        assert all(torch.isfinite(parameter).all() for parameter in parameters)
