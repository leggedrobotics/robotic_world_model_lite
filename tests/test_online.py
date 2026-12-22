# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for online learning on a dataset while it is recorded."""

import threading
import time
from dataclasses import asdict

import numpy as np
import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator

from rwm_lite.config import ONLINE_TASKS, TASKS
from rwm_lite.dataset_env import StreamEnv
from rwm_lite.online_runner import OnlineRunner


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


def provided_rows(num_rows, with_command=False):
    """Return the first rows of the provided dataset, optionally followed by a velocity command per row."""
    rows = np.loadtxt(TASKS["anymal_d_flat"].dataset_path, delimiter=",", dtype=np.float32, max_rows=num_rows)
    if with_command:
        commands = np.random.default_rng(0).uniform(-1.0, 1.0, (num_rows, 3)).astype(np.float32)
        rows = np.concatenate((rows, commands), axis=1)
    return rows


@pytest.mark.parametrize("with_command", [False, True])
def test_stream_env_follows_the_recording(tmp_path, with_command):
    """The environment must return every recorded row in order and end the episodes at terminations and files."""
    rows = provided_rows(40, with_command)
    # the base is in contact for three steps
    rows[20:23, 65] = 1.0
    thread = record(tmp_path, rows, rows_per_file=16, delay=0.002)
    env = StreamEnv(asdict(TASKS["anymal_d_flat"].algorithm.task_cfg), str(tmp_path), poll_interval=0.01)
    state_dim = env.get_observations()["state"].shape[-1]

    starts, goals, successors, rewards, dones, time_outs = [], [], [], [], [], []
    for _ in range(36):
        observations = env.get_observations()
        starts.append(observations["state"][0])
        goals.append(observations["goal"][0])
        _, reward, done, extras = env.step(torch.zeros(1, env.num_actions))
        successors.append(extras["final_obs"]["state"][0])
        rewards.append(reward.item())
        dones.append(done.item())
        time_outs.append(extras["time_outs"].item())
        assert ("log" in extras) == with_command
    thread.join()

    # transitions lead from every row to the next one, except from the rows in contact
    start_ids = [index for index in range(39) if not 20 <= index < 23]
    assert torch.equal(torch.stack(starts), torch.from_numpy(rows[start_ids, :state_dim]))
    assert torch.equal(torch.stack(successors), torch.from_numpy(rows[[index + 1 for index in start_ids], :state_dim]))
    # an episode ends with the first row in contact and, as a time-out, with the last row of a file
    assert time_outs == [index + 1 in (16, 32) for index in start_ids]
    assert dones == [index == 19 or index + 1 in (16, 32) for index in start_ids]
    # a recorded command is the goal of its step and gives the step a reward, which the last step also logs
    if with_command:
        assert torch.equal(torch.stack(goals), torch.from_numpy(rows[start_ids, 66:]))
        assert all(np.isfinite(rewards)) and any(rewards)
        assert extras["log"]["Robot/reward"].item() == rewards[-1]
    else:
        assert not any(rewards)


def test_dataset_is_combined_with_the_recording(tmp_path):
    """A dataset must be in the replay buffer before the first recorded step, split into its episodes."""
    (tmp_path / "data").mkdir()
    thread = record(tmp_path / "data", provided_rows(2), rows_per_file=100)
    rows = provided_rows(20, with_command=True)
    # the base is in contact for two steps
    rows[10:12, 65] = 1.0
    np.savetxt(tmp_path / "dataset.csv", rows, delimiter=",")
    agent_cfg = asdict(ONLINE_TASKS["anymal_d_flat"])
    agent_cfg["policy_export_dir"] = None
    agent_cfg["algorithm"]["num_imagined_envs"] = 64
    agent_cfg["algorithm"]["world_model_cfg"]["dataset_path"] = str(tmp_path / "dataset.csv")
    env = StreamEnv(agent_cfg["algorithm"]["task_cfg"], str(tmp_path / "data"), poll_interval=0.01)
    runner = OnlineRunner(env, agent_cfg, log_dir=None, device="cpu")
    thread.join()

    # transitions lead from every row to the next one, except from the rows in contact
    start_ids = [index for index in range(19) if not 10 <= index < 12]
    storage = runner.alg.dynamics.storage
    assert storage.num_steps == len(start_ids)
    stored = storage.transitions[: storage.num_steps, 0]
    assert torch.equal(stored["state"], torch.from_numpy(rows[start_ids, :45]))
    assert torch.equal(stored["next_state"], torch.from_numpy(rows[[index + 1 for index in start_ids], :45]))
    assert torch.equal(stored["actions"], torch.from_numpy(rows[[index + 1 for index in start_ids], 45:57]))
    assert torch.equal(stored["goal"], torch.from_numpy(rows[start_ids, 66:]))
    # an episode ends with the first row in contact and with the last row of the dataset
    assert stored["dones"].tolist() == [index in (9, 18) for index in start_ids]


def test_online_learning(tmp_path):
    """Learner iterations on a recording must update the world model and the policy, save and export them."""
    (tmp_path / "data").mkdir()
    thread = record(tmp_path / "data", provided_rows(120, with_command=True), rows_per_file=100)
    agent_cfg = asdict(ONLINE_TASKS["anymal_d_flat"])
    agent_cfg["num_steps_per_env"] = 48
    agent_cfg["policy_export_dir"] = str(tmp_path / "policies")
    agent_cfg["algorithm"]["num_imagined_envs"] = 64
    agent_cfg["algorithm"]["world_model_cfg"]["num_updates"] = 2
    agent_cfg["algorithm"]["world_model_cfg"]["batch_size"] = 64
    env = StreamEnv(agent_cfg["algorithm"]["task_cfg"], str(tmp_path / "data"), poll_interval=0.01)
    runner = OnlineRunner(env, agent_cfg, log_dir=str(tmp_path / "run"), device="cpu")
    models = {"actor": runner.alg.actor, "world_model": runner.alg.dynamics.world_model}
    initial = {name: [parameter.clone() for parameter in model.parameters()] for name, model in models.items()}
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
    thread.join()

    assert (tmp_path / "run" / "model_1.pt").is_file()
    for name, model in models.items():
        parameters = list(model.parameters())
        assert any(not torch.equal(before, after) for before, after in zip(initial[name], parameters, strict=True))
        assert all(torch.isfinite(parameter).all() for parameter in parameters)

    # the policy is exported before the first and after every learner iteration, and the last file holds the actor
    assert sorted(path.name for path in (tmp_path / "policies").iterdir()) == [
        "policy_1.onnx",
        "policy_2.onnx",
        "policy_3.onnx",
    ]
    exported = onnx.load(str(tmp_path / "policies" / "policy_3.onnx"))
    onnx.checker.check_model(exported)
    policy = runner.alg.get_policy().as_onnx().eval()
    (obs,) = policy.get_dummy_inputs()
    obs = torch.randn_like(obs)
    (actions,) = ReferenceEvaluator(exported).run(None, {policy.input_names[0]: obs.numpy()})
    assert torch.allclose(torch.from_numpy(actions), policy(obs), atol=1e-5)
