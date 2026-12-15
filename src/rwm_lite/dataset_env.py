# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recorded transitions as a vectorized environment for learning without a simulator."""

from __future__ import annotations

import glob
import io
import os
import re
import sys
import time
from collections import deque

import numpy as np
import torch
from rsl_rl.env import VecEnv
from rsl_rl.utils import resolve_class
from tensordict import TensorDict


class DatasetEnv(VecEnv):
    """Vectorized environment that replays recorded transitions of a velocity-tracking task.

    The dataset is a sequence of steps recorded at the control rate. Each row holds the physical state, the action
    that led to it, and the contact and termination events observed with it. The sequence is split into one
    equally long segment per environment. Stepping ignores its actions and advances every environment along its
    segment, so the observations reproduce the physical state, the labels and the applied action of the recorded
    transitions. Velocity commands are sampled uniformly for each step, as they are not recorded.
    """

    def __init__(self, task_cfg: dict, dataset_path: str, num_envs: int, device: str = "cpu"):
        """Load the dataset and split it into segments.

        Args:
            task_cfg: The configuration of the imagined task that interprets the dataset.
            dataset_path: A CSV file or a directory of CSV files with one recorded step per row.
            num_envs: The number of segments replayed in parallel.
            device: The device of the observations.
        """
        self.cfg = {"dataset_path": dataset_path, "num_envs": num_envs}
        self.device = device
        self.num_envs = num_envs
        files = (
            sorted(glob.glob(os.path.join(dataset_path, "*.csv"))) if os.path.isdir(dataset_path) else [dataset_path]
        )
        data = np.concatenate([np.loadtxt(file, delimiter=",", dtype=np.float32, ndmin=2) for file in files])
        num_steps = len(data) // num_envs
        self._data = torch.from_numpy(data[: num_steps * num_envs]).to(device).unflatten(0, (num_envs, num_steps))
        self.max_episode_length = num_steps - 1
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._env_ids = torch.arange(num_envs, device=device)
        self._init_task(task_cfg, self._data.shape[-1])

    def get_observations(self) -> TensorDict:
        """Return the recorded observations of the current steps."""
        return self._get_observations(self._data[self._env_ids, self.episode_length_buf])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Advance every environment along its segment and restart it at the end of the segment."""
        steps = self.episode_length_buf + 1
        final_obs = self._get_observations(self._data[self._env_ids, steps])
        time_outs = steps >= self.max_episode_length
        dones = time_outs | (final_obs["labels"][:, -1] > 0.5)
        self.episode_length_buf = torch.where(time_outs, 0, steps)
        extras = {"final_obs": final_obs, "final_obs_every_step": True, "time_outs": time_outs}
        return self.get_observations(), torch.zeros(self.num_envs, device=self.device), dones, extras

    def _init_task(self, task_cfg: dict, num_columns: int) -> None:
        """Build the imagined task and derive the widths of the state, the action and the labels of a row."""
        task_class, task_cfg = resolve_class(task_cfg)
        num_labels = task_cfg["num_undesired_contacts"] + task_cfg["num_feet"] + 1
        num_feet_speeds = task_cfg["num_feet"] * task_cfg["feet_speed"]
        self.num_actions = (num_columns - 9 - num_feet_speeds - num_labels) // 4
        self._task = task_class(env=self, device=self.device, **task_cfg)
        self._widths = (self._task.representation.increment_dim, self.num_actions, self._task.num_labels)

    def _get_observations(self, rows: torch.Tensor) -> TensorDict:
        """Return the observation groups of one recorded row per environment."""
        state, prev_action, labels = rows.split(self._widths, dim=-1)
        goal = self._task.command_low + (self._task.command_high - self._task.command_low) * torch.rand(
            self.num_envs, 3, device=self.device
        )
        policy = self._task.actor_obs(
            self._task.representation.unflatten(state), goal, state.new_empty(self.num_envs, 0), prev_action[:, None]
        )["policy"]
        return TensorDict(
            {"policy": policy, "state": state, "goal": goal, "labels": labels, "prev_action": prev_action},
            batch_size=[self.num_envs],
            device=self.device,
        )


class StreamEnv(DatasetEnv):
    """Single environment that follows a dataset while it is recorded.

    A recorder appends one row per control step to ``state_action_data_<index>.csv`` in the dataset directory and
    continues with the next index when a file is full. Stepping waits for the next row, so a learner that has caught
    up with the rows already written advances at the rate of the recording. An episode ends at a row with the
    termination label, and the next episode starts at the first following row without it.
    """

    def __init__(self, task_cfg: dict, dataset_path: str, device: str = "cpu", poll_interval: float = 0.1):
        """Wait for the first recorded row and build the task from its width.

        Args:
            task_cfg: The configuration of the imagined task that interprets the dataset.
            dataset_path: The directory that the recorder writes to.
            device: The device of the observations.
            poll_interval: The time [s] between two looks for new rows while none are available.
        """
        self.cfg = {"dataset_path": dataset_path}
        self.device = device
        self.num_envs = 1
        self.max_episode_length = sys.maxsize
        self.episode_length_buf = torch.zeros(1, dtype=torch.long, device=device)
        self._directory = dataset_path
        self._poll_interval = poll_interval
        self._file_index: int | None = None
        self._file_offset = 0
        self._rows: deque[torch.Tensor] = deque()
        self._row = self._next_episode_start(self._next_row())
        self._init_task(task_cfg, self._row.shape[-1])

    def get_observations(self) -> TensorDict:
        """Return the observations of the current recorded row."""
        return self._get_observations(self._row)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Advance to the next recorded row, waiting until the recorder has written it."""
        successor = self._next_row()
        final_obs = self._get_observations(successor)
        dones = successor[:, -1] > 0.5
        self._row = self._next_episode_start(successor)
        self.episode_length_buf = torch.where(dones, 0, self.episode_length_buf + 1)
        extras = {"final_obs": final_obs, "final_obs_every_step": True, "time_outs": torch.zeros_like(dones)}
        return self.get_observations(), torch.zeros(1, device=self.device), dones, extras

    def _next_episode_start(self, row: torch.Tensor) -> torch.Tensor:
        """Return the given row or, while it holds the termination label, the first following row without it."""
        while row[0, -1] > 0.5:
            row = self._next_row()
        return row

    def _next_row(self) -> torch.Tensor:
        """Return the next recorded row. Shape: (1, num_columns)."""
        start = time.monotonic()
        notified = False
        while not self._rows:
            self._read_rows()
            if not self._rows:
                if not notified and time.monotonic() - start > 10.0:
                    print(f"Waiting for recorded steps in {self._directory}.")
                    notified = True
                time.sleep(self._poll_interval)
        return self._rows.popleft()

    def _read_rows(self) -> None:
        """Queue the rows that the recorder has completed since the last call."""
        if self._file_index is None:
            names = os.listdir(self._directory) if os.path.isdir(self._directory) else []
            indices = [
                int(match[1]) for name in names if (match := re.fullmatch(r"state_action_data_(\d+)\.csv", name))
            ]
            if not indices:
                return
            self._file_index = min(indices)
        # The current file is complete once the next one exists, which is checked before reading it
        next_file_exists = os.path.isfile(self._file_path(self._file_index + 1))
        with open(self._file_path(self._file_index), "rb") as file:
            file.seek(self._file_offset)
            data = file.read()
        # The recorder may be in the middle of a row
        data = data[: data.rfind(b"\n") + 1]
        self._file_offset += len(data)
        if data:
            rows = np.loadtxt(io.StringIO(data.decode()), delimiter=",", dtype=np.float32, ndmin=2)
            self._rows.extend(torch.from_numpy(rows).to(self.device).unsqueeze(1))
        elif next_file_exists:
            self._file_index += 1
            self._file_offset = 0

    def _file_path(self, index: int) -> str:
        """Return the path of the recorded file with the given index."""
        return os.path.join(self._directory, f"state_action_data_{index}.csv")
