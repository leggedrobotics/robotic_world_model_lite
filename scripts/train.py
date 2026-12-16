# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a policy in imagination on recorded steps with a learned world model, without a simulator."""

import argparse
import ast
import json
import os
import random
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from rwm_lite.config import ONLINE_TASKS, TASKS
from rwm_lite.dataset_env import DatasetEnv, StreamEnv
from rwm_lite.online_runner import OnlineRunner


def apply_overrides(cfg: dict, overrides: list[str]) -> None:
    """Set the entries of the runner configuration given as ``agent.<key>=<value>``, e.g. ``agent.seed=1``."""
    constants = {"null": None, "none": None, "true": True, "false": False}
    for override in overrides:
        key, separator, value = override.partition("=")
        if not key.startswith("agent.") or not separator:
            raise ValueError(f"Expected an override of the form agent.<key>=<value>, got: {override}")
        *path, name = key.removeprefix("agent.").split(".")
        node = cfg
        for part in path:
            node = node[part]
        if name not in node:
            raise KeyError(f"The configuration has no entry {key}.")
        if value.lower() in constants:
            node[name] = constants[value.lower()]
            continue
        try:
            node[name] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            node[name] = value


def main():
    """Train a policy on the dataset with the world model given by the runner configuration.

    Offline, the dataset is complete and the world model is fixed. Online, the run follows the dataset while it is
    recorded and updates the world model on its steps.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default="anymal_d_flat", choices=list(TASKS))
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_iterations", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--logger", type=str, default=None, choices=["tensorboard", "wandb"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint whose policy is continued.")
    parser.add_argument("--online", action="store_true", help="Follow a dataset while it is recorded.")
    args_cli, overrides = parser.parse_known_args()

    tasks = ONLINE_TASKS if args_cli.online else TASKS
    if args_cli.task not in tasks:
        parser.error(f"The task {args_cli.task} has no online configuration.")
    agent_cfg = asdict(tasks[args_cli.task])
    apply_overrides(agent_cfg, overrides)
    for name in ("seed", "max_iterations", "run_name", "logger"):
        if getattr(args_cli, name) is not None:
            agent_cfg[name] = getattr(args_cli, name)
    # An online configuration names the checkpoint of the policy that the run continues by default
    checkpoint = args_cli.checkpoint or agent_cfg.get("checkpoint")
    if checkpoint is not None:
        agent_cfg["algorithm"]["load_policy"] = True
    random.seed(agent_cfg["seed"])
    np.random.seed(agent_cfg["seed"])
    torch.manual_seed(agent_cfg["seed"])
    torch.cuda.manual_seed_all(agent_cfg["seed"])

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg["run_name"]:
        run_name += f"_{agent_cfg['run_name']}"
    log_dir = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg["experiment_name"], run_name))

    task_cfg, dataset_path = agent_cfg["algorithm"]["task_cfg"], agent_cfg["dataset_path"]
    if args_cli.online:
        env = StreamEnv(task_cfg, dataset_path, args_cli.device)
        runner = OnlineRunner(env, agent_cfg, log_dir=log_dir, device=args_cli.device)
    else:
        env = DatasetEnv(task_cfg, dataset_path, agent_cfg["num_dataset_envs"], args_cli.device)
        runner = OnPolicyRunner(env, agent_cfg, log_dir=log_dir, device=args_cli.device)
    runner.add_git_repo_to_log(__file__)
    if checkpoint is not None:
        # An online run counts its own iterations
        load_cfg = {**runner.alg.get_default_load_cfg(), "optimizer": False, "iteration": not args_cli.online}
        runner.load(checkpoint, load_cfg=load_cfg, map_location=args_cli.device)
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    with open(os.path.join(log_dir, "params", "agent.json"), "w") as file:
        json.dump(agent_cfg, file, indent=4)
    runner.learn(num_learning_iterations=agent_cfg["max_iterations"], init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
