# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay a recorded dataset as a recording in progress, to run online learning without a robot."""

import argparse
import os
import re
import time

from rwm_lite.config import ONLINE_TASKS, TASKS


def main():
    """Append the rows of the dataset of a task at the control rate to the directory that online learning follows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default="anymal_d_flat", choices=list(ONLINE_TASKS))
    parser.add_argument("--dataset", type=str, default=None, help="Recorded CSV file. Default: that of the task.")
    parser.add_argument("--directory", type=str, default=None, help="Directory written to. Default: that of the task.")
    parser.add_argument("--rate", type=float, default=None, help="Rows per second. Default: the control rate.")
    parser.add_argument("--repeat", type=int, default=1, help="Number of times the dataset is replayed.")
    parser.add_argument("--rows_per_file", type=int, default=10000, help="Rows after which the next file starts.")
    args_cli = parser.parse_args()

    dataset = args_cli.dataset or TASKS[args_cli.task].dataset_path
    directory = args_cli.directory or ONLINE_TASKS[args_cli.task].dataset_path
    period = 1.0 / args_cli.rate if args_cli.rate else ONLINE_TASKS[args_cli.task].algorithm.task_cfg.step_dt
    with open(dataset) as file:
        rows = file.readlines()

    # Continue after the files that the directory already holds
    os.makedirs(directory, exist_ok=True)
    indices = [int(match[1]) for name in os.listdir(directory) if (match := re.fullmatch(r".*_(\d+)\.csv", name))]
    file_index = max(indices, default=-1) + 1
    start = time.monotonic()
    for count in range(args_cli.repeat * len(rows)):
        if count and count % args_cli.rows_per_file == 0:
            file_index += 1
        with open(os.path.join(directory, f"state_action_data_{file_index}.csv"), "a") as file:
            file.write(rows[count % len(rows)])
        time.sleep(max(0.0, start + (count + 1) * period - time.monotonic()))


if __name__ == "__main__":
    main()
