# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configurations of the provided tasks."""

from . import anymal_d, g1

TASKS = {
    "anymal_d_flat": anymal_d.OFFLINE_CFG,
    "g1_flat": g1.OFFLINE_CFG,
}
"""Runner configuration of each task for offline learning."""

ONLINE_TASKS = {
    "anymal_d_flat": anymal_d.ONLINE_CFG,
}
"""Runner configuration of each task with online learning."""
