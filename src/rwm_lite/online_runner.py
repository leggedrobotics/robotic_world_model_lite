# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runner that hands its policy to a robot during training."""

from __future__ import annotations

import os
import re

import onnx
import torch
from onnx import numpy_helper
from rsl_rl.runners import OnPolicyRunner


class OnlineRunner(OnPolicyRunner):
    """On-policy runner that exports its policy during training, for a robot that runs the latest policy.

    The policy is written as ``policy_<index>.onnx`` to ``policy_export_dir`` when learning starts and after every
    ``policy_export_interval`` learner iterations. The index continues after the highest one in the directory and
    starts at 1, so a controller that loads the file with the highest index always runs the latest policy, also
    after the policy with which it started, e.g. ``policy_0.onnx``.

    Only the first file is exported from the network. The following ones reuse its graph with the current weights,
    as an export takes about as long as a learner iteration.
    """

    _exported_policy: onnx.ModelProto | None = None

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Export the policy before the first and after every learner update."""
        self.export_policy()
        update = self.alg.update

        def update_and_export():
            result = update()
            if self.alg.num_updates % self.cfg["policy_export_interval"] == 0:
                self.export_policy()
            return result

        self.alg.update = update_and_export
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        finally:
            self.alg.update = update

    def export_policy(self) -> None:
        """Write the policy to the export directory under the next index."""
        directory = self.cfg["policy_export_dir"]
        if directory is None:
            return
        os.makedirs(directory, exist_ok=True)
        matches = (re.fullmatch(r"policy_(\d+)\.onnx", name) for name in os.listdir(directory))
        filename = f"policy_{max((int(match[1]) for match in matches if match), default=0) + 1}.onnx"
        model = self.alg.get_policy().as_onnx().to("cpu").eval()
        weights = model.state_dict()
        path = os.path.join(directory, filename)
        if self._exported_policy is None:
            # Export as RSL-RL does, but with the weights in the file itself
            torch.onnx.export(
                model,
                model.get_dummy_inputs(),
                path + ".tmp",
                opset_version=18,
                input_names=model.input_names,
                output_names=model.output_names,
                external_data=False,
            )
            exported = onnx.load(path + ".tmp")
            # The graph is reused only if its constants are the weights of the network
            if all(initializer.name in weights for initializer in exported.graph.initializer):
                self._exported_policy = exported
        else:
            for initializer in self._exported_policy.graph.initializer:
                initializer.CopyFrom(numpy_helper.from_array(weights[initializer.name].numpy(), initializer.name))
            onnx.save(self._exported_policy, path + ".tmp")
        # The file appears under its name only once it is complete
        os.replace(path + ".tmp", path)
