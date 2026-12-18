# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""HoloBrain hc_tj dataset entries with task-progress targets.

Transforms come from ``config_hc_tj_ro_dataset.build_transforms``, which
adds ``AddNormTaskProgress`` and its keys whenever an entry defines
``count_taskprogress``.
"""

from __future__ import annotations

from config_hc_tj_ro_dataset import (
    _build_datasets,
    _build_processors,
    _dataset,
    build_transforms,
)
from dataset_factory import (
    processor_register,
    train_dataset_register,
    validation_dataset_register,
)

__all__ = ["build_datasets", "build_processors", "build_transforms"]

# Names must not collide with config_hc_tj_ro_dataset: every registered
# builder receives the same dataset_names list.
dataset_config = {
    "dev_test_task_progress": {
        **_dataset(
            "X1_old",
            [
                "/home/hc-em/workspace/workspaces/RoboOrchardLab/projects/holobrain/data/arrow_dataset/grasp_red_snack",
            ],
        ),
        "count_taskprogress": True,
        "pred_interval_dict": {0.5: 3, 0.85: 1, 1.0: 2},
        "task_progress_loss_weight": 0.2,
    },
}


@train_dataset_register()
@validation_dataset_register()
def build_datasets(config, dataset_names, mode, **kwargs):
    """Build the registered hc_tj task-progress dataset.

    Set config["pred_interval_dict"] to map episode-progress bounds to
    future strides. The task progress target still uses the source frame.
    ``config["task_progress_loss_weight"]`` overrides the entry's weight.

    Args:
        config (dict): Experiment config.
        dataset_names (list[str]): Requested names across all registries.
        mode (str): ``"training"`` or ``"validation"``.
        **kwargs: Ignored registry-adapter arguments.
    """
    return _build_datasets(
        config, dataset_names, mode, dataset_config, build_transforms
    )


@processor_register()
def build_processors(config, dataset_names, **kwargs):
    """Build the hc_tj deployment processor when requested by name.

    Args:
        config (dict): Experiment config.
        dataset_names (list[str]): Requested deploy dataset names.
        **kwargs: Ignored registry-adapter arguments.
    """
    return _build_processors(
        config, dataset_names, dataset_config, build_transforms
    )
