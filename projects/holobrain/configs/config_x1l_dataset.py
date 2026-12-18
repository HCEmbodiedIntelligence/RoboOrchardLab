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

"""HoloBrain dataset entries for X1L multi-camera RODatasets.

X1L uses three cameras and ``base_link`` coordinates. ``x1l`` predicts the
16 arm-and-hand axes and applies the measured waist through
``ApplyWaistToBaseEgo``; ``x1l_20dof`` also predicts the 4 waist joints with
``HcTjBodyKinematics``. Transforms come from the shared
``config_hc_tj_ro_dataset.build_transforms``.
"""

from __future__ import annotations
from pathlib import Path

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

_X1L_DATA = [
    str(Path(__file__).resolve().parents[1] / "data" / "arrow_dataset" / "x1l")
]

# Dataset names must not collide with config_hc_tj_ro_dataset or
# config_hc_tj_task_progress_dataset: every registered builder receives the
# same dataset_names list, and X1 / X1L datasets are never mixed in one load.
dataset_config = {
    "x1l": _dataset("X1L", _X1L_DATA),
    "x1l_14dof": _dataset("X1L", _X1L_DATA, has_grippers=False),
    "x1l_20dof": _dataset("X1L", _X1L_DATA, predict_waist=True),
    "x1l_task_progress": {
        **_dataset("X1L", _X1L_DATA),
        "count_taskprogress": True,
        "pred_interval_dict": {0.5: 3, 0.85: 1, 1.0: 2},
        "task_progress_loss_weight": 0.2,
    },
}


@train_dataset_register()
@validation_dataset_register()
def build_datasets(config, dataset_names, mode, **kwargs):
    """Build the registered X1L training or validation dataset.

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
    """Build the X1L deployment processor when requested by name.

    Args:
        config (dict): Experiment config.
        dataset_names (list[str]): Requested deploy dataset names.
        **kwargs: Ignored registry-adapter arguments.
    """
    return _build_processors(
        config, dataset_names, dataset_config, build_transforms
    )
