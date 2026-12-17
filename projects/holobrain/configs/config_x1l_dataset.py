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

"""HoloBrain dataset configuration for X1L multi-camera RODatasets."""

from __future__ import annotations
from pathlib import Path

import numpy as np
from config_hc_tj_ro_dataset import (
    _build_datasets,
    _build_processors,
    _dataset,
    build_transforms as _base_transforms,
)
from dataset_factory import (
    processor_register,
    train_dataset_register,
    validation_dataset_register,
)

__all__ = ["build_datasets", "build_processors", "build_transforms"]

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "arrow_dataset"

# Dataset names must not collide with config_hc_tj_ro_dataset or
# config_hc_tj_task_progress_dataset: every registered builder receives the
# same dataset_names list, and X1 / X1L datasets are never mixed in one load.
dataset_config = {
    "x1l": _dataset("X1L", [str(_DATA_DIR / "x1l")]),
    "x1l_14dof": _dataset("X1L", [str(_DATA_DIR / "x1l")], has_grippers=False),
    "x1l_20dof": _dataset("X1L_20DOF", [str(_DATA_DIR / "x1l")]),
    "x1l_task_progress": {
        **_dataset("X1L", [str(_DATA_DIR / "x1l")]),
        "count_taskprogress": True,
        "pred_interval_dict": {0.5: 3, 0.85: 1, 1.0: 2},
        "task_progress_loss_weight": 0.2,
    },
}


def build_transforms(config, mode, data_config):
    """Build X1L transforms in ``base_link`` -> head camera coordinates."""
    from robo_orchard_lab.dataset.hc_tj import (
        AddNormTaskProgress,
        ApplyWaistToBaseEgo,
        HcTjBodyKinematics,
    )
    from robo_orchard_lab.dataset.horizon_manipulation.transforms import (
        AddItems,
        CalibrationToExtrinsic,
        GetProjectionMat,
        JointStateNoise,
        MultiArmKinematics,
    )

    transforms = _base_transforms(config, mode, data_config)
    # X1L dynamic extrinsics (base_link -> cam) arrive directly in T_world2cam,
    # so deploy-time static CalibrationToExtrinsic is unnecessary.
    transforms = [
        item
        for item in transforms
        if item.get("type") is not CalibrationToExtrinsic
    ]

    if data_config.get("predict_waist", False):
        num_waist = len(data_config["waist_joint_id"])
        arm_weight = [1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1]
        gripper_weight = [1.0, 2.0, 2.0, 2.0, 0.2, 0.2, 0.2, 0.2]
        waist_weight = [1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1]
        loss_weights = np.asarray(
            [
                [arm_weight] * 7
                + [gripper_weight]
                + [arm_weight] * 7
                + [gripper_weight]
                + [waist_weight] * num_waist
            ],
            dtype=np.float32,
        ).tolist()
        joint_mask = ([True] * 7 + [False]) * 2 + [True] * num_waist
        joint_noise = ([[-0.02, 0.02]] * 7 + [[0.0, 0.0]]) * 2 + [
            [-0.02, 0.02]
        ] * num_waist

        patched = []
        for item in transforms:
            if item.get("type") is AddItems:
                updated = {**item, "joint_mask": joint_mask}
                if mode == "training":
                    updated.update(
                        state_loss_weights=loss_weights,
                        fk_loss_weight=loss_weights,
                    )
                patched.append(updated)
            elif item.get("type") is JointStateNoise:
                patched.append({**item, "noise_range": joint_noise})
            elif item.get("type") is MultiArmKinematics:
                patched.append(
                    {
                        **item,
                        "type": HcTjBodyKinematics,
                        "body_joint_id": data_config["waist_joint_id"],
                        "body_link_keys": data_config["waist_links"],
                    }
                )
            else:
                patched.append(item)
        transforms = patched
    elif data_config.get("fk_joint_names"):
        waist_fk = {
            "type": ApplyWaistToBaseEgo,
            "urdf": data_config["urdf"],
            "waist_joint_id": data_config["waist_joint_id"],
            "torso_link": data_config["waist_torso_link"],
        }
        patched = []
        for item in transforms:
            patched.append(item)
            if item.get("type") is GetProjectionMat:
                patched.append(waist_fk)
        transforms = patched

    if "count_taskprogress" in data_config and mode in (
        "training",
        "validation",
    ):
        keys = ["task_progress", "task_progress_mask"]
        if mode == "training":
            transforms[0]["task_progress_loss_weight"] = config.get(
                "task_progress_loss_weight",
                data_config.get("task_progress_loss_weight", 0.2),
            )
            keys.append("task_progress_loss_weight")
        transforms[-1]["keys"] = transforms[-1]["keys"] + keys
        return [
            {
                "type": AddNormTaskProgress,
                "count_progress": data_config.get("count_taskprogress", False),
            },
            *transforms,
        ]

    return transforms


@train_dataset_register()
@validation_dataset_register()
def build_datasets(config, dataset_names, mode, **kwargs):
    """Build the registered X1L training or validation dataset."""
    return _build_datasets(
        config, dataset_names, mode, dataset_config, build_transforms
    )


@processor_register()
def build_processors(config, dataset_names, **kwargs):
    """Build the X1L deployment processor when requested by name."""
    return _build_processors(
        config, dataset_names, dataset_config, build_transforms
    )
