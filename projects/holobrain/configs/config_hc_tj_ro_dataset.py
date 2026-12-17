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

"""HoloBrain dataset configuration for hc_tj robots described by profiles."""

from __future__ import annotations
import logging
import uuid
from functools import lru_cache
from glob import glob
from pathlib import Path

from dataset_factory import (
    processor_register,
    train_dataset_register,
    validation_dataset_register,
)
from hc_tj_mcap_profiles import (
    ARM_JOINT_NAMES,
    CONFIG_ROBOT_PROFILES,
    HOLOBRAIN_JOINT_NAMES,
)

# Importing hc_tj_mcap_profiles puts the repository root on sys.path.
from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    load_arm_joint_limits,
    load_joint_limits,
)

__all__ = ["build_datasets", "build_processors", "build_transforms"]

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "arrow_dataset"


@lru_cache
def _robot_kinematics(robot_type: str):
    """Return arm/waist scale/shift, FK joint ids, and root -> reference."""
    import pytorch_kinematics as pk
    import torch

    profile = CONFIG_ROBOT_PROFILES[robot_type]
    lower, upper = load_arm_joint_limits(profile.urdf)
    scale_shift = [
        [float(hi - lo) / 2, float(hi + lo) / 2]
        for lo, hi in zip(lower, upper, strict=True)
    ]
    waist_scale_shift: list[list[float]] = []
    if profile.waist_joints:
        w_lower, w_upper = load_joint_limits(
            profile.urdf, profile.waist_joints
        )
        waist_scale_shift = [
            [float(hi - lo) / 2, float(hi + lo) / 2]
            for lo, hi in zip(w_lower, w_upper, strict=True)
        ]
    chain = pk.build_chain_from_urdf(profile.urdf.read_bytes())
    names = chain.get_joint_parameter_names()
    arm_joint_id = [
        [names.index(name) for name in ARM_JOINT_NAMES[:7]],
        [names.index(name) for name in ARM_JOINT_NAMES[7:]],
    ]
    waist_joint_id = [names.index(name) for name in profile.waist_joints]
    if profile.reference_frame == chain._root.name:
        root_to_ref = torch.eye(4, dtype=torch.float32).tolist()
    else:
        zero = torch.zeros((1, len(names)), dtype=torch.float32)
        # pytorch_kinematics returns reference -> root. The historical
        # T_base2world field needs root -> reference.
        ref_to_root_mat = chain.forward_kinematics(zero)[
            profile.reference_frame
        ].get_matrix()[0]
        root_to_ref = torch.linalg.inv(ref_to_root_mat).tolist()
    return (
        scale_shift,
        waist_scale_shift,
        arm_joint_id,
        waist_joint_id,
        root_to_ref,
    )


def _dataset(
    robot_type: str,
    data_paths: list[str],
    has_grippers: bool = True,
):
    """Build one dataset entry whose robot parameters come from a profile."""
    profile = CONFIG_ROBOT_PROFILES[robot_type]
    predict_waist = profile.predict_waist
    if predict_waist and not has_grippers:
        raise ValueError("predict_waist requires has_grippers=True")
    if predict_waist and not profile.waist_joints:
        raise ValueError(f"Profile {robot_type} defines no waist_joints")
    (
        scale_shift,
        waist_scale_shift,
        arm_joint_id,
        waist_joint_id,
        root_to_ref,
    ) = _robot_kinematics(robot_type)
    gripper = [[0.5, 0.5]]
    fk_joint_names = profile.unpredicted_fk_joints
    if predict_waist:
        joint_names = profile.model_joint_names
        joint_scale_shift = (
            scale_shift[:7]
            + gripper
            + scale_shift[7:]
            + gripper
            + waist_scale_shift
        )
    elif has_grippers:
        joint_names = HOLOBRAIN_JOINT_NAMES
        joint_scale_shift = (
            scale_shift[:7] + gripper + scale_shift[7:] + gripper
        )
    else:
        joint_names = ARM_JOINT_NAMES
        joint_scale_shift = scale_shift
    return {
        "robot_type": robot_type,
        "data_paths": data_paths,
        "urdf": str(profile.urdf),
        "reference_frame": profile.reference_frame,
        "cam_names": [camera.column for camera in profile.cameras],
        "joint_names": joint_names,
        "fk_joint_names": fk_joint_names,
        "arm_joint_id": arm_joint_id,
        "waist_joint_id": waist_joint_id,
        "waist_links": list(profile.waist_links),
        "waist_torso_link": profile.waist_torso_link,
        "predict_waist": predict_waist,
        "finger_keys": (
            [list(links) for links in profile.finger_links]
            if has_grippers
            else [[], []]
        ),
        "has_grippers": has_grippers,
        "joint_scale_shift": joint_scale_shift,
        "T_base2world": root_to_ref,
    }


dataset_config = {
    "hc_tj": _dataset("X1_old", [str(_DATA_DIR / "grasp_red_snack")]),
    "hc_tj_1020_test": _dataset(
        "X1_old", ["/mnt/data/hq_workspace/holobrain/data/hc_tj_261020_test"]
    ),
    "hc_tj_14dof": _dataset(
        "X1_old", [str(_DATA_DIR / "hc_tj")], has_grippers=False
    ),
    "dev_test": {
        **_dataset("X1_old", [str(_DATA_DIR / "grasp_red_snack")]),
        "pred_interval_dict": {0.5: 3, 0.85: 1, 1.0: 2},
    },
}


def _expand_ro_data_paths(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        for matched in glob(pattern):
            path = Path(matched)
            if (path / "state.json").exists():
                paths.append(str(path))
            else:
                paths.extend(
                    str(state.parent)
                    for state in sorted(path.rglob("state.json"))
                    if state.is_file()
                )
    return sorted(set(paths))


def _select_episodes(dataset, episode_indices: list[int]):
    """Return a frame subset containing complete selected episodes."""
    from torch.utils.data import Subset

    selected_frames: list[int] = []
    seen: set[int] = set()
    for episode_index in episode_indices:
        if isinstance(episode_index, bool) or not isinstance(
            episode_index, int
        ):
            raise TypeError("validation_episode_indices must contain integers")
        if episode_index in seen:
            raise ValueError(
                f"Duplicate validation episode index: {episode_index}"
            )
        if episode_index < 0 or episode_index >= dataset.num_episode:
            raise ValueError(
                f"Validation episode index {episode_index} is outside "
                f"[0, {dataset.num_episode})"
            )
        seen.add(episode_index)
        start, stop = dataset.get_episode_range(episode_index)
        selected_frames.extend(range(start, stop))
    if not selected_frames:
        raise ValueError("validation_episode_indices must not be empty")
    return Subset(dataset, selected_frames)


def build_transforms(config, mode, data_config):
    """Build hc_tj transforms in the profile's robot reference frame."""
    import numpy as np

    from robo_orchard_lab.dataset.horizon_manipulation.transforms import (
        AddItems,
        CalibrationToExtrinsic,
        ConvertDataType,
        ExtrinsicNoise,
        GetProjectionMat,
        ItemSelection,
        JointStateNoise,
        MoveEgoToCam,
        MultiArmKinematics,
        RandomCropPaddingResize,
        Resize,
        SimpleStateSampling,
        ToTensor,
        UnsqueezeBatch,
    )

    # NOTE:1维关节值 + 3维位置 + 4维四元数
    arm_state_weight = [1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1]
    gripper_state_weight = [1.0, 2.0, 2.0, 2.0, 0.2, 0.2, 0.2, 0.2]
    if data_config["has_grippers"]:
        loss_weights = np.asarray(
            [
                [arm_state_weight] * 7
                + [gripper_state_weight]
                + [arm_state_weight] * 7
                + [gripper_state_weight]
            ],
            dtype=np.float32,
        )
        joint_mask = ([True] * 7 + [False]) * 2
        joint_noise_range = ([[-0.02, 0.02]] * 7 + [[0.0, 0.0]]) * 2
    else:
        loss_weights = np.asarray([arm_state_weight] * 14, dtype=np.float32)
        joint_mask = [True] * 14
        joint_noise_range = [[-0.02, 0.02]] * 14
    add_items = {
        "type": AddItems,
        "T_base2world": data_config["T_base2world"],
        "joint_mask": joint_mask,
        "joint_scale_shift": data_config["joint_scale_shift"],
    }
    if mode == "training":
        add_items.update(
            state_loss_weights=loss_weights.tolist(),
            fk_loss_weight=loss_weights.tolist(),
        )

    state_sampling = {
        "type": SimpleStateSampling,
        "hist_steps": config["hist_steps"],
        "pred_steps": config["pred_steps"],
        "use_master_gripper": True,
        "use_master_joint": True,
    }
    patch_size = config.get("patch_size", 1)
    destination_wh = tuple(
        max(patch_size, size // patch_size * patch_size)
        for size in config.get("dst_wh", (392, 252))
    )
    resize = {"type": Resize, "dst_wh": destination_wh}
    to_tensor = {"type": ToTensor}
    move_ego_to_cam = {"type": MoveEgoToCam, "cam_idx": "head"}
    projection = {"type": GetProjectionMat, "target_coordinate": "ego"}
    convert_dtype = {
        "type": ConvertDataType,
        "convert_map": {
            "imgs": "float32",
            "depths": "float32",
            "image_wh": "float32",
            "projection_mat": "float32",
            "embodiedment_mat": "float32",
        },
    }
    kinematics_config = {
        "urdf": data_config["urdf"],
        "arm_joint_id": data_config["arm_joint_id"],
        "arm_link_keys": [
            [f"Link{i}_{side}" for i in range(1, 8)] for side in "RL"
        ],
        "finger_keys": data_config["finger_keys"],
    }
    kinematics = {"type": MultiArmKinematics, **kinematics_config}

    common_keys = [
        "imgs",
        "depths",
        "image_wh",
        "projection_mat",
        "embodiedment_mat",
        "hist_robot_state",
        "joint_scale_shift",
        "kinematics",
        "text",
        "uuid",
        "joint_mask",
    ]
    if mode == "training":
        return [
            add_items,
            state_sampling,
            {
                "type": RandomCropPaddingResize,
                "range_w": (-30, 30),
                "range_h": (-20, 30),
                "range_scale": None,
            },
            resize,
            to_tensor,
            {
                "type": ExtrinsicNoise,
                "noise_range": (0.04, 0.04, 0.04, 0.015, 0.015, 0.015),
            },
            move_ego_to_cam,
            projection,
            {
                "type": JointStateNoise,
                "noise_range": joint_noise_range,
                "add_to_pred": True,
            },
            convert_dtype,
            kinematics,
            {
                "type": ItemSelection,
                "keys": common_keys
                + [
                    "pred_robot_state",
                    "pred_mask",
                    "fk_loss_weight",
                    "state_loss_weights",
                ],
            },
        ]
    if mode == "validation":
        return [
            add_items,
            state_sampling,
            resize,
            to_tensor,
            move_ego_to_cam,
            projection,
            convert_dtype,
            kinematics,
            {
                "type": ItemSelection,
                "keys": common_keys + ["pred_robot_state", "pred_mask"],
            },
        ]
    if mode == "deploy":
        return [
            add_items,
            state_sampling,
            resize,
            to_tensor,
            {
                "type": CalibrationToExtrinsic,
                "calibration": None,
                "cam_names": data_config["cam_names"],
                **kinematics_config,
            },
            move_ego_to_cam,
            projection,
            convert_dtype,
            kinematics,
            {
                "type": ItemSelection,
                "keys": common_keys + ["remaining_actions", "delay_horizon"],
            },
            {"type": UnsqueezeBatch},
        ]
    raise ValueError(f"Unsupported hc_tj dataset mode: {mode}")


def _build_datasets(config, dataset_names, mode, registry, transforms_fn):
    """Build HcTjRODataset for each requested entry of ``registry``."""
    from robo_orchard_lab.dataset.hc_tj import HcTjRODataset
    from robo_orchard_lab.utils.build import build
    from robo_orchard_lab.utils.misc import as_sequence

    datasets = []
    for dataset_name, data_config in registry.items():
        if dataset_name not in dataset_names:
            continue
        paths = _expand_ro_data_paths(data_config["data_paths"])
        if not paths:
            raise FileNotFoundError(
                f"hc_tj RODataset was not found. Check "
                f"{data_config['data_paths']} and run "
                "scripts/convert_hc_tj_mcap.py first."
            )
        transforms = transforms_fn(config, mode, data_config)
        dataset = HcTjRODataset(
            paths=paths,
            hist_steps=config["hist_steps"],
            pred_steps=config["pred_steps"],
            depth_scale=data_config.get("base_depth_scale", 1000),
            drop_incomplete_chunks=config.get("drop_incomplete_chunks", False),
            pred_interval_dict=data_config.get(
                "pred_interval_dict", config.get("pred_interval_dict")
            ),
            joint_names=data_config["joint_names"],
            cam_names=data_config["cam_names"],
            reference_frame=data_config["reference_frame"],
            fk_joint_names=data_config.get("fk_joint_names", ()),
            transforms=[build(item) for item in as_sequence(transforms)],
        )
        logging.info(
            f"\033[32m Loaded {dataset_name} with {len(dataset)} samples, "
            f"{dataset.num_episode} episodes, "
            f"dataset duration {dataset.duration:.2f} hours\033[0m"
        )
        if (
            mode == "validation"
            and (episode_indices := config.get("validation_episode_indices"))
            is not None
        ):
            dataset = _select_episodes(dataset, episode_indices)
        dataset.flag = int(
            uuid.uuid5(uuid.NAMESPACE_DNS, dataset_name).hex[:4], 16
        )
        datasets.append(dataset)
    return datasets


def _build_processors(config, dataset_names, registry, transforms_fn):
    """Build a deployment HoloBrainProcessor per requested entry."""
    from robo_orchard_lab.models.holobrain import (
        HoloBrainProcessor,
        HoloBrainProcessorCfg,
    )

    return {
        dataset_name: HoloBrainProcessor(
            HoloBrainProcessorCfg(
                load_image=True,
                load_depth=config["with_depth"],
                valid_action_step=None,
                cam_names=data_config["cam_names"],
                transforms=transforms_fn(config, "deploy", data_config),
            )
        )
        for dataset_name, data_config in registry.items()
        if dataset_name in dataset_names
    }


@train_dataset_register()
@validation_dataset_register()
def build_datasets(config, dataset_names, mode, **kwargs):
    """Build the registered hc_tj training or validation dataset.

    Set config["drop_incomplete_chunks"] to True to exclude sample anchors
    without a full future chunk. By default, episode tails are padded.
    Set config["pred_interval_dict"] to map exclusive episode-progress
    bounds to future strides, for example {0.1: 3, 0.3: 2}.
    """
    return _build_datasets(
        config, dataset_names, mode, dataset_config, build_transforms
    )


@processor_register()
def build_processors(config, dataset_names, **kwargs):
    """Build the hc_tj deployment processor when requested by name."""
    return _build_processors(
        config, dataset_names, dataset_config, build_transforms
    )
