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

"""HoloBrain dataset configuration for hc_tj robots described by profiles.

Each ``dataset_config`` entry is static metadata derived from a robot
profile; building one never reads files. URDF-derived values (joint ids,
limits, root -> reference transform) are resolved by
:func:`resolve_kinematics` only when transforms are built, so registering
every hc_tj config never requires assets of robots that are not used.

One :func:`build_transforms` serves X1 (16/14-DoF, ``zhi_Link``) and X1L
(16-DoF with waist FK, or 20-DoF with predicted waist, ``base_link``); the
entry's ``joint_names``, ``fk_joint_names``, ``predict_waist`` and
``count_taskprogress`` select the variant.
"""

from __future__ import annotations
import copy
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
from hc_tj_mcap_profiles import ARM_JOINT_NAMES, ROBOT_PROFILES

# Importing hc_tj_mcap_profiles puts the repository root on sys.path.
from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    load_arm_joint_limits,
    load_joint_limits,
)

__all__ = [
    "build_datasets",
    "build_processors",
    "build_transforms",
    "hc_tj_dataset_registry",
    "resolve_kinematics",
]

_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "arrow_dataset"

# Per-joint robot-state weights: 1 joint value + 3 position + 4 quaternion.
_ARM_STATE_WEIGHT = [1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.1, 0.1]
_GRIPPER_STATE_WEIGHT = [1.0, 2.0, 2.0, 2.0, 0.2, 0.2, 0.2, 0.2]
_GRIPPER_SCALE_SHIFT = [0.5, 0.5]
_JOINT_NOISE = [-0.02, 0.02]


def _dataset(
    robot_type: str,
    data_paths: list[str],
    has_grippers: bool = True,
    predict_waist: bool = False,
) -> dict:
    """Build one static dataset entry from a robot profile.

    Args:
        robot_type (str): Key of ``ROBOT_PROFILES`` (``X1_old``, ``X1``,
            ``X1L`` ...).
        data_paths (list[str]): RODataset directories or glob patterns.
        has_grippers (bool, optional): Include the two binary hand axes
            (16-DoF). ``False`` keeps the 14 arm joints. Default is ``True``.
        predict_waist (bool, optional): Also predict the profile's waist FK
            joints (X1L 20-DoF). Default is ``False``, which feeds the
            measured waist through ``fk_joint_names`` instead.

    Raises:
        KeyError: If ``robot_type`` is unknown.
        ValueError: If ``predict_waist`` is unsupported by the profile or
            combined with ``has_grippers=False``.
    """
    profile = ROBOT_PROFILES[robot_type]
    if predict_waist and not has_grippers:
        raise ValueError("predict_waist requires has_grippers=True")
    return {
        "robot_type": robot_type,
        "data_paths": data_paths,
        "urdf": str(profile.urdf),
        "reference_frame": profile.reference_frame,
        "cam_names": [camera.column for camera in profile.cameras],
        "joint_names": (
            profile.model_joint_names(predict_waist)
            if has_grippers
            else ARM_JOINT_NAMES
        ),
        "fk_joint_names": profile.fk_joint_names(predict_waist),
        "waist_joints": list(profile.waist_fk_joints),
        "waist_links": list(profile.waist_links),
        "waist_torso_link": profile.waist_torso_link,
        "predict_waist": predict_waist,
        "has_grippers": has_grippers,
        "finger_keys": (
            [list(links) for links in profile.finger_links]
            if has_grippers
            else [[], []]
        ),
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


def resolve_kinematics(data_config: dict) -> dict:
    """Resolve URDF-derived parameters of one dataset entry.

    Args:
        data_config (dict): Entry produced by ``_dataset``.

    Returns:
        dict: ``arm_joint_id`` (right, left URDF parameter indices),
        ``waist_joint_id``, ``joint_scale_shift`` in ``joint_names`` order
        (binary hands use ``[0.5, 0.5]``), and ``T_base2world``, the URDF
        root -> ``reference_frame`` matrix (historical name; identity on
        X1L, whose reference frame is the ``base_link`` root).

    Raises:
        FileNotFoundError: If the entry's URDF does not exist.
    """
    arm, waist, arm_joint_id, waist_joint_id, root_to_ref = _urdf_kinematics(
        data_config["urdf"],
        data_config["reference_frame"],
        tuple(data_config["waist_joints"]),
    )
    if data_config["has_grippers"]:
        scale_shift = (
            arm[:7] + [_GRIPPER_SCALE_SHIFT] + arm[7:] + [_GRIPPER_SCALE_SHIFT]
        )
    else:
        scale_shift = list(arm)
    if data_config["predict_waist"]:
        scale_shift += waist
    return copy.deepcopy(
        {
            "arm_joint_id": arm_joint_id,
            "waist_joint_id": waist_joint_id,
            "joint_scale_shift": scale_shift,
            "T_base2world": root_to_ref,
        }
    )


def build_transforms(config, mode, data_config):
    """Build hc_tj transforms in the profile's robot reference frame.

    Args:
        config (dict): Experiment config (``hist_steps``, ``pred_steps``,
            optional ``dst_wh``, ``patch_size``,
            ``task_progress_loss_weight``).
        mode (str): ``"training"``, ``"validation"`` or ``"deploy"``.
        data_config (dict): Dataset entry produced by ``_dataset``.

    Returns:
        list[dict]: Lazily built transform configs.
    """
    import numpy as np

    from robo_orchard_lab.dataset.hc_tj import (
        AddNormTaskProgress,
        ApplyWaistToBaseEgo,
        HcTjBodyKinematics,
    )
    from robo_orchard_lab.dataset.horizon_manipulation.transforms import (
        AddItems,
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

    if mode not in ("training", "validation", "deploy"):
        raise ValueError(f"Unsupported hc_tj dataset mode: {mode}")
    kinematics_params = resolve_kinematics(data_config)
    kinds = _joint_kinds(data_config)
    state_weights = [
        _GRIPPER_STATE_WEIGHT if kind == "gripper" else _ARM_STATE_WEIGHT
        for kind in kinds
    ]
    if data_config["has_grippers"]:
        # Historical 16/20-DoF weights carry a leading singleton axis.
        state_weights = [state_weights]
    # Keep the historical float32-rounded weight values.
    state_weights = np.asarray(state_weights, dtype=np.float32).tolist()
    add_items = {
        "type": AddItems,
        "T_base2world": kinematics_params["T_base2world"],
        "joint_mask": [kind != "gripper" for kind in kinds],
        "joint_scale_shift": kinematics_params["joint_scale_shift"],
    }
    if mode == "training":
        add_items.update(
            state_loss_weights=copy.deepcopy(state_weights),
            fk_loss_weight=copy.deepcopy(state_weights),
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
    # T_base2ego = head T_world2cam @ T_base2world; robot states live in the
    # head camera frame ("ego").
    geometry = [
        {"type": MoveEgoToCam, "cam_idx": "head"},
        {"type": GetProjectionMat, "target_coordinate": "ego"},
    ]
    if data_config["fk_joint_names"]:
        geometry.append(
            {
                "type": ApplyWaistToBaseEgo,
                "urdf": data_config["urdf"],
                "waist_joint_id": kinematics_params["waist_joint_id"],
                "torso_link": data_config["waist_torso_link"],
            }
        )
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
    kinematics = {
        "type": MultiArmKinematics,
        "urdf": data_config["urdf"],
        "arm_joint_id": kinematics_params["arm_joint_id"],
        "arm_link_keys": [
            [f"Link{i}_{side}" for i in range(1, 8)] for side in "RL"
        ],
        "finger_keys": data_config["finger_keys"],
    }
    if data_config["predict_waist"]:
        kinematics.update(
            type=HcTjBodyKinematics,
            body_joint_id=kinematics_params["waist_joint_id"],
            body_link_keys=data_config["waist_links"],
        )

    selected_keys = [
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
        transforms = [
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
            *geometry,
            {
                "type": JointStateNoise,
                "noise_range": [
                    [0.0, 0.0] if kind == "gripper" else _JOINT_NOISE
                    for kind in kinds
                ],
                "add_to_pred": True,
            },
            convert_dtype,
            kinematics,
        ]
        selected_keys += [
            "pred_robot_state",
            "pred_mask",
            "fk_loss_weight",
            "state_loss_weights",
        ]
    elif mode == "validation":
        transforms = [
            add_items,
            state_sampling,
            resize,
            to_tensor,
            *geometry,
            convert_dtype,
            kinematics,
        ]
        selected_keys += ["pred_robot_state", "pred_mask"]
    else:
        transforms = [
            add_items,
            state_sampling,
            resize,
            to_tensor,
            *geometry,
            convert_dtype,
            kinematics,
        ]
        selected_keys += ["remaining_actions", "delay_horizon"]

    if "count_taskprogress" in data_config and mode != "deploy":
        selected_keys += ["task_progress", "task_progress_mask"]
        if mode == "training":
            add_items["task_progress_loss_weight"] = config.get(
                "task_progress_loss_weight",
                data_config.get("task_progress_loss_weight", 0.2),
            )
            selected_keys.append("task_progress_loss_weight")
        transforms.insert(
            0,
            {
                "type": AddNormTaskProgress,
                "count_progress": data_config["count_taskprogress"],
            },
        )
    transforms.append({"type": ItemSelection, "keys": selected_keys})
    if mode == "deploy":
        transforms.append({"type": UnsqueezeBatch})
    return transforms


def hc_tj_dataset_registry() -> dict[str, dict]:
    """Return every hc_tj dataset entry from all hc_tj config modules."""
    import config_hc_tj_task_progress_dataset as progress_config
    import config_x1l_dataset as x1l_config

    return {
        **dataset_config,
        **progress_config.dataset_config,
        **x1l_config.dataset_config,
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


def _joint_kinds(data_config: dict) -> list[str]:
    """Classify each model joint as ``arm``, ``gripper`` or ``waist``."""
    if data_config["has_grippers"]:
        kinds = (["arm"] * 7 + ["gripper"]) * 2
    else:
        kinds = ["arm"] * len(ARM_JOINT_NAMES)
    if data_config["predict_waist"]:
        kinds += ["waist"] * len(data_config["waist_joints"])
    if len(kinds) != len(data_config["joint_names"]):
        raise ValueError(
            f"joint layout {kinds} does not match {data_config['joint_names']}"
        )
    return kinds


@lru_cache
def _urdf_kinematics(
    urdf: str, reference_frame: str, waist_joints: tuple[str, ...]
) -> tuple[list, list, list, list, list]:
    """Read arm/waist limits, FK joint ids, and root -> reference once."""
    import pytorch_kinematics as pk
    import torch

    urdf_path = Path(urdf)
    lower, upper = load_arm_joint_limits(urdf_path)
    arm_scale_shift = [
        [float(hi - lo) / 2, float(hi + lo) / 2]
        for lo, hi in zip(lower, upper, strict=True)
    ]
    waist_scale_shift: list[list[float]] = []
    if waist_joints:
        w_lower, w_upper = load_joint_limits(urdf_path, waist_joints)
        waist_scale_shift = [
            [float(hi - lo) / 2, float(hi + lo) / 2]
            for lo, hi in zip(w_lower, w_upper, strict=True)
        ]
    chain = pk.build_chain_from_urdf(urdf_path.read_bytes())
    names = chain.get_joint_parameter_names()
    arm_joint_id = [
        [names.index(name) for name in ARM_JOINT_NAMES[:7]],
        [names.index(name) for name in ARM_JOINT_NAMES[7:]],
    ]
    waist_joint_id = [names.index(name) for name in waist_joints]
    # pytorch_kinematics returns reference -> root (identity for the root
    # itself); the historical T_base2world field needs root -> reference.
    zero = torch.zeros((1, len(names)), dtype=torch.float32)
    ref_to_root_mat = chain.forward_kinematics(zero)[
        reference_frame
    ].get_matrix()[0]
    root_to_ref = torch.linalg.inv(ref_to_root_mat).tolist()
    return (
        arm_scale_shift,
        waist_scale_shift,
        arm_joint_id,
        waist_joint_id,
        root_to_ref,
    )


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
            fk_joint_names=data_config["fk_joint_names"],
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
        config (dict): Experiment config (``with_depth`` ...).
        dataset_names (list[str]): Requested deploy dataset names.
        **kwargs: Ignored registry-adapter arguments.
    """
    return _build_processors(
        config, dataset_names, dataset_config, build_transforms
    )
