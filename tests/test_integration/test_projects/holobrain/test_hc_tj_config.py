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

from __future__ import annotations
import sys
from pathlib import Path

import pytest

CONFIG_DIR = Path(__file__).resolve().parents[4] / "projects/holobrain/configs"
sys.path.insert(0, str(CONFIG_DIR))

from config_hc_tj_ro_dataset import (  # noqa: E402
    _dataset,
    _select_episodes,
    build_transforms,
    dataset_config,
    hc_tj_dataset_registry,
    resolve_kinematics,
)
from config_hc_tj_task_progress_dataset import (  # noqa: E402
    build_transforms as build_task_progress_transforms,
    dataset_config as task_progress_dataset_config,
)
from config_holobrain_qwen_hc_tj import (  # noqa: E402
    config as model_config,
)
from config_x1l_dataset import (  # noqa: E402
    build_transforms as build_x1l_transforms,
    dataset_config as x1l_dataset_config,
)


class _Dataset:
    ranges = [(0, 2), (2, 5), (5, 6)]

    @property
    def num_episode(self):
        return len(self.ranges)

    def get_episode_range(self, episode_index):
        return self.ranges[episode_index]

    def __len__(self):
        return self.ranges[-1][1]

    def __getitem__(self, index):
        return index


def test_select_episodes_keeps_complete_requested_ranges():
    subset = _select_episodes(_Dataset(), [1, 2])

    assert subset.indices == [2, 3, 4, 5]
    assert list(subset) == [2, 3, 4, 5]


@pytest.mark.parametrize("episode_indices", [[], [1, 1], [-1], [3]])
def test_select_episodes_rejects_invalid_indices(episode_indices):
    with pytest.raises(ValueError):
        _select_episodes(_Dataset(), episode_indices)


@pytest.mark.parametrize("episode_indices", [[True], [1.0], ["1"]])
def test_select_episodes_rejects_non_integer_indices(episode_indices):
    with pytest.raises(TypeError):
        _select_episodes(_Dataset(), episode_indices)


def test_hc_tj_transforms_use_per_arm_gripper_layout():
    data_config = dataset_config["hc_tj"]
    resolved = resolve_kinematics(data_config)
    transforms = build_transforms(
        {"hist_steps": 1, "pred_steps": 2, "patch_size": 1},
        "training",
        data_config,
    )
    by_type = {
        item["type"].__name__: item
        for item in transforms
        if isinstance(item, dict) and "type" in item
    }

    assert data_config["robot_type"] == "X1_old"
    assert len(resolved["joint_scale_shift"]) == 16
    assert resolved["joint_scale_shift"][7] == [0.5, 0.5]
    assert resolved["joint_scale_shift"][15] == [0.5, 0.5]
    assert by_type["AddItems"]["joint_mask"] == ([True] * 7 + [False]) * 2
    assert by_type["MultiArmKinematics"]["finger_keys"] == [
        ["R_ban_Link"],
        ["L_ban_Link"],
    ]
    assert len(by_type["JointStateNoise"]["noise_range"]) == 16
    assert by_type["JointStateNoise"]["noise_range"][7] == [0.0, 0.0]
    assert by_type["JointStateNoise"]["noise_range"][15] == [0.0, 0.0]


def test_hc_tj_config_uses_fixed_16_axis_dataset():
    data_config = dataset_config["hc_tj"]
    assert data_config["data_paths"] == [
        str(CONFIG_DIR.parent / "data" / "arrow_dataset" / "grasp_red_snack")
    ]


def test_hc_tj_14dof_transforms_exclude_grippers():
    data_config = dataset_config["hc_tj_14dof"]
    resolved = {**data_config, **resolve_kinematics(data_config)}
    transforms = build_transforms(
        {"hist_steps": 1, "pred_steps": 2, "patch_size": 1},
        "training",
        data_config,
    )
    by_type = {item["type"].__name__: item for item in transforms}

    assert data_config["robot_type"] == "X1_old"
    assert len(resolved["joint_names"]) == 14
    assert len(resolved["joint_scale_shift"]) == 14
    assert by_type["AddItems"]["joint_mask"] == [True] * 14
    assert by_type["MultiArmKinematics"]["finger_keys"] == [[], []]
    assert by_type["JointStateNoise"]["noise_range"] == [[-0.02, 0.02]] * 14


def test_dataset_entry_loads_x1l_profile_parameters():
    import numpy as np

    entry = x1l_dataset_config["x1l"]
    resolved = {**entry, **resolve_kinematics(entry)}
    train_transforms = build_x1l_transforms(
        {"hist_steps": 1, "pred_steps": 2}, "training", entry
    )
    deploy_transforms = build_x1l_transforms(
        {"hist_steps": 1, "pred_steps": 2}, "deploy", entry
    )
    train_by_type = {item["type"].__name__: item for item in train_transforms}
    deploy_by_type = {
        item["type"].__name__: item for item in deploy_transforms
    }

    assert resolved["urdf"].endswith("x1l/urdf/x1l.urdf")
    assert resolved["reference_frame"] == "base_link"
    assert resolved["cam_names"] == ["head", "left_wrist", "right_wrist"]
    assert len(resolved["joint_names"]) == 16
    assert resolved["fk_joint_names"] == (
        "JGJ_Joint",
        "QGJ_Joint",
        "YGJ_Joint",
        "QG_Joint",
    )
    np.testing.assert_allclose(resolved["T_base2world"], np.eye(4))
    assert resolved["arm_joint_id"] == [
        list(range(41, 48)),
        list(range(18, 25)),
    ]
    assert resolved["waist_joint_id"] == [12, 13, 14, 15]
    assert resolved["finger_keys"] == [["TCP_Link_R"], ["TCP_Link_L"]]
    assert "ApplyWaistToBaseEgo" in train_by_type
    assert "ApplyWaistToBaseEgo" in deploy_by_type
    assert "MultiArmKinematics" in train_by_type
    assert "CalibrationToExtrinsic" not in deploy_by_type


def test_dataset_entry_rejects_unknown_robot_type():
    with pytest.raises(KeyError):
        _dataset("unknown", [])


def test_task_progress_dataset_config_uses_x1_old_profile():
    entry = task_progress_dataset_config["dev_test_task_progress"]
    train_transforms = build_task_progress_transforms(
        {"hist_steps": 1, "pred_steps": 2, "task_progress_loss_weight": 0.5},
        "training",
        entry,
    )
    by_type = {item["type"].__name__: item for item in train_transforms}

    assert entry["robot_type"] == "X1_old"
    assert train_transforms[0]["type"].__name__ == "AddNormTaskProgress"
    assert train_transforms[0]["count_progress"] is True
    assert by_type["AddItems"]["task_progress_loss_weight"] == 0.5
    assert "task_progress" in by_type["ItemSelection"]["keys"]
    assert "task_progress_mask" in by_type["ItemSelection"]["keys"]
    assert "task_progress_loss_weight" in by_type["ItemSelection"]["keys"]


def test_hc_tj_model_config_enables_rtc_for_async_deployment():
    plugin = model_config["async_inference_plugin"]
    if isinstance(plugin, tuple) and len(plugin) == 1:
        plugin = plugin[0]

    assert plugin == {
        "type": (
            "robo_orchard_lab.models.rtc_plugin.rtc_plugin:RTCInferencePlugin"
        ),
        "max_horizon": 32,
    }


def test_hc_tj_dataset_names_do_not_collide_across_registered_configs():
    # Every registered builder gets the same dataset_names list, so a shared
    # name would mix incompatible robot or target configurations.
    registries = (
        set(dataset_config),
        set(task_progress_dataset_config),
        set(x1l_dataset_config),
    )
    assert sum(len(names) for names in registries) == len(
        set().union(*registries)
    )


def test_x1l_16dof_and_20dof_base_link_kinematics_match_exact_urdf_fk():
    import numpy as np
    import torch

    from robo_orchard_lab.models.holobrain.utils import recompute
    from robo_orchard_lab.utils.build import build

    entry_16 = x1l_dataset_config["x1l"]
    entry_20 = x1l_dataset_config["x1l_20dof"]
    assert len(entry_20["joint_names"]) == 20
    assert entry_20["fk_joint_names"] == ()

    val_16 = [
        build(item)
        for item in build_x1l_transforms(
            {"hist_steps": 1, "pred_steps": 2, "dst_wh": (64, 48)},
            "validation",
            entry_16,
        )
    ]
    val_20 = [
        build(item)
        for item in build_x1l_transforms(
            {"hist_steps": 1, "pred_steps": 2, "dst_wh": (64, 48)},
            "validation",
            entry_20,
        )
    ]

    arm_r = np.array(
        [-1.40, -0.66, 1.42, -1.72, -0.53, 0.08, 0.13], dtype=np.float64
    )
    arm_l = np.array(
        [1.54, -0.46, -1.47, -1.65, 0.48, 0.34, -0.10], dtype=np.float64
    )
    waist = np.array([-0.45, 0.89, -0.45, 0.01], dtype=np.float64)
    q16 = np.r_[arm_r, 1.0, arm_l, 0.0]
    q20 = np.r_[q16, waist]

    # Arbitrary dynamic camera extrinsics relative to base_link.
    base_to_head = np.eye(4, dtype=np.float64)
    base_to_head[:3, 3] = [-0.12, 0.01, -1.50]
    base_to_lw = np.eye(4, dtype=np.float64)
    base_to_lw[:3, 3] = [-0.47, -0.34, -1.13]
    base_to_rw = np.eye(4, dtype=np.float64)
    base_to_rw[:3, 3] = [-0.45, 0.26, -1.16]

    def make_sample(joints_vec, fk_vec=None):
        intrinsic = np.tile(np.eye(4, dtype=np.float64), (3, 1, 1))
        intrinsic[:, 0, 0] = 400.0
        intrinsic[:, 1, 1] = 400.0
        intrinsic[:, 0, 2] = 32.0
        intrinsic[:, 1, 2] = 24.0
        sample = {
            "text": "pick object",
            "uuid": "ep0",
            "cam_names": ["head", "left_wrist", "right_wrist"],
            "imgs": [
                np.zeros((40, 64, 3), dtype=np.uint8),
                np.zeros((48, 64, 3), dtype=np.uint8),
                np.zeros((48, 64, 3), dtype=np.uint8),
            ],
            "depths": [
                np.ones((40, 64), dtype=np.float64),
                np.ones((48, 64), dtype=np.float64),
                np.ones((48, 64), dtype=np.float64),
            ],
            "intrinsic": intrinsic,
            "T_world2cam": np.stack([base_to_head, base_to_lw, base_to_rw]),
            "joint_state": np.tile(joints_vec, (3, 1)),
            "master_joint_state": np.tile(joints_vec, (3, 1)),
            "step_index": 0,
            "step_index_in_chunk": 0,
        }
        if fk_vec is not None:
            sample["fk_joint_state"] = fk_vec.copy()
        return sample

    out_16 = make_sample(q16, waist)
    for ts in val_16:
        out_16 = ts(out_16)

    out_20 = make_sample(q20)
    for ts in val_20:
        out_20 = ts(out_20)

    # Multi-camera projection matrices stay unaffected by ApplyWaistToBaseEgo.
    torch.testing.assert_close(
        out_16["projection_mat"], out_20["projection_mat"]
    )
    # 16-DOF arm+TCP poses in head camera frame must match 20-DOF full-body FK.
    torch.testing.assert_close(
        out_16["hist_robot_state"],
        out_20["hist_robot_state"][:, :16],
        atol=1e-5,
        rtol=1e-5,
    )
    assert out_20["hist_robot_state"].shape == (1, 20, 8)
    assert out_20["pred_robot_state"].shape == (2, 20, 8)

    # Missing fk_joint_state must raise loudly instead of silently zeroing.
    missing_fk_sample = make_sample(q16, fk_vec=None)
    with pytest.raises(ValueError, match="fk_joint_state"):
        for ts in val_16:
            missing_fk_sample = ts(missing_fk_sample)

    # Diffusion recompute() must preserve exact base_link -> head FK poses.
    batch_16 = {
        "kinematics": [out_16["kinematics"]],
        "embodiedment_mat": out_16["embodiedment_mat"][None],
        "joint_scale_shift": torch.tensor(
            resolve_kinematics(entry_16)["joint_scale_shift"],
            dtype=torch.float32,
        )[None],
    }
    norm_16 = (
        out_16["hist_robot_state"][None, ..., :1]
        - batch_16["joint_scale_shift"][:, None, :, 1:2]
    ) / batch_16["joint_scale_shift"][:, None, :, 0:1]
    recomputed = recompute(norm_16, batch_16)
    torch.testing.assert_close(
        recomputed[..., 1:],
        out_16["hist_robot_state"][None, ..., 1:],
        atol=1e-5,
        rtol=1e-5,
    )


def _type_names(transforms):
    return [item["type"].__name__ for item in transforms]


def test_dataset_entries_defer_urdf_access(monkeypatch, tmp_path):
    from dataclasses import replace

    import config_hc_tj_ro_dataset as ro_config

    missing = replace(
        ro_config.ROBOT_PROFILES["X1L"], urdf=tmp_path / "missing.urdf"
    )
    monkeypatch.setitem(ro_config.ROBOT_PROFILES, "X1L", missing)

    # Registration must not need robot assets that are not used.
    entry = ro_config._dataset("X1L", [])
    assert entry["urdf"].endswith("missing.urdf")
    with pytest.raises(FileNotFoundError):
        resolve_kinematics(entry)


def test_x1_deploy_transforms_skip_calibration_noop():
    transforms = build_transforms(
        {"hist_steps": 1, "pred_steps": 2}, "deploy", dataset_config["hc_tj"]
    )
    assert _type_names(transforms) == [
        "AddItems",
        "SimpleStateSampling",
        "Resize",
        "ToTensor",
        "MoveEgoToCam",
        "GetProjectionMat",
        "ConvertDataType",
        "MultiArmKinematics",
        "ItemSelection",
        "UnsqueezeBatch",
    ]


def test_x1l_20dof_transforms_predict_waist_with_body_kinematics():
    import numpy as np

    entry = x1l_dataset_config["x1l_20dof"]
    transforms = build_x1l_transforms(
        {"hist_steps": 1, "pred_steps": 2}, "training", entry
    )
    by_type = {item["type"].__name__: item for item in transforms}

    assert "ApplyWaistToBaseEgo" not in by_type
    assert "MultiArmKinematics" not in by_type
    body = by_type["HcTjBodyKinematics"]
    assert body["body_joint_id"] == [12, 13, 14, 15]
    assert body["body_link_keys"] == [
        "JGJ_Link",
        "QGJ_Link",
        "YGJ_Link",
        "QG_Link",
    ]
    add_items = by_type["AddItems"]
    assert add_items["joint_mask"] == ([True] * 7 + [False]) * 2 + [True] * 4
    assert np.asarray(add_items["state_loss_weights"]).shape == (1, 20, 8)
    assert len(add_items["joint_scale_shift"]) == 20
    noise = by_type["JointStateNoise"]["noise_range"]
    assert noise[16:] == [[-0.02, 0.02]] * 4


def test_x1l_task_progress_keeps_waist_fk_and_progress_targets():
    transforms = build_x1l_transforms(
        {"hist_steps": 1, "pred_steps": 2},
        "training",
        x1l_dataset_config["x1l_task_progress"],
    )
    names = _type_names(transforms)
    assert names[0] == "AddNormTaskProgress"
    assert names.index("ApplyWaistToBaseEgo") == (
        names.index("GetProjectionMat") + 1
    )
    keys = transforms[-1]["keys"]
    assert keys[-3:] == [
        "task_progress",
        "task_progress_mask",
        "task_progress_loss_weight",
    ]


def test_x1l_body_kinematics_attaches_arms_at_torso_waist_joint():
    import torch

    from robo_orchard_lab.utils.build import build

    kinematics_cfg = next(
        item
        for item in build_x1l_transforms(
            {"hist_steps": 1, "pred_steps": 2},
            "validation",
            x1l_dataset_config["x1l_20dof"],
        )
        if item["type"].__name__ == "HcTjBodyKinematics"
    )
    pos = build(kinematics_cfg).joint_relative_pos

    # Order: Joint1..7_R, R_ban, Joint1..7_L, L_ban, JGJ, QGJ, YGJ, QG.
    assert pos.shape == (20, 20)
    torch.testing.assert_close(pos, pos.T)
    assert pos[0, 19] == 1  # Joint1_R is mounted after QG_Joint.
    assert pos[0, 16] == 4  # JGJ_Joint is the root-side waist joint.
    assert pos[0, 8] == 2  # Joint1_R -> torso -> Joint1_L.
    assert pos[16, 19] == 3
    assert pos[7, 15] == 16  # R_ban -> L_ban through the torso.


def test_registry_merges_every_hc_tj_config():
    registry = hc_tj_dataset_registry()
    assert {"hc_tj", "dev_test_task_progress", "x1l", "x1l_20dof"} <= set(
        registry
    )
