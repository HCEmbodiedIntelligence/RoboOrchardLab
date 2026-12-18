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

"""RODataset reader and kinematics transforms for X1 and X1L embodiments."""

from __future__ import annotations
from functools import cached_property
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import pytorch_kinematics as pk
import torch
from torch.utils.data import Dataset as TorchDataset
from torchvision.transforms import Compose

from robo_orchard_lab.dataset.horizon_manipulation.row_sampler import (
    EpisodeChunkSamplerConfig,
    ProcessEpisodeChunkSamplerConfig,
)
from robo_orchard_lab.dataset.horizon_manipulation.transforms import (
    MultiArmKinematics,
)
from robo_orchard_lab.dataset.robot.dataset import (
    ConcatRODataset,
    ROMultiRowDataset,
)
from robo_orchard_lab.dataset.robot.db_orm import Episode

__all__ = [
    "AddNormTaskProgress",
    "ApplyWaistToBaseEgo",
    "HcTjBodyKinematics",
    "HcTjRODataset",
]

_HEAD_CAMERA_FRAME = "eye"
_DEFAULT_JOINT_NAMES = (
    *[f"Joint{i}_R" for i in range(1, 8)],
    "R_ban",
    *[f"Joint{i}_L" for i in range(1, 8)],
    "L_ban",
)


class AddNormTaskProgress:
    """Attach normalized episode task progress and loss mask to a sample."""

    def __init__(self, count_progress: bool = False) -> None:
        self.count_progress = count_progress

    def __call__(self, data: dict) -> dict:
        frame_index = data.get("frame_index")
        episode_length = data.get("episode").frame_num
        task_progress = (
            frame_index / (episode_length - 1) if episode_length > 1 else 0.0
        )
        data["task_progress"] = task_progress
        data["task_progress_mask"] = self.count_progress
        return data


class ApplyWaistToBaseEgo:
    """Compose unpredicted waist FK in ``base_link`` into ``embodiedment_mat``.

    Use this transform after ``GetProjectionMat`` when the model predicts only
    the 14/16 arm-and-hand joints while the torso sits on movable waist joints
    relative to ``base_link`` (e.g. X1L's ``JGJ_Joint, QGJ_Joint, YGJ_Joint,
    QG_Joint`` -> ``QG_Link``).

    Because every arm link ``L`` is mounted on ``torso_link``, URDF forward
    kinematics in ``base_link`` satisfies::

        link_to_base(q_waist, q_arm)
            = torso_to_base(q_waist)
              @ inv(torso_to_base(0))
              @ link_to_base(0, q_arm)

    Multiplying ``embodiedment_mat`` (``base_link -> head_camera``) on the
    right by ``torso_to_base(q_waist) @ inv(torso_to_base(0))`` yields exact
    ``base_link`` FK transformed into the head camera optical frame without
    mutating ``projection_mat`` (which continues mapping multi-camera 3D points
    via each camera's dynamic ``base_link`` extrinsics) or requiring waist
    predictions inside ``recompute()``.

    The waist posture is read at the sample's anchor frame and held for all
    history and prediction steps of the chunk, i.e. the waist is assumed to
    stay still within one chunk.

    Args:
        urdf (str): Path to the robot URDF file.
        waist_joint_id (Sequence[int]): URDF parameter indices for the waist
            joints, matching the order of ``data["fk_joint_state"]``.
        torso_link (str, optional): Torso link that parents both arms. Default
            is ``"QG_Link"``.
    """

    def __init__(
        self,
        urdf: str,
        waist_joint_id: Sequence[int],
        torso_link: str = "QG_Link",
    ) -> None:
        self.urdf = str(urdf)
        self.waist_joint_id = [int(idx) for idx in waist_joint_id]
        if not self.waist_joint_id:
            raise ValueError("waist_joint_id must not be empty")
        self.torso_link = torso_link
        self.chain = pk.build_chain_from_urdf(Path(self.urdf).read_bytes())
        self.chain.to(dtype=torch.float32)
        self._num_chain_joints = len(self.chain.get_joints())
        zero = torch.zeros((1, self._num_chain_joints), dtype=torch.float32)
        torso_zero_to_base_mat = self.chain.forward_kinematics(zero)[
            self.torso_link
        ].get_matrix()[0]
        self._base_to_torso_zero_mat = torch.linalg.inv(torso_zero_to_base_mat)

    def __call__(self, data: dict) -> dict:
        fk_joints = data.get("fk_joint_state")
        if fk_joints is None:
            raise ValueError(
                "ApplyWaistToBaseEgo requires 'fk_joint_state' in sample data"
            )
        if "embodiedment_mat" not in data:
            raise ValueError(
                "ApplyWaistToBaseEgo requires 'embodiedment_mat' "
                "(must run after GetProjectionMat)"
            )
        waist_q = torch.as_tensor(fk_joints, dtype=torch.float32)
        if waist_q.ndim != 1 or waist_q.shape[0] != len(self.waist_joint_id):
            raise ValueError(
                "fk_joint_state must have shape "
                f"({len(self.waist_joint_id)},), got {tuple(waist_q.shape)}"
            )
        full_q = torch.zeros((1, self._num_chain_joints), dtype=torch.float32)
        full_q[0, self.waist_joint_id] = waist_q.cpu()
        torso_to_base_mat = self.chain.forward_kinematics(full_q)[
            self.torso_link
        ].get_matrix()[0]
        # Shift zero-waist arm FK in base_link to actual waist posture, then
        # map base_link -> head camera optical via embodiedment_mat.
        waist_delta_mat = torso_to_base_mat @ self._base_to_torso_zero_mat
        base_to_ego_mat = data["embodiedment_mat"]
        data["embodiedment_mat"] = base_to_ego_mat @ waist_delta_mat.to(
            device=base_to_ego_mat.device, dtype=base_to_ego_mat.dtype
        )
        return data


class HcTjBodyKinematics(MultiArmKinematics):
    """Multi-arm + waist URDF forward kinematics for 20-DOF body prediction.

    Extends :class:`MultiArmKinematics` with a body/waist chain (e.g.
    X1L's 4 waist joints ``JGJ_Joint, QGJ_Joint, YGJ_Joint, QG_Joint``) so a
    20-DOF vector ``[7 right arm, R_ban, 7 left arm, L_ban, 4 waist]``
    evaluates full-body ``base_link`` forward kinematics. The waist is the
    hub of the joint graph: ``body_link_keys`` are ordered root -> torso, and
    both arms attach after the last (torso-side) waist joint.

    Args:
        urdf (str): Path to the robot URDF file.
        arm_link_keys (list[list[str]]): Link names per arm.
        arm_joint_id (list[list[int]]): URDF joint parameter indices per arm.
        body_link_keys (list[str]): Waist/body link names.
        body_joint_id (list[int]): URDF joint parameter indices for the
            waist/body joints.
        finger_keys (list[list[str]] | None, optional): End-effector link names
            per arm. Default is ``None``.
        ee_to_gripper (list | None, optional): Optional end-effector-to-gripper
            offset matrices per arm. Default is ``None``.
    """

    def __init__(
        self,
        urdf: str,
        arm_link_keys: list[list[str]],
        arm_joint_id: list[list[int]],
        body_link_keys: list[str],
        body_joint_id: list[int],
        finger_keys: list[list[str]] | None = None,
        ee_to_gripper: list | None = None,
    ) -> None:
        if not body_link_keys or len(body_link_keys) != len(body_joint_id):
            raise ValueError(
                "body_link_keys and body_joint_id must have matching "
                "non-zero lengths"
            )
        full_link_keys = [*arm_link_keys, list(body_link_keys)]
        full_joint_ids = [*arm_joint_id, list(body_joint_id)]
        full_finger_keys = (
            [*finger_keys, []]
            if finger_keys is not None
            else [[] for _ in full_link_keys]
        )
        full_ee_to_gripper = (
            [*ee_to_gripper, None]
            if ee_to_gripper is not None
            else [None for _ in full_link_keys]
        )
        super().__init__(
            urdf=urdf,
            arm_link_keys=full_link_keys,
            arm_joint_id=full_joint_ids,
            finger_keys=full_finger_keys,
            ee_to_gripper=full_ee_to_gripper,
        )

    def __eq__(self, other: object) -> bool:
        if isinstance(other, HcTjBodyKinematics):
            return (
                self.urdf == other.urdf
                and self.arm_joint_id == other.arm_joint_id
            )
        return False

    def get_joint_relative_pos(self) -> None:
        """Build graph distances with the waist as the arms' common hub.

        Within a part the distance is the index difference. Across parts it
        counts the steps to each part's attachment point: arm joints from
        their base (``Joint1``), waist joints from the torso end
        (``QG_Joint``). Arm <-> waist adds 1 hop; arm <-> arm adds 2 hops
        through the torso.
        """
        part_sizes = [
            len(self.arm_link_keys[i])
            + (
                len(self.finger_keys[i]) > 0
                or self.ee_to_gripper[i] is not None
            )
            for i in range(len(self.arm_link_keys))
        ]
        hub_idx = len(part_sizes) - 1
        steps_to_attachment = [
            torch.arange(size - 1, -1, -1)
            if part == hub_idx
            else torch.arange(size)
            for part, size in enumerate(part_sizes)
        ]
        offsets = torch.cumsum(torch.tensor([0, *part_sizes]), dim=0)
        matrix = torch.zeros(
            (int(offsets[-1]), int(offsets[-1])), dtype=torch.float32
        )
        for i, steps_i in enumerate(steps_to_attachment):
            for j, steps_j in enumerate(steps_to_attachment):
                if i == j:
                    val = torch.abs(steps_i[:, None] - steps_j)
                else:
                    hops = 1.0 if hub_idx in (i, j) else 2.0
                    val = steps_i[:, None] + hops + steps_j
                matrix[
                    offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]
                ] = val
        self._joint_relative_pos = matrix


class _HcTjArrowDataParse:
    """Decode hc_tj Arrow rows into the HoloBrain input contract.

    Each stored camera pose has ``parent_frame_id=reference_frame`` (e.g.
    ``"zhi_Link"`` on X1 or ``"base_link"`` on X1L) and ``child_frame_id``
    equal to the camera optical frame (``"eye"`` for ``head``, or the camera
    column name for wrist cameras). It represents ``camera -> reference_frame``
    and is inverted here to produce ``T_world2cam`` (``reference_frame ->
    camera``).
    """

    def __init__(
        self,
        *,
        depth_scale: float,
        hist_steps: int,
        joint_names: tuple[str, ...],
        fk_joint_names: tuple[str, ...],
        cam_names: tuple[str, ...],
        reference_frame: str,
    ) -> None:
        if not reference_frame:
            raise ValueError("hc_tj reference_frame must be non-empty")
        self.depth_scale = depth_scale
        self.hist_steps = hist_steps
        self.joint_names = joint_names
        self.fk_joint_names = fk_joint_names
        self.cam_names = cam_names
        self.reference_frame = reference_frame

    @staticmethod
    def _instruction(data: dict) -> str:
        instruction = data.get("instruction")
        if instruction is None or instruction.json_content is None:
            raise ValueError("hc_tj frame is missing instruction metadata")
        try:
            text = instruction.json_content["description"]
        except KeyError as error:
            raise ValueError(
                "hc_tj instruction metadata is missing 'description'"
            ) from error
        if not isinstance(text, str) or not text:
            raise ValueError("hc_tj instruction description must be non-empty")
        return text

    @staticmethod
    def _project_joints(
        data: dict, column: str, selected: tuple[str, ...]
    ) -> np.ndarray:
        states = data[column]
        first_names = tuple(states[0].names)
        if len(set(first_names)) != len(first_names):
            raise ValueError(
                f"hc_tj {column} contains duplicate joint names: {first_names}"
            )
        for state in states[1:]:
            if tuple(state.names) != first_names:
                raise ValueError(
                    f"hc_tj {column} joint order mismatch: {state.names}"
                )
        try:
            indices = [first_names.index(name) for name in selected]
        except ValueError as error:
            raise ValueError(
                f"hc_tj {column} is missing required joints in {first_names}"
            ) from error
        values = np.stack([state.position for state in states])
        values = values.squeeze(1).astype(np.float64)[:, indices]
        if values.ndim != 2 or values.shape[1] != len(selected):
            raise ValueError(
                f"hc_tj {column} must have shape "
                f"(steps, {len(selected)}), got {values.shape}"
            )
        return values

    @staticmethod
    def _expected_camera_frame(cam_name: str) -> str:
        return _HEAD_CAMERA_FRAME if cam_name == "head" else cam_name

    def _cameras(
        self,
        data: dict,
    ) -> tuple[
        np.ndarray | list[np.ndarray],
        np.ndarray | list[np.ndarray],
        np.ndarray,
        np.ndarray,
    ]:
        images: list[np.ndarray] = []
        depths: list[np.ndarray] = []
        intrinsics: list[np.ndarray] = []
        ref_to_cams: list[np.ndarray] = []

        for cam_name in self.cam_names:
            if cam_name not in data or f"{cam_name}_depth" not in data:
                raise ValueError(
                    f"hc_tj dataset is missing camera column {cam_name!r} or "
                    f"{cam_name + '_depth'!r}"
                )
            camera = data[cam_name]
            image = cv2.imdecode(
                np.frombuffer(camera.sensor_data[0], np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                raise ValueError(
                    f"Failed to decode hc_tj {cam_name} RGB image"
                )
            depth_camera = data[f"{cam_name}_depth"]
            depth = cv2.imdecode(
                np.frombuffer(depth_camera.sensor_data[0], np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
                raise ValueError(
                    f"Failed to decode hc_tj 16UC1 {cam_name} depth image"
                )
            if depth.shape != image.shape[:2]:
                raise ValueError(
                    f"hc_tj {cam_name} RGB and depth image shapes do not match"
                )

            intrinsic = np.eye(4, dtype=np.float64)
            intrinsic[:3, :3] = camera.intrinsic_matrices[0]
            pose = camera.pose
            if pose is None:
                raise ValueError(f"hc_tj {cam_name} camera pose is missing")
            expected_frame = self._expected_camera_frame(cam_name)
            if (
                pose.parent_frame_id != self.reference_frame
                or pose.child_frame_id != expected_frame
                or camera.frame_id != expected_frame
            ):
                raise ValueError(
                    f"hc_tj {cam_name} camera must use "
                    f"{expected_frame} -> {self.reference_frame} frame "
                    f"semantics, got frame_id={camera.frame_id!r}, "
                    f"child_frame_id={pose.child_frame_id!r}, "
                    f"parent_frame_id={pose.parent_frame_id!r}"
                )
            # Historical T_world2cam maps reference_frame -> camera optical.
            ref_to_cam_mat = np.linalg.inv(
                pose.as_Transform3D_M().get_matrix()[0].numpy()
            ).astype(np.float64)
            images.append(image)
            depths.append(depth.astype(np.float64) / self.depth_scale)
            intrinsics.append(intrinsic)
            ref_to_cams.append(ref_to_cam_mat)

        same_hw = len({img.shape[:2] for img in images}) == 1
        imgs_out: np.ndarray | list[np.ndarray] = (
            np.stack(images) if same_hw else images
        )
        depths_out: np.ndarray | list[np.ndarray] = (
            np.stack(depths) if same_hw else depths
        )
        return (
            imgs_out,
            depths_out,
            np.stack(intrinsics),
            np.stack(ref_to_cams),
        )

    def __call__(self, data: dict) -> dict:
        """Decode one metadata-materialized, multi-row hc_tj sample."""
        imgs, depths, intrinsic, ref_to_cam_mat = self._cameras(data)
        episode = data.get("episode")
        task = data.get("task")
        if episode is None or task is None:
            raise ValueError("hc_tj frame is missing episode or task metadata")
        episode_info = episode.info or {}
        anchor_in_chunk = self.hist_steps - 1
        data.update(
            text=self._instruction(data),
            imgs=imgs,
            depths=depths,
            intrinsic=intrinsic,
            T_world2cam=ref_to_cam_mat,
            joint_state=self._project_joints(data, "joints", self.joint_names),
            master_joint_state=self._project_joints(
                data, "actions", self.joint_names
            ),
            step_index=data["frame_index"],
            step_index_in_chunk=anchor_in_chunk,
            task_name=task.name,
            uuid=episode_info.get("uuid"),
            cam_names=list(self.cam_names),
        )
        if self.fk_joint_names:
            fk_series = self._project_joints(
                data, "joints", self.fk_joint_names
            )
            data["fk_joint_state"] = fk_series[anchor_in_chunk]
        return data


class HcTjRODataset(TorchDataset):
    """Read X1 and X1L hc_tj RODatasets for HoloBrain training.

    This adapter materializes RODataset metadata, samples configured arm,
    arm-and-gripper, or full-body chunks, decodes one or more aligned RGB/depth
    camera pairs (``("head",)`` on X1 or ``("head", "left_wrist",
    "right_wrist")`` on X1L), and validates that all source datasets share the
    same camera columns and robot reference frame (so X1 and X1L datasets are
    never mixed).

    Args:
        paths (list[str]): hc_tj RODataset directories.
        hist_steps (int): Number of historical state rows per sample.
        pred_steps (int): Number of future action rows per sample.
        depth_scale (int | float, optional): Divisor converting uint16 depth
            values to meters. Default is ``1000``.
        transforms (list[Callable] | None, optional): HoloBrain transforms
            applied after hc_tj row decoding. Default is ``None``.
        joint_names (Sequence[str], optional): Ordered joint names projected
            from the ``joints`` and ``actions`` columns into ``joint_state``
            and ``master_joint_state``. Default is the 16-axis arm-and-gripper
            layout.
        drop_incomplete_chunks (bool, optional): Exclude anchors without enough
            future rows. Default is ``False``, which repeats the last episode
            row instead.
        pred_interval_dict (dict[float, int] | None, optional): Exclusive
            episode-progress bounds mapped to future strides. Default is
            ``None`` (stride 1).
        cam_names (Sequence[str] | None, optional): Ordered camera column names
            to decode. When ``None`` (default), auto-detects from the Arrow
            schema and rejects mixed-schema paths.
        reference_frame (str | None, optional): Expected ``parent_frame_id`` on
            stored camera poses (``"zhi_Link"`` for X1 or ``"base_link"`` for
            X1L). When ``None`` (default), resolves and validates consistency
            across all cameras and datasets.
        fk_joint_names (Sequence[str], optional): Extra non-predicted joints
            (e.g. X1L's 4 waist joints in 16-DOF prediction mode) projected at
            the anchor frame into ``data["fk_joint_state"]`` for ``base_link``
            forward kinematics. Default is ``()``.
    """

    def __init__(
        self,
        paths: list[str],
        hist_steps: int,
        pred_steps: int,
        depth_scale: int | float = 1000,
        transforms: list[Callable] | None = None,
        joint_names: Sequence[str] = _DEFAULT_JOINT_NAMES,
        drop_incomplete_chunks: bool = False,
        pred_interval_dict: dict[float, int] | None = None,
        cam_names: Sequence[str] | None = None,
        reference_frame: str | None = None,
        fk_joint_names: Sequence[str] = (),
    ) -> None:
        if not paths:
            raise ValueError("hc_tj dataset paths must not be empty")
        if depth_scale <= 0:
            raise ValueError("hc_tj depth_scale must be positive")
        joint_names = tuple(joint_names)
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("hc_tj joint_names must be non-empty and unique")
        fk_joint_names = tuple(fk_joint_names)
        if len(set(fk_joint_names)) != len(fk_joint_names):
            raise ValueError("hc_tj fk_joint_names must be unique")
        sampler_kwargs = dict(
            target_columns=["joints", "actions"],
            hist_steps=hist_steps,
            pred_steps=pred_steps,
            drop_incomplete_chunks=drop_incomplete_chunks,
        )
        row_sampler: EpisodeChunkSamplerConfig
        if pred_interval_dict is None:
            row_sampler = EpisodeChunkSamplerConfig(**sampler_kwargs)
        else:
            row_sampler = ProcessEpisodeChunkSamplerConfig(
                pred_interval_dict=pred_interval_dict, **sampler_kwargs
            )
        datasets = [
            ROMultiRowDataset(
                dataset_path=path,
                row_sampler=row_sampler,
                meta_index2meta=True,
            )
            for path in paths
        ]
        resolved_cams, resolved_ref = self._resolve_schema_and_frame(
            datasets,
            paths=paths,
            cam_names=cam_names,
            reference_frame=reference_frame,
            joint_names=joint_names,
            fk_joint_names=fk_joint_names,
        )
        composed = Compose(
            [
                _HcTjArrowDataParse(
                    depth_scale=float(depth_scale),
                    hist_steps=hist_steps,
                    joint_names=joint_names,
                    fk_joint_names=fk_joint_names,
                    cam_names=resolved_cams,
                    reference_frame=resolved_ref,
                ),
                *(transforms or []),
            ]
        )
        for dataset in datasets:
            dataset.set_transform(composed)
        self._concat = ConcatRODataset(datasets)

    @staticmethod
    def _camera_columns(dataset: ROMultiRowDataset) -> tuple[str, ...]:
        columns = set(dataset.frame_dataset.column_names)
        return tuple(
            name[:-6]
            for name in dataset.frame_dataset.column_names
            if name.endswith("_depth") and name[:-6] in columns
        )

    @classmethod
    def _resolve_schema_and_frame(
        cls,
        datasets: Sequence[ROMultiRowDataset],
        *,
        paths: Sequence[str],
        cam_names: Sequence[str] | None,
        reference_frame: str | None,
        joint_names: Sequence[str] = (),
        fk_joint_names: Sequence[str] = (),
    ) -> tuple[tuple[str, ...], str]:
        per_dataset_cams = [cls._camera_columns(ds) for ds in datasets]
        if len(set(per_dataset_cams)) != 1:
            raise ValueError(
                "Cannot mix datasets with different camera layouts in "
                f"HcTjRODataset: {per_dataset_cams}"
            )
        available_cams = per_dataset_cams[0]
        if not available_cams:
            raise ValueError(
                f"hc_tj datasets have no RGB/depth camera columns: "
                f"{list(paths)}"
            )
        if cam_names is None:
            resolved_cams = available_cams
        else:
            resolved_cams = tuple(cam_names)
            if not resolved_cams or len(set(resolved_cams)) != len(
                resolved_cams
            ):
                raise ValueError(
                    "hc_tj cam_names must be non-empty and unique"
                )
            missing = [c for c in resolved_cams if c not in available_cams]
            if missing:
                raise ValueError(
                    f"Requested cam_names {missing} missing from dataset "
                    f"columns {available_cams} ({list(paths)})"
                )

        observed_joint_schemas: set[tuple[str, ...]] = set()
        required_joints = tuple(dict.fromkeys((*joint_names, *fk_joint_names)))
        for path, ds in zip(paths, datasets, strict=True):
            if (
                "joints" in ds.frame_dataset.column_names
                and len(ds.frame_dataset) > 0
            ):
                first_joints = ds.frame_dataset.select_columns(["joints"])[0][
                    "joints"
                ]
                if getattr(first_joints, "names", None):
                    stored_names = tuple(first_joints.names)
                    observed_joint_schemas.add(stored_names)
                    missing_joints = [
                        name
                        for name in required_joints
                        if name not in stored_names
                    ]
                    if missing_joints:
                        raise ValueError(
                            f"Requested joints {missing_joints} missing from "
                            f"dataset {path} stored joints {stored_names}"
                        )
        if len(observed_joint_schemas) > 1:
            raise ValueError(
                "Cannot mix datasets with different joint schemas in "
                f"HcTjRODataset: {sorted(observed_joint_schemas)}"
            )

        observed_refs: set[str] = set()
        for path, ds in zip(paths, datasets, strict=True):
            if len(ds.frame_dataset) > 0:
                first_cam = ds.frame_dataset.select_columns(
                    [resolved_cams[0]]
                )[0][resolved_cams[0]]
                if (
                    first_cam.pose is None
                    or not first_cam.pose.parent_frame_id
                ):
                    raise ValueError(
                        f"Missing camera pose parent_frame_id in {path}"
                    )
                observed_refs.add(first_cam.pose.parent_frame_id)
        if len(observed_refs) > 1:
            raise ValueError(
                "Cannot mix datasets with different robot reference frames in "
                f"HcTjRODataset: {sorted(observed_refs)}"
            )
        if reference_frame is not None:
            if observed_refs and observed_refs != {reference_frame}:
                raise ValueError(
                    f"Dataset reference frame {sorted(observed_refs)} does "
                    f"not match expected {reference_frame!r}"
                )
            return resolved_cams, reference_frame
        if not observed_refs:
            raise ValueError(
                "Cannot infer reference_frame from empty hc_tj datasets"
            )
        (resolved_ref,) = tuple(observed_refs)
        return resolved_cams, resolved_ref

    @property
    def num_episode(self) -> int:
        """Return the number of episodes across all source datasets."""
        return sum(dataset.episode_num for dataset in self._concat.datasets)

    def get_episode_range(self, episode_index: int) -> tuple[int, int]:
        """Return the concatenated half-open sample range for one episode."""
        if not 0 <= episode_index < len(self._episode_ranges):
            raise KeyError(f"Episode index {episode_index} not found")
        return self._episode_ranges[episode_index]

    @cached_property
    def _episode_ranges(self) -> list[tuple[int, int]]:
        """Build sample ranges from the retained anchors without decoding."""
        ranges = []
        frame_offset = 0
        for dataset in self._concat.datasets:
            assert isinstance(dataset, ROMultiRowDataset)
            episode_rows = dataset.sample_index_dataset.select_columns(
                ["episode_index"]
            )
            episode_ids = episode_rows.with_format("arrow")[:]["episode_index"]
            counts = {
                row["values"]: row["counts"]
                for row in episode_ids.value_counts().to_pylist()
            }
            for episode in dataset.iterate_meta(Episode):
                stop = frame_offset + counts.get(episode.index, 0)
                ranges.append((frame_offset, stop))
                frame_offset = stop
        return ranges

    def __len__(self) -> int:
        return len(self._concat)

    def __getitem__(self, index):
        """Return one decoded and transformed sample by index.

        Args:
            index (int): Sample index.

        Returns:
            dict: Decoded sample dictionary with ``imgs``, ``depths``,
                ``intrinsic``, ``T_world2cam``, ``joint_state``,
                ``master_joint_state``, ``text``, ``cam_names``, optional
                ``fk_joint_state``, and any downstream transform outputs.
        """
        return self._concat[index]

    def __getitems__(self, indices):
        return self._concat.__getitems__(indices)

    @property
    def duration(self) -> float:
        """Return the total duration of all episodes in hours."""
        return sum(
            dataset.get_duration_hours() for dataset in self._concat.datasets
        )
