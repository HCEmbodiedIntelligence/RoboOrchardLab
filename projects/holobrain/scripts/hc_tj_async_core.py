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

"""ROS-independent contracts and safety primitives for HC-TJ deployment."""

from __future__ import annotations
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "ACTION_HZ",
    "ACTION_HORIZON",
    "ActionDiscontinuityError",
    "ARM_JOINT_NAMES",
    "ArmCommandLimiter",
    "CONTROL_JOINT_NAMES",
    "HAND_BINARY_JOINT_NAME",
    "HC_TJ_JOINT_NAMES",
    "HcTjCameraObservation",
    "HcTjInferenceRequest",
    "HcTjModelContract",
    "LEFT_HAND_CLOSED",
    "LEFT_HAND_JOINT_NAMES",
    "LEFT_HAND_OPEN",
    "ProtocolError",
    "RIGHT_HAND_CLOSED",
    "RIGHT_HAND_JOINT_NAMES",
    "RIGHT_HAND_OPEN",
    "TimedValue",
    "X1L_JOINT_NAMES",
    "X1L_WAIST_JOINT_NAMES",
    "arm_actions",
    "base_to_zhi_transform",
    "body_command_targets",
    "camera_to_base_transform",
    "gripper_hand_command",
    "hand_command",
    "hand_command_with_binary",
    "interpolate_actions",
    "load_arm_joint_limits",
    "load_joint_limits",
    "nearest_timed_value",
    "parse_camera_calibration",
    "parse_camera_info_msg",
    "parse_robot_camera_extrinsics",
    "project_joint_positions",
    "sample_actions",
    "trim_elapsed_actions",
    "validate_action_chunk",
    "validate_inference_request",
    "validate_inference_response",
    "x1_camera_to_zhi_transform",
]

ACTION_HZ = 30
ACTION_HORIZON = 64
RIGHT_ARM_JOINT_NAMES = tuple(f"Joint{i}_R" for i in range(1, 8))
LEFT_ARM_JOINT_NAMES = tuple(f"Joint{i}_L" for i in range(1, 8))
ARM_JOINT_NAMES = RIGHT_ARM_JOINT_NAMES + LEFT_ARM_JOINT_NAMES
CONTROL_JOINT_NAMES = ARM_JOINT_NAMES + ("leg_1", "leg_2", "zhi")
X1L_WAIST_JOINT_NAMES = ("JGJ_Joint", "QGJ_Joint", "YGJ_Joint", "QG_Joint")
HAND_BINARY_JOINT_NAME = "gripper_bin"
HC_TJ_JOINT_NAMES = (
    *RIGHT_ARM_JOINT_NAMES,
    "R_ban",
    *LEFT_ARM_JOINT_NAMES,
    "L_ban",
)
X1L_JOINT_NAMES = (*HC_TJ_JOINT_NAMES, *X1L_WAIST_JOINT_NAMES)

RIGHT_HAND_JOINT_NAMES = (
    "R_thumb_roll_joint",
    "R_thumb_abad_joint",
    "R_thumb_mcp_joint",
    "R_index_abad_joint",
    "R_index_pip_joint",
    "R_middle_pip_joint",
    "R_ring_abad_joint",
    "R_ring_pip_joint",
    "R_pinky_abad_joint",
    "R_pinky_pip_joint",
)
RIGHT_HAND_OPEN = np.asarray(
    [
        0.46475,
        -1.642,
        0.0,
        -0.08708984375,
        0.0,
        0.0,
        0.13,
        0.0,
        0.13,
        0.0,
    ],
    dtype=np.float64,
)
RIGHT_HAND_CLOSED = np.asarray(
    [
        0.46475,
        -1.642,
        0.98388671875,
        -0.08708984375,
        1.09619140625,
        1.09619140625,
        0.087734375,
        2.13134765625,
        0.0891015625,
        2.2509765625,
    ],
    dtype=np.float64,
)
LEFT_HAND_JOINT_NAMES = (
    "L_thumb_roll_joint",
    "L_thumb_abad_joint",
    "L_thumb_mcp_joint",
    "L_index_abad_joint",
    "L_index_pip_joint",
    "L_middle_pip_joint",
    "L_ring_abad_joint",
    "L_ring_pip_joint",
    "L_pinky_abad_joint",
    "L_pinky_pip_joint",
)
LEFT_HAND_OPEN = np.asarray(
    [
        -0.46475,
        -0.045,
        0.0,
        0.09291015625,
        0.0,
        0.0,
        -0.05,
        0.0,
        0.05,
        0.0,
    ],
    dtype=np.float64,
)
LEFT_HAND_CLOSED = np.asarray(
    [
        -0.46475,
        -0.045,
        -0.98388671875,
        0.09291015625,
        1.09619140625,
        1.09619140625,
        -0.092265625,
        2.13134765625,
        -0.042021484375,
        2.2509765625,
    ],
    dtype=np.float64,
)


class ProtocolError(ValueError):
    """Report an invalid HC-TJ asynchronous request or response contract."""


class ActionDiscontinuityError(ValueError):
    """Reject a valid-shaped trajectory too far from current arm feedback.

    Discard the rejected trajectory and its continuation before replanning
    from fresh observations. This error never authorizes the rejected action.
    """


@dataclass(frozen=True, slots=True)
class TimedValue:
    """Pair an observation's source time with its local receive time.

    ``timestamp_ns`` belongs to the ROS publisher clock and aligns
    robot-originated streams. The control client also checks this timestamp
    against its ROS clock to reject queued old feedback, so control requires
    synchronized ROS clocks. ``received_monotonic_s`` belongs to the receiving
    process and independently detects interruption of callback delivery.
    """

    timestamp_ns: int
    value: Any
    received_monotonic_s: float = field(
        default_factory=time.monotonic, compare=False
    )


@dataclass(frozen=True, slots=True)
class HcTjCameraObservation:
    """Validated RGB-D observation, intrinsics, and reference-to-camera pose.

    ``ref_to_cam_mat`` maps homogeneous column vectors from the robot
    reference frame (``zhi_Link`` on X1, ``base_link`` on X1L) into the
    camera optical frame. It feeds the historical ``T_world2cam`` model field.
    """

    color: np.ndarray
    depth: np.ndarray
    intrinsic_mat: np.ndarray
    ref_to_cam_mat: np.ndarray


@dataclass(frozen=True, slots=True)
class HcTjModelContract:
    """Input layout consumed by the deployed HoloBrain processor.

    The inference server derives this once from the loaded processor so a
    request built for another robot or model variant fails as a protocol
    error instead of inside the model. ``None`` fields are not enforced.

    Attributes:
        cam_names (tuple[str, ...] | None): Camera columns the processor
            reads, e.g. ``("head",)`` on X1 or ``("head", "left_wrist",
            "right_wrist")`` on X1L.
        joint_dim (int | None): Model joint count (16 or 20).
        fk_joint_dim (int): Length of the required ``fk_joint_state``; ``0``
            means the model does not consume one.
    """

    cam_names: tuple[str, ...] | None = None
    joint_dim: int | None = None
    fk_joint_dim: int = 0


@dataclass(frozen=True, slots=True)
class HcTjInferenceRequest:
    """Validated model-native HC-TJ request.

    ``current_state`` and every action use ``joint_names`` (either the
    canonical 16-axis :data:`HC_TJ_JOINT_NAMES` layout or the 20-axis
    :data:`X1L_JOINT_NAMES` layout). ``fk_joint_state`` optionally supplies
    unpredicted waist joint angles (e.g. X1L's 4 waist joints) when the model
    only predicts 16 axes. Depth is measured in meters. ``cameras`` keeps the
    head camera first.
    """

    cameras: dict[str, HcTjCameraObservation]
    current_state: np.ndarray
    instruction: str
    joint_names: tuple[str, ...] = HC_TJ_JOINT_NAMES
    fk_joint_state: np.ndarray | None = None
    remaining_actions: np.ndarray | None = None
    delay_horizon: int | None = None


def _array(
    value: Any,
    *,
    name: str,
    shape: tuple[int | None, ...],
    dtype: np.dtype | tuple[np.dtype, ...],
) -> np.ndarray:
    """Validate an ndarray without silently coercing wire dtype or shape."""
    if not isinstance(value, np.ndarray):
        raise ProtocolError(f"{name} must be a NumPy array")
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    if value.dtype not in dtypes:
        expected = ", ".join(str(item) for item in dtypes)
        raise ProtocolError(
            f"{name} dtype must be {expected}, got {value.dtype}"
        )
    if value.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(value.shape, shape, strict=True)
    ):
        rendered = tuple("N" if item is None else item for item in shape)
        raise ProtocolError(
            f"{name} shape must be {rendered}, got {value.shape}"
        )
    if value.size == 0 or not np.all(np.isfinite(value)):
        raise ProtocolError(f"{name} must be non-empty and finite")
    return value


def _homogeneous_matrix(value: Any, name: str) -> np.ndarray:
    matrix = _array(
        value,
        name=name,
        shape=(4, 4),
        dtype=(np.dtype("float32"), np.dtype("float64")),
    )
    if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ProtocolError(
            f"{name} must have homogeneous bottom row [0,0,0,1]"
        )
    return matrix


def _validate_camera_observation(
    prefix: str,
    *,
    color_raw: Any,
    depth_raw: Any,
    intrinsic_raw: Any,
    ref_to_cam_raw: Any,
    ref_to_cam_name: str,
) -> HcTjCameraObservation:
    color = _array(
        color_raw,
        name=f"{prefix}_color",
        shape=(None, None, 3),
        dtype=np.dtype("uint8"),
    )
    depth = _array(
        depth_raw,
        name=f"{prefix}_depth",
        shape=color.shape[:2],
        dtype=(np.dtype("float32"), np.dtype("float64")),
    )
    if np.any(depth < 0):
        raise ProtocolError(f"{prefix}_depth in meters must be non-negative")
    intrinsic = _homogeneous_matrix(intrinsic_raw, f"{prefix}_intrinsic")
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ProtocolError(
            f"{prefix}_intrinsic focal lengths must be positive"
        )
    return HcTjCameraObservation(
        color=color,
        depth=depth,
        intrinsic_mat=intrinsic,
        ref_to_cam_mat=_homogeneous_matrix(ref_to_cam_raw, ref_to_cam_name),
    )


def _check_model_contract(
    contract: HcTjModelContract,
    cameras: dict[str, HcTjCameraObservation],
    joint_names: tuple[str, ...],
    fk_state: np.ndarray | None,
) -> None:
    if contract.cam_names is not None and set(cameras) != set(
        contract.cam_names
    ):
        raise ProtocolError(
            f"request cameras {sorted(cameras)} do not match the deployed "
            f"model cameras {sorted(contract.cam_names)}"
        )
    if contract.joint_dim is not None and len(joint_names) != (
        contract.joint_dim
    ):
        raise ProtocolError(
            f"request has {len(joint_names)} joints but the deployed model "
            f"uses {contract.joint_dim}"
        )
    if contract.fk_joint_dim == 0:
        if fk_state is not None:
            raise ProtocolError(
                "the deployed model does not consume fk_joint_state"
            )
    elif fk_state is None or fk_state.shape != (contract.fk_joint_dim,):
        raise ProtocolError(
            f"the deployed model requires fk_joint_state with shape "
            f"({contract.fk_joint_dim},)"
        )


_VALID_PROTOCOL_JOINT_LAYOUTS = (HC_TJ_JOINT_NAMES, X1L_JOINT_NAMES)


def validate_inference_request(
    *,
    head_color: Any,
    head_depth: Any,
    head_intrinsic_mat: Any,
    head_ref_to_cam_mat: Any,
    current_state: Any,
    joint_names: Sequence[str],
    instruction: Any,
    extra_cameras: dict[str, tuple[Any, Any, Any, Any]] | None = None,
    fk_joint_state: Any = None,
    remaining_actions: Any = None,
    delay_horizon: Any = None,
    contract: HcTjModelContract | None = None,
) -> HcTjInferenceRequest:
    """Validate and normalize one model-native asynchronous request.

    Args:
        head_color (Any): ``uint8`` HxWx3 head RGB image.
        head_depth (Any): HxW head depth in meters.
        head_intrinsic_mat (Any): 4x4 head intrinsic matrix.
        head_ref_to_cam_mat (Any): 4x4 robot-reference -> head camera pose.
            Carried by the historical ``zhi_to_eye`` wire field even on X1L,
            where the reference frame is ``base_link``.
        current_state (Any): ``float32`` state in ``joint_names`` order.
        joint_names (Sequence[str]): 16-axis or 20-axis joint layout.
        instruction (Any): Non-empty task text.
        extra_cameras (dict | None): Wrist cameras as
            ``name -> (color, depth, intrinsic, ref_to_cam)``.
        fk_joint_state (Any): Optional 1-D unpredicted waist positions.
        remaining_actions (Any): Optional RTC prefix in ``joint_names``
            order.
        delay_horizon (Any): RTC delay; requires ``remaining_actions``.
        contract (HcTjModelContract | None): Deployed processor layout to
            enforce. ``None`` skips model-specific checks.

    Returns:
        HcTjInferenceRequest: Normalized request.

    Raises:
        ProtocolError: If any field violates the wire or model contract.
    """
    cameras = {
        "head": _validate_camera_observation(
            "head",
            color_raw=head_color,
            depth_raw=head_depth,
            intrinsic_raw=head_intrinsic_mat,
            ref_to_cam_raw=head_ref_to_cam_mat,
            ref_to_cam_name="zhi_to_eye",
        )
    }
    for cam_name, (c_raw, d_raw, k_raw, r2c_raw) in (
        extra_cameras or {}
    ).items():
        if not cam_name or cam_name == "head":
            raise ProtocolError(f"invalid extra camera name: {cam_name!r}")
        cameras[cam_name] = _validate_camera_observation(
            cam_name,
            color_raw=c_raw,
            depth_raw=d_raw,
            intrinsic_raw=k_raw,
            ref_to_cam_raw=r2c_raw,
            ref_to_cam_name=f"{cam_name}_extrinsic",
        )
    normalized_joints = tuple(joint_names)
    if normalized_joints not in _VALID_PROTOCOL_JOINT_LAYOUTS:
        raise ProtocolError(
            "joint_names must match a supported HC-TJ/X1L layout: "
            + json.dumps(
                [list(item) for item in _VALID_PROTOCOL_JOINT_LAYOUTS]
            )
        )
    state = _array(
        current_state,
        name="current_state",
        shape=(len(normalized_joints),),
        dtype=np.dtype("float32"),
    )
    fk_state = None
    if fk_joint_state is not None:
        fk_state = _array(
            fk_joint_state,
            name="fk_joint_state",
            shape=(None,),
            dtype=(np.dtype("float32"), np.dtype("float64")),
        ).astype(np.float32)
    if contract is not None:
        _check_model_contract(contract, cameras, normalized_joints, fk_state)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ProtocolError("instruction must be a non-empty string")

    remaining = None
    delay = None
    if remaining_actions is not None:
        remaining = _array(
            remaining_actions,
            name="remaining_actions",
            shape=(None, len(normalized_joints)),
            dtype=np.dtype("float32"),
        )
        if remaining.shape[0] > ACTION_HORIZON:
            raise ProtocolError(
                f"remaining_actions may contain at most {ACTION_HORIZON} steps"
            )
        if isinstance(delay_horizon, bool) or not isinstance(
            delay_horizon, int
        ):
            raise ProtocolError("delay_horizon must be an integer")
        if not 0 <= delay_horizon <= remaining.shape[0]:
            raise ProtocolError(
                "delay_horizon exceeds the remaining action length"
            )
        delay = delay_horizon
    elif delay_horizon not in (None, 0):
        raise ProtocolError(
            "delay_horizon is only valid when remaining_actions is provided"
        )

    return HcTjInferenceRequest(
        cameras=cameras,
        current_state=state,
        instruction=instruction.strip(),
        joint_names=normalized_joints,
        fk_joint_state=fk_state,
        remaining_actions=remaining,
        delay_horizon=delay,
    )


def validate_inference_response(
    payload: Any,
    *,
    expected_joint_names: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Validate a v1/v2 JSON response and return its native 30 Hz actions."""
    if not isinstance(payload, dict):
        raise ProtocolError("response must be a JSON object")
    response_joints = tuple(payload.get("joint_names", ()))
    if expected_joint_names is not None:
        if response_joints != expected_joint_names:
            raise ProtocolError(
                "response joint_names do not match expected profile order"
            )
    elif response_joints not in _VALID_PROTOCOL_JOINT_LAYOUTS:
        raise ProtocolError("response joint_names do not match HC-TJ order")
    if payload.get("action_hz") != ACTION_HZ:
        raise ProtocolError(f"response action_hz must be {ACTION_HZ}")
    try:
        actions = np.asarray(payload["actions"], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolError(
            "response actions are missing or invalid"
        ) from error
    joint_dim = len(response_joints)
    if (
        actions.ndim != 2
        or actions.shape[1] != joint_dim
        or not 0 < actions.shape[0] <= ACTION_HORIZON
        or not np.all(np.isfinite(actions))
    ):
        raise ProtocolError(
            "response actions must be finite "
            f"[1..{ACTION_HORIZON},{joint_dim}]"
        )
    if payload.get("action_horizon") != actions.shape[0]:
        raise ProtocolError("response action_horizon does not match actions")
    inference_ms = payload.get("inference_ms")
    if (
        isinstance(inference_ms, bool)
        or not isinstance(inference_ms, (int, float))
        or not math.isfinite(inference_ms)
        or inference_ms < 0
    ):
        raise ProtocolError(
            "response inference_ms must be finite and non-negative"
        )
    return actions


def trim_elapsed_actions(
    actions: np.ndarray, elapsed_seconds: float, action_hz: int = ACTION_HZ
) -> np.ndarray:
    """Drop every model step whose execution interval has already elapsed."""
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("elapsed_seconds must be finite and non-negative")
    if action_hz <= 0:
        raise ValueError("action_hz must be positive")
    action_array = np.asarray(actions)
    if action_array.ndim != 2:
        raise ValueError("actions must be a two-dimensional array")
    expired_steps = int(math.floor(elapsed_seconds * action_hz + 1e-12))
    return action_array[min(expired_steps, len(action_array)) :]


def interpolate_actions(
    actions: np.ndarray,
    *,
    source_hz: int = ACTION_HZ,
    target_hz: int = 100,
) -> np.ndarray:
    """Linearly resample an action chunk while preserving its full duration."""
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or len(values) == 0 or not np.all(np.isfinite(values)):
        raise ValueError("actions must be a non-empty finite 2-D array")
    if source_hz <= 0 or target_hz <= 0:
        raise ValueError("source_hz and target_hz must be positive")
    output_steps = int(math.ceil(len(values) * target_hz / source_hz))
    source_times = np.arange(len(values), dtype=np.float64) / source_hz
    target_times = np.arange(output_steps, dtype=np.float64) / target_hz
    return np.stack(
        [
            np.interp(target_times, source_times, values[:, joint])
            for joint in range(values.shape[1])
        ],
        axis=1,
    ).astype(np.float32)


def sample_actions(
    actions: np.ndarray, times: np.ndarray, *, source_hz: float = ACTION_HZ
) -> np.ndarray:
    """Sample a trajectory at fractional seconds, holding its endpoints.

    Return a new array with one row per time. The last action owns one full
    source period; callers decide when that duration has expired.
    """
    values = np.asarray(actions)
    times = np.asarray(times, dtype=np.float64)
    if (
        values.ndim != 2
        or not len(values)
        or not np.all(np.isfinite(values))
        or times.ndim != 1
        or not np.all(np.isfinite(times))
        or not math.isfinite(source_hz)
        or source_hz <= 0
    ):
        raise ValueError(
            "finite actions, times and positive source_hz required"
        )
    indices = np.clip(times * source_hz, 0, len(values) - 1)
    lower = indices.astype(np.int64)
    upper = np.minimum(lower + 1, len(values) - 1)
    weight = (indices - lower)[:, None]
    return ((1 - weight) * values[lower] + weight * values[upper]).astype(
        np.result_type(values.dtype, np.float32)
    )


def arm_actions(actions: np.ndarray) -> np.ndarray:
    """Slice 16-axis or 20-axis actions into right-then-left arm commands."""
    values = np.asarray(actions)
    if values.shape[-1:] not in (
        (len(HC_TJ_JOINT_NAMES),),
        (len(X1L_JOINT_NAMES),),
    ):
        raise ValueError(
            "HC-TJ actions must have a final dimension of 16 or 20"
        )
    return np.concatenate((values[..., :7], values[..., 8:15]), axis=-1)


def hand_command(
    side: str, closure: float
) -> tuple[tuple[str, ...], np.ndarray]:
    """Map closure to the OmniHand driver's calibrated open/fist poses.

    The joint-space endpoints are the inverse of HC_X1's ``FingerMapping``
    for ``vrTriggerOpenMotorPos`` and ``vrTriggerFistMotorPos``.  They avoid
    driving every finger to its mechanical mapping limit at closure 1.
    """
    value = float(np.clip(closure, 0.0, 1.0))
    if side == "right":
        return RIGHT_HAND_JOINT_NAMES, (
            RIGHT_HAND_OPEN + value * (RIGHT_HAND_CLOSED - RIGHT_HAND_OPEN)
        )
    if side == "left":
        return LEFT_HAND_JOINT_NAMES, (
            LEFT_HAND_OPEN + value * (LEFT_HAND_CLOSED - LEFT_HAND_OPEN)
        )
    raise ValueError("side must be 'right' or 'left'")


def hand_command_with_binary(
    side: str, closure: float, *, threshold: float = 0.5
) -> tuple[tuple[str, ...], np.ndarray]:
    """Map closure to ten finger positions followed by ``gripper_bin``."""
    if not math.isfinite(closure):
        raise ValueError("hand closure must be finite")
    clipped = float(np.clip(closure, 0.0, 1.0))
    names, positions = hand_command(side, clipped)
    return (
        (*names, HAND_BINARY_JOINT_NAME),
        np.append(positions, float(clipped >= threshold)),
    )


def gripper_hand_command(
    closure: float, *, threshold: float = 0.5
) -> tuple[tuple[str, ...], np.ndarray]:
    """Build ``('gripper', 'gripper_bin')`` hand JointState payload."""
    if not math.isfinite(closure):
        raise ValueError("hand closure must be finite")
    clipped = float(np.clip(closure, 0.0, 1.0))
    return (
        ("gripper", HAND_BINARY_JOINT_NAME),
        np.asarray([clipped, float(clipped >= threshold)], dtype=np.float64),
    )


def project_joint_positions(
    names: Sequence[str],
    positions: Sequence[float],
    selected: tuple[str, ...],
    *,
    exact_order: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Validate a ROS ``JointState`` sample and project ``selected`` joints.

    When ``exact_order`` is provided, ``names`` must match it positionally.
    Otherwise, ``selected`` joints are extracted by name after rejecting
    duplicate names, missing joints, length mismatches, or non-finite values.
    """
    name_tuple = tuple(names)
    if exact_order is not None and name_tuple != exact_order:
        raise ValueError(
            "joint feedback order does not match expected profile layout"
        )
    raw = np.asarray(positions, dtype=np.float64)
    if raw.ndim != 1 or len(raw) != len(name_tuple):
        raise ValueError("joint feedback positions must match joint names")
    indices = {name: index for index, name in enumerate(name_tuple)}
    if len(indices) != len(name_tuple) or not set(selected) <= indices.keys():
        raise ValueError(
            f"joint feedback duplicate or missing required joints: {selected}"
        )
    projected = raw[[indices[name] for name in selected]]
    if not np.all(np.isfinite(projected)):
        raise ValueError("joint feedback must be finite")
    return projected


def load_joint_limits(
    urdf_path: str | Path,
    joint_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Load lower and upper limits for ``joint_names`` from ``urdf_path``."""
    root = ET.parse(urdf_path).getroot()
    limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is not None and {"lower", "upper"} <= limit.attrib.keys():
            limits[joint.attrib["name"]] = (
                float(limit.attrib["lower"]),
                float(limit.attrib["upper"]),
            )
    missing = [name for name in joint_names if name not in limits]
    if missing:
        raise ValueError(f"HC-TJ URDF is missing joint limits: {missing}")
    lower, upper = zip(*(limits[name] for name in joint_names), strict=True)
    return np.asarray(lower), np.asarray(upper)


def load_arm_joint_limits(
    urdf_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load lower and upper limits for the canonical 14 arm joints."""
    return load_joint_limits(urdf_path, ARM_JOINT_NAMES)


def body_command_targets(
    actions: np.ndarray, *, include_waist: bool = False
) -> np.ndarray:
    """Slice model actions into limiter targets.

    Args:
        actions (np.ndarray): ``[..., 16]`` or ``[..., 20]`` model actions in
            :data:`HC_TJ_JOINT_NAMES` / :data:`X1L_JOINT_NAMES` order.
        include_waist (bool, optional): Append the predicted waist joints
            (``actions[..., 16:]``) after the 14 arm joints. Default is
            ``False``.

    Returns:
        np.ndarray: ``[..., 14]`` arm targets, or ``[..., 14 + W]`` arm and
        waist targets.
    """
    arm = arm_actions(actions)
    if not include_waist:
        return arm
    values = np.asarray(actions)
    if values.shape[-1] <= len(HC_TJ_JOINT_NAMES):
        raise ValueError("include_waist requires 20-axis actions")
    return np.concatenate((arm, values[..., len(HC_TJ_JOINT_NAMES) :]), -1)


def validate_action_chunk(
    actions: np.ndarray,
    feedback_arm: np.ndarray,
    *,
    first_point_jump_rad: float = 0.10,
    action_dim: int = len(HC_TJ_JOINT_NAMES),
) -> None:
    """Reject empty, non-finite, or discontinuous action chunks before use.

    ``feedback_arm`` has 14 arm positions, or 14 arm positions followed by
    the predicted waist positions; the first action's matching targets must
    stay within ``first_point_jump_rad`` of it.
    """
    values = np.asarray(actions)
    feedback = np.asarray(feedback_arm)
    if values.ndim != 2 or values.shape[1] != action_dim or len(values) == 0:
        raise ValueError(
            f"action chunk must have shape [N,{action_dim}] with N > 0"
        )
    include_waist = feedback.shape != (len(ARM_JOINT_NAMES),)
    expected = len(ARM_JOINT_NAMES) + (
        action_dim - len(HC_TJ_JOINT_NAMES) if include_waist else 0
    )
    if feedback.shape != (expected,) or (
        include_waist and action_dim <= len(HC_TJ_JOINT_NAMES)
    ):
        raise ValueError(
            "feedback_arm must have shape [14] or [14 + predicted waist]"
        )
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(feedback)):
        raise ValueError("action chunk and feedback must be finite")
    target = body_command_targets(values[0], include_waist=include_waist)
    deltas = np.abs(target - feedback)
    axis = int(np.argmax(deltas))
    jump = float(deltas[axis])
    if jump > first_point_jump_rad:
        joint = (
            ARM_JOINT_NAMES[axis]
            if axis < len(ARM_JOINT_NAMES)
            else f"waist[{axis - len(ARM_JOINT_NAMES)}]"
        )
        raise ActionDiscontinuityError(
            f"first action jumps {jump:.6f} rad from feedback; "
            f"limit is {first_point_jump_rad:.6f} rad; "
            f"joint={joint} "
            f"target_rad={target[axis]:.6f} feedback_rad={feedback[axis]:.6f}"
        )


@dataclass(slots=True)
class ArmCommandLimiter:
    """Limit successive body commands, retaining state across chunks.

    The joint count follows ``lower``/``upper``: 14 arm joints by default,
    or 14 arm joints followed by the predicted waist joints for X1L 20-DoF
    control. Call ``reset`` only when initializing or explicitly
    resynchronizing a control session. Optional acceleration limiting retains
    command velocity; hard position and displacement bounds take priority
    over acceleration. An abruptly moved target can require braking past that
    target.
    """

    lower: np.ndarray
    upper: np.ndarray
    max_velocity_rad_s: float = 0.25
    previous_command: np.ndarray | None = None
    position_clipped: int = 0
    velocity_clipped: int = 0
    max_clip_rad: float = 0.0
    max_acceleration_rad_s2: float | None = None
    previous_command_velocity: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.lower = np.asarray(self.lower, dtype=np.float64)
        self.upper = np.asarray(self.upper, dtype=np.float64)
        if (
            self.lower.ndim != 1
            or self.lower.shape != self.upper.shape
            or self.lower.shape[0] < len(ARM_JOINT_NAMES)
        ):
            raise ValueError(
                "joint limits must be matching 1-D arrays covering at least "
                "the 14 arm joints"
            )
        if np.any(self.lower > self.upper):
            raise ValueError("arm lower limits must not exceed upper limits")
        if self.max_velocity_rad_s <= 0:
            raise ValueError("max_velocity_rad_s must be positive")
        if self.max_acceleration_rad_s2 is not None and (
            not math.isfinite(self.max_acceleration_rad_s2)
            or self.max_acceleration_rad_s2 <= 0
        ):
            raise ValueError(
                "max_acceleration_rad_s2 must be finite and positive"
            )
        self.previous_command_velocity = np.zeros(self.dim)

    @property
    def dim(self) -> int:
        """Return the number of limited joints."""
        return int(self.lower.shape[0])

    def reset(self, feedback_arm: np.ndarray) -> None:
        """Start rate limiting from the latest measured joint positions."""
        feedback = np.asarray(feedback_arm, dtype=np.float64)
        if feedback.shape != (self.dim,) or not np.all(np.isfinite(feedback)):
            raise ValueError(
                f"feedback_arm must be finite with shape [{self.dim}]"
            )
        self.previous_command = np.clip(feedback, self.lower, self.upper)
        self.previous_command_velocity = np.zeros(self.dim)

    def step(
        self,
        target_arm: np.ndarray,
        period_seconds: float,
        *,
        max_step_seconds: float | None = None,
    ) -> np.ndarray:
        """Advance using actual elapsed time and retain realized velocity.

        ``max_step_seconds`` optionally caps displacement to that duration at
        maximum velocity. After a stalled callback this hard cap can require
        braking faster than the acceleration bound; the next step accelerates
        from the velocity realized over ``period_seconds``, not the cap time.
        """
        if self.previous_command is None:
            raise RuntimeError("reset() must be called before step()")
        target = np.asarray(target_arm, dtype=np.float64)
        if target.shape != (self.dim,) or not np.all(np.isfinite(target)):
            raise ValueError(
                f"target_arm must be finite with shape [{self.dim}]"
            )
        if not math.isfinite(period_seconds) or period_seconds <= 0:
            raise ValueError("period_seconds must be finite and positive")
        if max_step_seconds is not None and (
            not math.isfinite(max_step_seconds) or max_step_seconds <= 0
        ):
            raise ValueError("max_step_seconds must be finite and positive")
        bounded = np.clip(target, self.lower, self.upper)
        max_delta = self.max_velocity_rad_s * period_seconds
        command = self.previous_command + np.clip(
            bounded - self.previous_command, -max_delta, max_delta
        )
        if self.max_acceleration_rad_s2 is not None:
            acceleration = self.max_acceleration_rad_s2
            error = bounded - self.previous_command
            # Reserve this step's travel before braking to a stationary target.
            half_step = acceleration * period_seconds / 2
            braking_speed = (
                np.sqrt(2 * acceleration * np.abs(error) + half_step**2)
                - half_step
            )
            desired_velocity = np.sign(error) * np.minimum(
                np.minimum(np.abs(error) / period_seconds, braking_speed),
                self.max_velocity_rad_s,
            )
            velocity = self.previous_command_velocity + np.clip(
                desired_velocity - self.previous_command_velocity,
                -acceleration * period_seconds,
                acceleration * period_seconds,
            )
            command = np.clip(
                self.previous_command + velocity * period_seconds,
                self.lower,
                self.upper,
            )
        if max_step_seconds is not None:
            step_limit = self.max_velocity_rad_s * max_step_seconds
            command = self.previous_command + np.clip(
                command - self.previous_command, -step_limit, step_limit
            )
        self.previous_command_velocity = (
            command - self.previous_command
        ) / period_seconds
        self.position_clipped += int(np.any(np.abs(target - bounded) > 1e-9))
        self.velocity_clipped += int(np.any(np.abs(bounded - command) > 1e-9))
        self.max_clip_rad = max(
            self.max_clip_rad, float(np.max(np.abs(target - command)))
        )
        self.previous_command = command
        return command.copy()


def nearest_timed_value(
    values: Sequence[TimedValue],
    target_ns: int,
    tolerance_ns: int,
    *,
    stream_name: str = "observation",
) -> TimedValue:
    """Return the nearest sample, preferring the earlier on ties.

    ``stream_name`` labels synchronization errors. Out-of-tolerance errors
    include the signed sample-minus-target offset and the permitted offset
    in milliseconds; timestamp matching and tolerance enforcement are exact.
    """
    if not values:
        raise ValueError(f"cannot synchronize an empty {stream_name} stream")
    selected = min(
        values,
        key=lambda item: (
            abs(item.timestamp_ns - target_ns),
            item.timestamp_ns,
        ),
    )
    if abs(selected.timestamp_ns - target_ns) > tolerance_ns:
        raise ValueError(
            f"nearest {stream_name} is outside synchronization tolerance: "
            f"delta_ms={(selected.timestamp_ns - target_ns) / 1e6:+.3f}, "
            f"tolerance_ms={tolerance_ns / 1e6:.3f}"
        )
    return selected


def _axis_angle_transform(
    xyz: tuple[float, float, float],
    axis: tuple[float, float, float],
    angle: float,
) -> np.ndarray:
    if not math.isfinite(angle):
        raise ValueError("joint angle must be finite")
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 1e-12:
        raise ValueError("joint axis must be non-zero")
    x, y, z = ax / norm, ay / norm, az / norm
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def base_to_zhi_transform(
    leg_1: float, leg_2: float, zhi: float
) -> np.ndarray:
    """Compute exact X1 URDF ``base_link -> zhi_Link`` transform."""
    t1 = _axis_angle_transform(
        (0.14903, -0.072533, 0.347), (0.0, -1.0, 0.0), float(leg_1)
    )
    t2 = _axis_angle_transform(
        (0.0026826, 0.00018389, 0.37383), (0.0, 1.0, 0.0), float(leg_2)
    )
    t3 = _axis_angle_transform(
        (0.0, -0.0066, 0.35), (0.0, 1.0, 0.0), float(zhi)
    )
    return t1 @ t2 @ t3


def parse_camera_info_msg(message: Any) -> np.ndarray:
    """Parse ``sensor_msgs/msg/CameraInfo`` into a 4x4 RGB intrinsic matrix."""
    try:
        width = int(message.width)
        height = int(message.height)
        if width <= 0 or height <= 0:
            raise ValueError("CameraInfo width/height must be positive")
        k = np.asarray(list(message.k), dtype=np.float64)
        d = np.asarray(list(message.d), dtype=np.float64)
        if k.shape != (9,) or not np.all(np.isfinite(k)):
            raise ValueError("CameraInfo K must have 9 finite numbers")
        if not np.all(np.isfinite(d)):
            raise ValueError("CameraInfo D must be finite")
        fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
        if min(fx, fy) <= 0.0:
            raise ValueError("CameraInfo focal lengths must be positive")
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid CameraInfo message: {error}") from error
    intrinsic = np.eye(4, dtype=np.float64)
    intrinsic[0, 0], intrinsic[1, 1] = fx, fy
    intrinsic[0, 2], intrinsic[1, 2] = cx, cy
    return intrinsic


def _parse_transform_stamped_matrix(
    message: Any,
) -> tuple[str, np.ndarray]:
    """Return ``(header.frame_id, child_to_parent_mat)`` of a transform."""
    try:
        frame_id = str(message.header.frame_id).strip()
        tr = message.transform.translation
        rot = message.transform.rotation
        translation = np.asarray([tr.x, tr.y, tr.z], dtype=np.float64)
        quat_xyzw = np.asarray([rot.x, rot.y, rot.z, rot.w], dtype=np.float64)
        if not np.all(np.isfinite(translation)) or not np.all(
            np.isfinite(quat_xyzw)
        ):
            raise ValueError("translation/rotation must be finite")
        norm = float(np.linalg.norm(quat_xyzw))
        if not math.isclose(norm, 1.0, abs_tol=1e-5):
            raise ValueError("transform quaternion must be normalized")
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            f"invalid TransformStamped extrinsics: {error}"
        ) from error
    return frame_id, _pose_matrix(translation, quat_xyzw / norm)


def _pose_matrix(translation: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Build a 4x4 child-to-parent matrix from a unit xyzw quaternion."""
    x, y, z, w = quat_xyzw
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    mat[:3, 3] = translation
    return mat


def x1_camera_to_zhi_transform(
    message: Any,
    waist_positions: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Resolve an X1 ``TransformStamped`` pose into camera-to-``zhi_Link``.

    Returned 4x4 matrix maps camera coordinates into ``zhi_Link`` (matching
    ``BatchFrameTransform(parent_frame_id='zhi_Link', ...)``). A
    ``base_link`` pose needs the measured ``(leg_1, leg_2, zhi)`` positions.
    The signature matches ``CameraProfile.stamped_pose``.
    """
    frame_id, cam_to_parent = _parse_transform_stamped_matrix(message)
    if frame_id == "zhi_Link":
        return cam_to_parent
    if frame_id == "base_link":
        if waist_positions is None or len(waist_positions) != 3:
            raise ValueError(
                "waist_positions (leg_1, leg_2, zhi) required for "
                "base_link extrinsics"
            )
        zhi_to_base = base_to_zhi_transform(*waist_positions)
        return np.linalg.inv(zhi_to_base) @ cam_to_parent
    raise ValueError(
        f"unsupported extrinsics frame_id {frame_id!r}; "
        "expected 'base_link' or 'zhi_Link'"
    )


def camera_to_base_transform(
    message: Any, waist_positions: tuple[float, ...] | None = None
) -> np.ndarray:
    """Parse a ``TransformStamped`` camera extrinsics pose in ``base_link``.

    Returned 4x4 matrix maps camera optical coordinates into ``base_link``
    (matching ``BatchFrameTransform(parent_frame_id='base_link', ...)``).
    ``waist_positions`` is ignored; it exists so the function matches
    ``CameraProfile.stamped_pose``.
    """
    del waist_positions
    frame_id, cam_to_parent = _parse_transform_stamped_matrix(message)
    if frame_id != "base_link":
        raise ValueError(
            f"unsupported extrinsics frame_id {frame_id!r}; "
            "expected 'base_link'"
        )
    return cam_to_parent


def parse_camera_calibration(
    payload: str | dict[str, Any], *, camera_name: str = "eye"
) -> np.ndarray:
    """Parse ``hc_camera_calibration/v1`` into a 4x4 RGB intrinsic matrix."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    try:
        if data["schema"] != "hc_camera_calibration/v1":
            raise ValueError("unsupported schema")
        if data["camera"] != camera_name:
            raise ValueError(f"camera must be {camera_name!r}")
        color = data["resolution"]["color"]
        depth = data["resolution"]["depth"]
        if (color["width"], color["height"]) != (
            depth["width"],
            depth["height"],
        ):
            raise ValueError("RGB and depth resolutions must match")
        rgb = data["rgb"]
        values = np.asarray(
            [rgb["fx"], rgb["fy"], rgb["cx"], rgb["cy"]],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or min(values[:2]) <= 0:
            raise ValueError("RGB intrinsic is invalid")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"invalid hc_camera_calibration/v1 payload: {error}"
        ) from error
    intrinsic = np.eye(4, dtype=np.float64)
    intrinsic[0, 0], intrinsic[1, 1] = values[:2]
    intrinsic[0, 2], intrinsic[1, 2] = values[2:]
    return intrinsic


def parse_robot_camera_extrinsics(
    payload: str | dict[str, Any],
    *,
    reference_frame: str = "zhi_Link",
    child_frame: str = "camera_head",
) -> np.ndarray:
    """Parse static JSON camera pose into reference-to-camera (world2cam).

    The JSON transform describes ``child_frame`` in ``reference_frame``
    coordinates (camera-to-reference), so its inverse maps vectors from
    ``reference_frame`` into the camera frame.
    """
    data = json.loads(payload) if isinstance(payload, str) else payload
    try:
        if data["schema"] != "hc_robot_camera_extrinsics/v1":
            raise ValueError("unsupported schema")
        if data["common_frame"] != reference_frame:
            raise ValueError(f"common_frame must be {reference_frame!r}")
        matches = [
            item
            for item in data["transforms"]
            if item.get("parent_frame") == reference_frame
            and item.get("child_frame") == child_frame
        ]
        if len(matches) != 1:
            raise ValueError(
                f"exactly one {reference_frame} -> {child_frame} entry "
                "is required"
            )
        translation = np.asarray(matches[0]["translation_m"], dtype=np.float64)
        quat_xyzw = np.asarray(matches[0]["rotation_xyzw"], dtype=np.float64)
        if translation.shape != (3,) or quat_xyzw.shape != (4,):
            raise ValueError("translation/quaternion shape is invalid")
        if not np.all(np.isfinite(translation)) or not np.all(
            np.isfinite(quat_xyzw)
        ):
            raise ValueError("translation/quaternion must be finite")
        norm = float(np.linalg.norm(quat_xyzw))
        if not math.isclose(norm, 1.0, abs_tol=1e-5):
            raise ValueError("camera quaternion must be normalized")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"invalid hc_robot_camera_extrinsics/v1 payload: {error}"
        ) from error
    return np.linalg.inv(_pose_matrix(translation, quat_xyzw / norm))
