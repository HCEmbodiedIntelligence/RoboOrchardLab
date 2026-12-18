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

"""Run asynchronous HoloBrain inference against the HC-TJ ROS 2 robot."""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import threading
import time
import uuid
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import numpy as np
import requests

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
try:
    sys.path.remove(str(_REPOSITORY_ROOT))
except ValueError:
    pass
sys.path.insert(0, str(_REPOSITORY_ROOT))

from projects.holobrain.configs.hc_tj_mcap_profiles import (  # noqa: E402
    CAMERA_INFO,
    LIVE_ROBOT_PROFILES,
    TRANSFORM_STAMPED,
    X1_REAL,
    RobotProfile,
)
from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    ACTION_HZ,
    ARM_JOINT_NAMES,
    HC_TJ_JOINT_NAMES,
    ActionDiscontinuityError,
    ArmCommandLimiter,
    TimedValue,
    body_command_targets,
    load_arm_joint_limits,
    load_joint_limits,
    nearest_timed_value,
    parse_camera_calibration,
    parse_camera_info_msg,
    parse_robot_camera_extrinsics,
    project_joint_positions,
    sample_actions,
    trim_elapsed_actions,
    validate_action_chunk,
    validate_inference_response,
)
from projects.holobrain.scripts.hc_tj_control import (  # noqa: E402
    MOTION_LIMIT_KEYS,
    ControlRelay,
    MotionLimits,
    RobotControlGate,
)

__all__ = [
    "HC_TJ_JOINT_NAMES",
    "HcTjAsyncClientConfig",
    "MotionLimits",
    "OFFLINE_MOTION_LIMITS",
    "ObservationBuffer",
    "main",
]

_RESET_POSITION_TOLERANCE_RAD = 0.02
_MAX_CONSECUTIVE_DAGGER_JUMPS = 3
_COMPETING_PUBLISHER_CHECK_INTERVAL_S = 0.1

OFFLINE_MOTION_LIMITS = MotionLimits(
    first_point_jump_rad=4.0,
    max_target_error_rad=0.30,
    max_arm_velocity_rad_s=10.0,
    max_arm_acceleration_rad_s2=3.0,
)
"""Local limits used only without the downstream HC control service.

Dry-run, offline replay, and simulation (``enable_dagger=False``) start
with these; ``max_target_error_rad`` is unused there because tracking
protection is DAgger-only. DAgger control ignores them and waits for
``ownership["motion_limits"]``.
"""


class _FeedbackTimingError(ValueError):
    """Timing violation requiring stable feedback and fresh human authority."""


@dataclass(frozen=True, slots=True)
class HcTjAsyncClientConfig:
    """Configure the HC-TJ observation, inference, and control boundaries.

    robot_profile supplies ROS topics, message types, body joint layout,
    and hand command format. Arm protection limits (first-point jump,
    target tracking error, velocity, acceleration) are not configured
    here: with enable_dagger they come from the downstream HC control
    service in ``ownership["motion_limits"]`` and command output stays
    blocked until a complete set arrives; otherwise OFFLINE_MOTION_LIMITS
    apply. The first camera supplies the head RGB-D streams used for
    inference.
    ownership_topic overrides the profile's DAgger control-ownership topic
    when explicitly provided.
    Hands use command-derived estimates, including with DAgger.
    predict_waist selects a 20-DoF model that also predicts the profile's
    waist FK joints (X1L); those targets pass through the same command
    limiter and first-point jump check as the arms. Otherwise the measured
    waist is sent as fk_joint_state (X1L 16-DoF) and held on command.
    """

    server_url: str
    instruction: str
    urdf_path: Path
    depth_units_per_meter: float
    enable_control: bool = False
    enable_dagger: bool = False
    control_token: str = ""
    allow_competing_publishers: bool = False
    inference_hz: float = 15.0
    control_hz: float = 100.0
    request_timeout_s: float = 30.0
    camera_timeout_s: float = 1.0
    state_timeout_s: float = 0.6
    latency_ewma_alpha: float = 0.1
    robot_profile: RobotProfile = X1_REAL
    ownership_topic: str = ""
    predict_waist: bool = False

    @property
    def model_joint_names(self) -> tuple[str, ...]:
        """Joint names sent in requests and expected in responses."""
        return self.robot_profile.model_joint_names(self.predict_waist)

    @property
    def fk_joint_names(self) -> tuple[str, ...]:
        """Measured waist joints sent as ``fk_joint_state``."""
        return self.robot_profile.fk_joint_names(self.predict_waist)

    @property
    def limited_joint_count(self) -> int:
        """Arm joints plus predicted waist joints owned by the limiter."""
        return len(ARM_JOINT_NAMES) + (
            len(self.robot_profile.waist_fk_joints)
            if self.predict_waist
            else 0
        )

    def __post_init__(self) -> None:
        if not self.ownership_topic:
            object.__setattr__(
                self, "ownership_topic", self.robot_profile.ownership_topic
            )
        if not self.ownership_topic.strip():
            raise ValueError("ownership_topic must not be empty")
        version = "v2" if self.enable_dagger else "v1"
        if not self.server_url.endswith(f"/hc_tj_async/{version}"):
            raise ValueError(f"server_url must target /hc_tj_async/{version}")
        if self.enable_dagger and len(self.control_token) < 16:
            raise ValueError(
                "DAgger requires a control_token of at least 16 characters"
            )
        if not self.instruction.strip():
            raise ValueError("instruction must not be empty")
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"HC-TJ URDF not found: {self.urdf_path}")
        if self.depth_units_per_meter <= 0:
            raise ValueError(
                "depth_units_per_meter must be explicitly positive"
            )
        if not 0 < self.inference_hz <= 30.0:
            raise ValueError("inference_hz must be in (0, 30]")
        if not math.isfinite(self.control_hz) or (
            self.control_hz <= 0 or self.request_timeout_s <= 0
        ):
            raise ValueError(
                "control_hz and request_timeout_s must be positive"
            )
        if self.camera_timeout_s <= 0 or self.state_timeout_s <= 0:
            raise ValueError("camera and state timeouts must be positive")
        if not 0 < self.latency_ewma_alpha <= 1:
            raise ValueError("latency_ewma_alpha must be in (0, 1]")
        profile = self.robot_profile
        if not profile.cameras:
            raise ValueError("robot_profile must have an RGB-D camera")
        # Raises for profiles without base_link waist FK joints (X1).
        self.robot_profile.model_joint_names(self.predict_waist)
        if profile.waist_fk_joints and profile.control_joints[14:] != (
            profile.waist_fk_joints
        ):
            raise ValueError(
                "robot_profile control_joints must end with waist_joints"
            )
        if (
            profile.control_joints[:14] != ARM_JOINT_NAMES
            or len(set(profile.control_joints)) != len(profile.control_joints)
            or not set(profile.waist_joints) <= set(profile.control_joints)
        ):
            raise ValueError(
                "robot_profile control_joints must lead with the 14 unique "
                "arm joints and include all waist_joints"
            )
        if profile.default_joint_positions is not None:
            posture = np.asarray(
                profile.default_joint_positions, dtype=np.float64
            )
            if posture.shape != (len(profile.control_joints),) or not np.all(
                np.isfinite(posture)
            ):
                raise ValueError(
                    "robot_profile default_joint_positions must match "
                    "control_joints"
                )
        elif self.enable_control and not self.enable_dagger:
            raise ValueError(
                "non-DAgger control requires default_joint_positions "
                "in robot_profile"
            )


class ObservationBuffer:
    """Cache bounded ROS observations and synchronize on head RGB time."""

    def __init__(
        self, capacity: int = 120, *, robot_profile: RobotProfile = X1_REAL
    ) -> None:
        if not robot_profile.cameras:
            raise ValueError("robot_profile must have an RGB-D camera")
        self._lock = threading.Lock()
        self._profile = robot_profile
        self._camera = robot_profile.cameras[0]
        self._cameras = {cam.column: cam for cam in robot_profile.cameras}
        self._joint_dim = len(robot_profile.control_joints)
        self._waist_indices = robot_profile.waist_indices
        self._colors_by_cam: dict[str, deque[TimedValue]] = {
            cam.column: deque(maxlen=capacity) for cam in robot_profile.cameras
        }
        self._depths_by_cam: dict[str, deque[TimedValue]] = {
            cam.column: deque(maxlen=capacity) for cam in robot_profile.cameras
        }
        self._joints: deque[TimedValue] = deque(maxlen=capacity)
        self._intrinsics_by_cam: dict[str, np.ndarray | None] = {
            cam.column: None for cam in robot_profile.cameras
        }
        self._robot_to_cam_by_cam: dict[str, np.ndarray | None] = {
            cam.column: None for cam in robot_profile.cameras
        }
        self._extrinsics_tf_by_cam: dict[str, deque[TimedValue]] = {
            cam.column: deque(maxlen=capacity) for cam in robot_profile.cameras
        }
        self._latest_tf_by_cam: dict[str, Any | None] = {
            cam.column: None for cam in robot_profile.cameras
        }

    def _resolve_camera(self, column: str | None) -> str:
        name = self._camera.column if column is None else column
        if name not in self._cameras:
            raise ValueError(
                f"unknown camera {name!r} for profile {self._profile.name}"
            )
        return name

    def add_color(
        self,
        timestamp_ns: int,
        data: bytes,
        *,
        camera: str | None = None,
    ) -> None:
        """Cache one JPEG payload under its message timestamp."""
        cam = self._resolve_camera(camera)
        with self._lock:
            self._colors_by_cam[cam].append(
                TimedValue(timestamp_ns, bytes(data), time.monotonic())
            )

    def add_depth(
        self,
        timestamp_ns: int,
        data: bytes,
        *,
        camera: str | None = None,
    ) -> None:
        """Cache one 16UC1 PNG payload under its message timestamp."""
        cam = self._resolve_camera(camera)
        with self._lock:
            self._depths_by_cam[cam].append(
                TimedValue(timestamp_ns, bytes(data), time.monotonic())
            )

    def add_joints(self, timestamp_ns: int, positions: np.ndarray) -> None:
        """Cache one projected body-joint feedback sample."""
        values = np.asarray(positions, dtype=np.float64)
        if values.shape != (self._joint_dim,) or not np.all(
            np.isfinite(values)
        ):
            raise ValueError(
                f"joint feedback must be finite with shape [{self._joint_dim}]"
            )
        with self._lock:
            self._joints.append(
                TimedValue(timestamp_ns, values.copy(), time.monotonic())
            )

    def set_calibration(
        self, payload: str, *, camera: str | None = None
    ) -> None:
        """Validate and atomically replace a camera intrinsic matrix."""
        cam_name = self._resolve_camera(camera)
        cam_profile = self._cameras[cam_name]
        value = parse_camera_calibration(
            payload, camera_name=cam_profile.frame_id
        )
        with self._lock:
            self._intrinsics_by_cam[cam_name] = value

    def set_camera_info(
        self, message: Any, *, camera: str | None = None
    ) -> None:
        """Validate and atomically replace intrinsics from CameraInfo."""
        cam_name = self._resolve_camera(camera)
        value = parse_camera_info_msg(message)
        with self._lock:
            self._intrinsics_by_cam[cam_name] = value

    def set_extrinsics(
        self, payload: str, *, camera: str | None = None
    ) -> None:
        """Validate and replace a camera's reference-to-camera transform."""
        cam_name = self._resolve_camera(camera)
        cam_profile = self._cameras[cam_name]
        value = parse_robot_camera_extrinsics(
            payload,
            reference_frame=self._profile.reference_frame,
            child_frame=cam_profile.pose_child,
        )
        with self._lock:
            self._robot_to_cam_by_cam[cam_name] = value
            self._latest_tf_by_cam[cam_name] = None
            self._extrinsics_tf_by_cam[cam_name].clear()

    def set_extrinsics_transform(
        self, message: Any, *, camera: str | None = None
    ) -> None:
        """Validate and cache a TransformStamped extrinsics message."""
        cam_name = self._resolve_camera(camera)
        cam_profile = self._cameras[cam_name]
        stamped_pose = cam_profile.stamped_pose
        if stamped_pose is None:
            raise ValueError(
                f"profile {self._profile.name} camera {cam_name!r} does not "
                "configure TransformStamped extrinsics"
            )
        header = getattr(message, "header", None)
        frame_id = str(getattr(header, "frame_id", "")).strip()
        stamp = getattr(header, "stamp", None)
        stamp_ns = (
            int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
            if stamp is not None
            else 0
        )
        if frame_id == self._profile.reference_frame:
            value = np.linalg.inv(stamped_pose(message, None))
            with self._lock:
                if (
                    cam_profile.effective_extrinsics_tolerance_ns is not None
                    and stamp_ns > 0
                ):
                    self._extrinsics_tf_by_cam[cam_name].append(
                        TimedValue(stamp_ns, value, time.monotonic())
                    )
                self._robot_to_cam_by_cam[cam_name] = value
                self._latest_tf_by_cam[cam_name] = None
        elif (
            self._profile.waist_parent
            and frame_id == self._profile.waist_parent
        ):
            stamped_pose(message, (0.0,) * len(self._waist_indices))
            with self._lock:
                self._latest_tf_by_cam[cam_name] = message
                self._robot_to_cam_by_cam[cam_name] = None
                self._extrinsics_tf_by_cam[cam_name].clear()
        else:
            raise ValueError(
                f"unsupported extrinsics frame_id {frame_id!r} for profile "
                f"{self._profile.name}"
            )

    def _resolve_camera_extrinsic(
        self,
        cam_name: str,
        target_ns: int,
        joints: TimedValue,
    ) -> np.ndarray:
        cam_profile = self._cameras[cam_name]
        tol = cam_profile.effective_extrinsics_tolerance_ns
        tf_queue = self._extrinsics_tf_by_cam[cam_name]
        if tol is not None and tf_queue:
            matched = nearest_timed_value(
                tf_queue,
                target_ns,
                tol,
                stream_name=f"{cam_name}_extrinsics",
            )
            return matched.value.copy()
        latest_tf = self._latest_tf_by_cam[cam_name]
        if latest_tf is not None:
            waist = tuple(
                float(joints.value[index]) for index in self._waist_indices
            )
            return np.linalg.inv(cam_profile.stamped_pose(latest_tf, waist))
        static_mat = self._robot_to_cam_by_cam[cam_name]
        if static_mat is not None:
            return static_mat.copy()
        raise ValueError(f"{cam_name} extrinsics are unavailable")

    def synchronized(
        self,
    ) -> tuple[
        tuple[TimedValue, TimedValue, TimedValue, np.ndarray, np.ndarray],
        dict[str, tuple[TimedValue, TimedValue, np.ndarray, np.ndarray]],
    ]:
        """Return synchronized head snapshot plus any auxiliary cameras."""
        with self._lock:
            head_name = self._camera.column
            head_colors = self._colors_by_cam[head_name]
            head_intrinsic = self._intrinsics_by_cam[head_name]
            if not head_colors or head_intrinsic is None:
                raise ValueError(
                    "color, calibration, or extrinsics are unavailable"
                )
            color = head_colors[-1]
            depth = nearest_timed_value(
                self._depths_by_cam[head_name],
                color.timestamp_ns,
                50_000_000,
                stream_name="depth",
            )
            joints = nearest_timed_value(
                self._joints,
                color.timestamp_ns,
                20_000_000,
                stream_name="joints",
            )
            robot_to_eye = self._resolve_camera_extrinsic(
                head_name, color.timestamp_ns, joints
            )
            extra_cameras: dict[
                str, tuple[TimedValue, TimedValue, np.ndarray, np.ndarray]
            ] = {}
            for cam_profile in self._profile.cameras[1:]:
                cam_name = cam_profile.column
                cam_intrinsic = self._intrinsics_by_cam[cam_name]
                if cam_intrinsic is None:
                    raise ValueError(f"{cam_name} calibration is unavailable")
                cam_color = nearest_timed_value(
                    self._colors_by_cam[cam_name],
                    color.timestamp_ns,
                    50_000_000,
                    stream_name=f"{cam_name}_color",
                )
                cam_depth = nearest_timed_value(
                    self._depths_by_cam[cam_name],
                    cam_color.timestamp_ns,
                    50_000_000,
                    stream_name=f"{cam_name}_depth",
                )
                cam_w2c = self._resolve_camera_extrinsic(
                    cam_name, cam_color.timestamp_ns, joints
                )
                extra_cameras[cam_name] = (
                    cam_color,
                    cam_depth,
                    cam_intrinsic.copy(),
                    cam_w2c,
                )
            return (
                (color, depth, joints, head_intrinsic.copy(), robot_to_eye),
                extra_cameras,
            )

    def latest_joints(self) -> TimedValue:
        """Return an isolated copy of the latest joint feedback."""
        with self._lock:
            if not self._joints:
                raise ValueError("joint feedback is unavailable")
            latest = self._joints[-1]
            return TimedValue(
                latest.timestamp_ns,
                latest.value.copy(),
                latest.received_monotonic_s,
            )


def _timestamp_ns(message: Any) -> int:
    stamp = message.header.stamp
    timestamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    if timestamp_ns <= 0:
        raise ValueError(
            "ROS observations must have a positive header timestamp"
        )
    return timestamp_ns


def _decode_compressed_rgbd(
    cv2: Any,
    label: str,
    color_sample: TimedValue,
    depth_sample: TimedValue,
    depth_units_per_meter: float,
) -> tuple[np.ndarray, np.ndarray]:
    color_image = cv2.imdecode(
        np.frombuffer(color_sample.value, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    depth_raw = cv2.imdecode(
        np.frombuffer(depth_sample.value, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    if color_image is None or depth_raw is None:
        raise ValueError(f"OpenCV could not decode {label} CompressedImage")
    if (
        color_image.dtype != np.uint8
        or color_image.ndim != 3
        or color_image.shape[2] != 3
    ):
        raise ValueError(f"{label} color must decode as uint8 HxWx3")
    if depth_raw.dtype != np.uint16 or depth_raw.ndim != 2:
        raise ValueError(f"{label} depth must decode as 16UC1 PNG")
    depth_m = depth_raw.astype(np.float32) / depth_units_per_meter
    return color_image, depth_m


def _build_request(
    snapshot: tuple[
        TimedValue, TimedValue, TimedValue, np.ndarray, np.ndarray
    ],
    config: HcTjAsyncClientConfig,
    right_hand_observation: float,
    left_hand_observation: float,
    remaining_actions: np.ndarray | None,
    delay_horizon: int,
    extra_cameras: (
        dict[str, tuple[TimedValue, TimedValue, np.ndarray, np.ndarray]] | None
    ) = None,
) -> tuple[dict[str, tuple[str, bytes, str]], dict[str, str]]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "opencv-python is required to decode HC-TJ camera messages"
        ) from error
    color, depth, joints, intrinsic, ref_to_head_mat = snapshot
    color_image, depth_m = _decode_compressed_rgbd(
        cv2, "head", color, depth, config.depth_units_per_meter
    )
    profile = config.robot_profile
    arm_state = np.asarray(joints.value[:14], dtype=np.float32)
    waist_state = np.asarray(
        [joints.value[idx] for idx in profile.waist_indices],
        dtype=np.float32,
    )
    current_parts = [
        arm_state[:7],
        np.asarray([right_hand_observation], dtype=np.float32),
        arm_state[7:],
        np.asarray([left_hand_observation], dtype=np.float32),
    ]
    if config.predict_waist:
        current_parts.append(waist_state)
    current_state = np.concatenate(current_parts)
    arrays: dict[str, np.ndarray] = {
        "head_color": color_image,
        "head_depth": depth_m,
        "head_intrinsic": intrinsic,
        # Historical wire name; carries reference -> head camera (base_link
        # on X1L).
        "zhi_to_eye": ref_to_head_mat,
        "current_state": current_state,
    }
    if config.fk_joint_names:
        arrays["fk_joint_state"] = waist_state
    if extra_cameras:
        for cam_name, (
            cam_color,
            cam_depth,
            cam_intrinsic,
            cam_w2c,
        ) in extra_cameras.items():
            c_img, d_m = _decode_compressed_rgbd(
                cv2,
                cam_name,
                cam_color,
                cam_depth,
                config.depth_units_per_meter,
            )
            arrays[f"{cam_name}_color"] = c_img
            arrays[f"{cam_name}_depth"] = d_m
            arrays[f"{cam_name}_intrinsic"] = cam_intrinsic
            arrays[f"{cam_name}_extrinsic"] = cam_w2c
    if remaining_actions is not None and len(remaining_actions):
        arrays["remaining_actions"] = remaining_actions.astype(np.float32)
    files: dict[str, tuple[str, bytes, str]] = {}
    for name, value in arrays.items():
        payload = BytesIO()
        np.save(payload, value, allow_pickle=False)
        files[name] = (
            f"{name}.npy",
            payload.getvalue(),
            "application/octet-stream",
        )
    form = {
        "joint_names": json.dumps(config.model_joint_names),
        "instruction": config.instruction,
    }
    if extra_cameras:
        form["camera_names"] = json.dumps(
            [cam.column for cam in profile.cameras]
        )
    if "remaining_actions" in arrays:
        form["delay_horizon"] = str(delay_horizon)
    return files, form


def _post_inference(
    config: HcTjAsyncClientConfig,
    files: dict[str, tuple[str, bytes, str]],
    form: dict[str, str],
    *,
    response_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray | None, float]:
    """Post one request and optionally observe its validated response.

    The callback runs in the request worker before returning actions. Its
    exceptions propagate through the normal inference fault handling.
    """
    start = time.monotonic()
    response = requests.post(
        config.server_url,
        files=files,
        data=form,
        timeout=config.request_timeout_s,
        headers=(
            {"Authorization": f"Bearer {config.control_token}"}
            if config.enable_dagger
            else {}
        ),
    )
    elapsed = time.monotonic() - start
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
    payload = response.json()
    if config.enable_dagger:
        if (
            payload.get("status") != "ok"
            or payload.get("actions_allowed") is not True
        ):
            return None, elapsed
        if payload.get("control_window") != form.get(
            "control_window"
        ) or payload.get("control_server") != form.get("control_server"):
            raise ValueError(
                "inference result does not match its execution window"
            )
    actions = validate_inference_response(
        payload,
        expected_joint_names=config.model_joint_names,
    )
    if response_callback is not None:
        response_callback(payload)
        elapsed = time.monotonic() - start
    return actions, elapsed


def _other_publisher_names(
    publisher_infos: list[Any], own_name: str, own_namespace: str
) -> list[str]:
    """Filter this node from ROS publisher endpoint information."""
    return [
        f"{info.node_namespace}/{info.node_name}"
        for info in publisher_infos
        if not (
            info.node_name == own_name and info.node_namespace == own_namespace
        )
    ]


class _HcTjAsyncNode:
    """Own observations, one HTTP request, and safe command publication."""

    def __init__(self, config: HcTjAsyncClientConfig) -> None:
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import String

        node_suffix = uuid.uuid4().hex[:8]
        super().__init__(f"holobrain_hc_tj_async_client_{node_suffix}")
        self._joint_state_type = JointState
        self.config = config
        profile = config.robot_profile
        self.observations = ObservationBuffer(robot_profile=profile)
        lower, upper = load_arm_joint_limits(config.urdf_path)
        if config.predict_waist:
            waist_lower, waist_upper = load_joint_limits(
                config.urdf_path, profile.waist_fk_joints
            )
            lower = np.concatenate((lower, waist_lower))
            upper = np.concatenate((upper, waist_upper))
        # DAgger protection limits are owned by the downstream HC control
        # service (robot middleware ros.intervention) and arrive in
        # ownership["motion_limits"]; output stays blocked until they do.
        # Without that service (dry-run, offline replay, simulation) the
        # local OFFLINE_MOTION_LIMITS apply.
        initial_limits = (
            OFFLINE_MOTION_LIMITS if not config.enable_dagger else None
        )
        bootstrap = initial_limits or OFFLINE_MOTION_LIMITS
        self._motion_limits: MotionLimits | None = None
        self._motion_limits_source = "awaiting_robot_ownership"
        self._motion_limits_warning = ""
        self._tracking_limit_rad: float | None = None
        self.limiter = ArmCommandLimiter(
            lower,
            upper,
            bootstrap.max_arm_velocity_rad_s,
            max_acceleration_rad_s2=bootstrap.max_arm_acceleration_rad_s2,
        )
        self._default_joint_positions = (
            np.asarray(profile.default_joint_positions, dtype=np.float64)
            if not config.enable_dagger
            and profile.default_joint_positions is not None
            else None
        )
        if self._default_joint_positions is not None and (
            np.any(self._default_joint_positions[: len(lower)] < lower)
            or np.any(self._default_joint_positions[: len(lower)] > upper)
        ):
            raise ValueError(
                "default body posture is outside the URDF joint limits"
            )
        self._lock = threading.RLock()
        if initial_limits is not None:
            self._install_motion_limits(
                initial_limits, "local_offline_defaults"
            )
        # One inference plus at most one server-suppressed observation while
        # an invalidated inference is still finishing.
        self._worker = ThreadPoolExecutor(max_workers=2)
        self._future: Future | None = None
        self._discard_future: Future | None = None
        self._future_window = ""
        self._future_started = 0.0
        self._future_observed_s = -math.inf
        self._gate = RobotControlGate()
        self._control_window = self._gate.state()["window_id"]
        self._resume_stamp_ns = 0
        self._replan_cutoff_s = -math.inf
        self._auto_grant: tuple[str, str, int] | None = None
        self._jump_rejections = 0
        self._relay = None
        self._last_request = -math.inf
        self._last_observation_timestamp_ns: int | None = None
        self._latency_ewma: float | None = None
        self._native_actions: np.ndarray | None = None
        self._native_started = 0.0
        self._right_hand_observation = 0.0
        self._left_hand_observation = 0.0
        self._fault: str | None = None
        self._feedback_pause: str | None = None
        self._feedback_stable_since: float | None = None
        self._feedback_last_good: tuple[int, float] | None = None
        self._feedback_manual_grant: tuple[str, str, int] | None = None
        self._feedback_timing: dict[str, Any] = {}
        self._reset_complete = (
            not config.enable_control or config.enable_dagger
        )
        self._diagnostic_counts = Counter()
        self._diagnostic_previous = Counter()
        self._authority_events = deque(maxlen=16)
        self._diagnostic_time = time.monotonic()
        self._last_publish_time: float | None = None
        self._last_publisher_check = -math.inf
        self._publish_gap_max_ms = 0.0
        self._tracking_error_max_rad = 0.0
        self._request_elapsed_ms = 0.0
        self._inference_wait = "startup"
        self._control_wait = "startup"

        latest_reliable = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        latest_best_effort = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        # Retain feedback history for timestamp alignment under DDS delivery
        # bursts; command publishers still keep depth=1.
        joint_feedback_qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        def guard(
            handler: Callable[[Any], None], count_key: str | None = None
        ) -> Callable[[Any], None]:
            def callback(message: Any) -> None:
                if count_key is not None:
                    self._diagnostic_counts[count_key] += 1
                try:
                    handler(message)
                except ValueError as error:
                    self._latch_fault(str(error))

            return callback

        self.create_subscription(
            JointState,
            profile.joint_state,
            self._on_joints,
            joint_feedback_qos,
        )
        for index, cam in enumerate(profile.cameras):
            cam_name = cam.column
            color_key = "color" if index == 0 else f"{cam_name}_color"
            depth_key = "depth" if index == 0 else f"{cam_name}_depth"
            self.create_subscription(
                CompressedImage,
                cam.color,
                guard(
                    lambda msg, c=cam_name: self.observations.add_color(
                        _timestamp_ns(msg), msg.data, camera=c
                    ),
                    color_key,
                ),
                latest_best_effort,
            )
            self.create_subscription(
                CompressedImage,
                cam.depth,
                guard(
                    lambda msg, c=cam_name: self.observations.add_depth(
                        _timestamp_ns(msg), msg.data, camera=c
                    ),
                    depth_key,
                ),
                latest_best_effort,
            )
            if cam.calibration_type == CAMERA_INFO:
                try:
                    from sensor_msgs.msg import CameraInfo
                except ImportError as error:
                    raise RuntimeError(
                        f"{CAMERA_INFO} is required for {cam.calibration}"
                    ) from error
                self.create_subscription(
                    CameraInfo,
                    cam.calibration,
                    guard(
                        lambda msg, c=cam_name: (
                            self.observations.set_camera_info(msg, camera=c)
                        )
                    ),
                    latched,
                )
            else:
                self.create_subscription(
                    String,
                    cam.calibration,
                    guard(
                        lambda msg, c=cam_name: (
                            self.observations.set_calibration(
                                msg.data, camera=c
                            )
                        )
                    ),
                    latched,
                )
            if cam.extrinsics_type == TRANSFORM_STAMPED:
                try:
                    from geometry_msgs.msg import TransformStamped
                except ImportError as error:
                    raise RuntimeError(
                        f"{TRANSFORM_STAMPED} is required for {cam.extrinsics}"
                    ) from error
                extrinsics_qos = (
                    joint_feedback_qos
                    if cam.effective_extrinsics_tolerance_ns is not None
                    else latest_reliable
                )
                self.create_subscription(
                    TransformStamped,
                    cam.extrinsics,
                    guard(
                        lambda msg, c=cam_name: (
                            self.observations.set_extrinsics_transform(
                                msg, camera=c
                            )
                        )
                    ),
                    extrinsics_qos,
                )
            else:
                self.create_subscription(
                    String,
                    cam.extrinsics,
                    guard(
                        lambda msg, c=cam_name: (
                            self.observations.set_extrinsics(
                                msg.data, camera=c
                            )
                        )
                    ),
                    latched,
                )

        if config.enable_dagger:
            self.create_subscription(
                String, config.ownership_topic, self._on_ownership, latched
            )
            self._relay = ControlRelay(
                self._gate.snapshot,
                self._gate.invalidate,
                config.server_url.rsplit("/", 2)[0] + "/hc_tj_control/v1",
                config.control_token,
            )
            self._relay.start()
        self._joint_publisher = None
        self._right_hand_publisher = None
        self._left_hand_publisher = None
        if config.enable_control:
            self._joint_publisher = self.create_publisher(
                JointState, profile.joint_command, latest_reliable
            )
            self._right_hand_publisher = self.create_publisher(
                JointState, profile.right_hand, latest_best_effort
            )
            self._left_hand_publisher = self.create_publisher(
                JointState, profile.left_hand, latest_best_effort
            )
        else:
            self.get_logger().warning(
                "dry-run active: no control publishers were created"
            )
        self.create_timer(0.02, self._inference_tick)
        self.create_timer(1.0 / config.control_hz, self._control_tick)
        self.create_timer(1.0, self._log_diagnostics)
        self.get_logger().info(
            "[motion-limits] "
            + json.dumps(
                {
                    "source": self._motion_limits_source,
                    "active": self._motion_limits_summary(),
                    "ownership_topic": (
                        config.ownership_topic
                        if config.enable_dagger
                        else None
                    ),
                    "control_hz": config.control_hz,
                    "inference_hz": config.inference_hz,
                    "state_timeout_s": config.state_timeout_s,
                    "joint_feedback_qos": {
                        "reliability": "RELIABLE",
                        "depth": joint_feedback_qos.depth,
                    },
                    "arm_lower": lower.tolist(),
                    "arm_upper": upper.tolist(),
                }
            )
        )

    @property
    def fault(self) -> str | None:
        """Return the latched fault reason, if any."""
        with self._lock:
            return self._fault

    @property
    def motion_limits(self) -> MotionLimits | None:
        """Return the active protection limits, or None before DAgger sync."""
        with self._lock:
            return self._motion_limits

    def _window_allowed(self, window: str) -> bool:
        return not self.config.enable_dagger or (
            self._motion_limits is not None
            and self._gate.allows(window)
            and self._relay.ready(window)
        )

    def _latch_fault(self, reason: str) -> None:
        with self._gate.lock:
            with self._lock:
                if self._fault is not None:
                    self._diagnostic_counts["repeated_faults"] += 1
                    return
                self._fault = reason
                self._native_actions = None
            if self.config.enable_dagger:
                self._gate.invalidate("client_fault")
                self._sync_control()
        self.get_logger().error(f"Latched fault; restart required: {reason}")

    def _on_joints(self, message: Any) -> None:
        self._diagnostic_counts["joints"] += 1
        try:
            profile = self.config.robot_profile
            positions = project_joint_positions(
                message.name,
                message.position,
                profile.control_joints,
                exact_order=profile.state_order,
            )
            self.observations.add_joints(_timestamp_ns(message), positions)
        except ValueError as error:
            self._latch_fault(str(error))

    def _on_ownership(self, message: Any) -> None:
        try:
            with self._gate.lock:
                data = json.loads(message.data)
                self._gate.update_ownership(
                    data, self.get_clock().now().nanoseconds
                )
                state = self._gate.state()
                timing = state["timing"]
                if timing.get("valid") is True:
                    self._sync_motion_limits(
                        state["ownership"].get("motion_limits")
                    )
                if (
                    self.config.enable_control
                    and self.config.enable_dagger
                    and self._auto_grant is not None
                    and self._feedback_pause is None
                    and timing.get("valid") is False
                ):
                    # After any AUTO grant, a clock/transport violation must
                    # not silently reopen on the next heartbeat.
                    self._pause_feedback(
                        _FeedbackTimingError(
                            "ownership timestamp outside safety bounds: "
                            + json.dumps(timing)
                        )
                    )
                elif self._feedback_pause is not None:
                    self._poll_feedback_recovery()
                    owner = state["ownership"]
                    grant = (
                        owner.get("controller_instance_id"),
                        owner.get("session_id"),
                        owner.get("epoch"),
                    )
                    incoming = (
                        data.get("controller_instance_id"),
                        data.get("session_id"),
                        data.get("epoch"),
                    )
                    stable = (
                        self._feedback_stable_since is not None
                        and time.monotonic() - self._feedback_stable_since
                        >= 1.0
                    )
                    # Use only the snapshot actually accepted by the gate,
                    # never an out-of-order or stale incoming message.
                    fresh = (
                        timing.get("valid") is True
                        and grant == incoming
                        and owner.get("state") == data.get("state")
                        and owner.get("sequence") == data.get("sequence")
                    )
                    if stable and fresh and owner.get("state") == "MANUAL":
                        self._feedback_manual_grant = grant
                    manual = self._feedback_manual_grant
                    if (
                        stable
                        and fresh
                        and state["allowed"]
                        and manual is not None
                        and grant[:2] == manual[:2]
                        and grant[2] > manual[2]
                    ):
                        self._feedback_pause = None
                        self._feedback_manual_grant = None
                        self._diagnostic_counts["feedback_rearmed"] += 1
                        self.get_logger().info(
                            "Feedback recovered; manual-to-AUTO accepted; "
                            "waiting for fresh observations and actions"
                        )
                    if state["allowed"]:
                        self._gate.invalidate("feedback_recovery")
        except (ValueError, TypeError, KeyError):
            self._gate.invalidate("invalid ownership state")
        self._sync_control()

    def _sync_motion_limits(self, remote: Any) -> None:
        """Adopt protection limits broadcast in ownership["motion_limits"].

        Only complete broadcasts activate; an incomplete one leaves the
        previous limits (or the DAgger output block) in place and is logged
        once per distinct payload.
        """
        limits = MotionLimits.from_mapping(remote)
        if limits is None:
            if remote:
                missing = sorted(
                    key for key in MOTION_LIMIT_KEYS if remote.get(key) is None
                )
                warning = f"incomplete motion_limits; missing {missing}"
                if warning != self._motion_limits_warning:
                    self._motion_limits_warning = warning
                    self.get_logger().warning(f"[motion-limits] {warning}")
            return
        self._motion_limits_warning = ""
        self.apply_motion_limits(limits, source="robot_ownership")

    def apply_motion_limits(
        self, limits: MotionLimits, source: str = "explicit"
    ) -> None:
        """Install protection limits for later chunks and command steps.

        DAgger nodes call this for each ownership update carrying complete
        ``motion_limits``. Offline harnesses (simulation, replay) may call it
        before spinning to replace ``OFFLINE_MOTION_LIMITS``. The limiter
        keeps its retained command velocity; new rate limits apply from the
        next control step and the jump limit from the next accepted chunk.
        """
        if self._install_motion_limits(limits, source):
            self.get_logger().info(
                "[motion-limits-synced] "
                + json.dumps(self._motion_limits_summary())
            )

    def _install_motion_limits(
        self, limits: MotionLimits, source: str
    ) -> bool:
        with self._lock:
            changed = (limits, source) != (
                self._motion_limits,
                self._motion_limits_source,
            )
            self._motion_limits = limits
            self._motion_limits_source = source
            self.limiter.max_velocity_rad_s = limits.max_arm_velocity_rad_s
            self.limiter.max_acceleration_rad_s2 = (
                limits.max_arm_acceleration_rad_s2
            )
            self._tracking_limit_rad = (
                limits.max_target_error_rad
                if self.config.enable_dagger
                else None
            )
            return changed

    def _motion_limits_summary(self) -> dict[str, Any] | None:
        with self._lock:
            limits = self._motion_limits
            if limits is None:
                return None
            return {
                "source": self._motion_limits_source,
                **limits.as_dict(),
                "tracking_limit_rad": self._tracking_limit_rad,
                "step_rad": (
                    limits.max_arm_velocity_rad_s / self.config.control_hz
                ),
            }

    def _clear_trajectory(self) -> None:
        """Drop queued output and RTC history under the action lock."""
        self._native_actions = None
        self._native_started = 0.0
        self._last_publish_time = None
        self._last_publisher_check = -math.inf
        self._latency_ewma = None
        self._resume_stamp_ns = self.get_clock().now().nanoseconds

    def _sync_control(self) -> dict[str, Any]:
        with self._gate.lock:
            state = self._gate.state()
            if state["window_id"] == self._control_window:
                return state
            self._diagnostic_counts["authority_changes"] += 1
            self._authority_events.append(state)
            with self._lock:
                self._clear_trajectory()
                self._replan_cutoff_s = -math.inf
                self._last_request = -math.inf
                self._last_observation_timestamp_ns = None
                self._control_window = state["window_id"]
                if state["allowed"]:
                    owner = state["ownership"]
                    grant = (
                        owner["controller_instance_id"],
                        owner["session_id"],
                        owner["epoch"],
                    )
                    if grant != self._auto_grant:
                        self._auto_grant = grant
                        self._jump_rejections = 0
        return state

    def _remaining_actions(self, now: float) -> np.ndarray | None:
        with self._lock:
            if self._native_actions is None:
                return None
            elapsed = max(0.0, now - self._native_started)
            remaining_s = len(self._native_actions) / ACTION_HZ - elapsed
            if remaining_s <= 0:
                return None
            times = (
                elapsed
                + np.arange(math.ceil(remaining_s * ACTION_HZ)) / ACTION_HZ
            )
            return sample_actions(self._native_actions, times)

    def _check_feedback_freshness(self, sample: TimedValue) -> None:
        """Reject stalled delivery and queued old control feedback."""
        now_ns = self.get_clock().now().nanoseconds
        receive_age = time.monotonic() - sample.received_monotonic_s
        age = (now_ns - sample.timestamp_ns) * 1e-9
        self._feedback_timing = dict(
            source_age_ms=round(age * 1000, 3),
            receive_age_ms=round(receive_age * 1000, 3),
            source_stamp_ns=sample.timestamp_ns,
            client_now_ns=now_ns,
            max_age_ms=self.config.state_timeout_s * 1000,
            max_future_ms=50,
        )
        if receive_age > self.config.state_timeout_s:
            raise _FeedbackTimingError(
                "joint feedback is stale: " + json.dumps(self._feedback_timing)
            )
        if self.config.enable_control and not (
            -0.05 <= age <= self.config.state_timeout_s
        ):
            # Active control requires synchronized robot/client ROS clocks so
            # DDS-queued samples cannot authorize output or reseed the limiter.
            reason = "future" if age < -0.05 else "old"
            raise _FeedbackTimingError(
                f"joint feedback source stamp is stale ({reason}): "
                + json.dumps(self._feedback_timing)
            )

    def _pause_feedback(
        self, error: ValueError, *, reason: str = "feedback_timing"
    ) -> None:
        """Stop output until feedback stabilizes and human rearms AUTO."""
        if not self.config.enable_dagger:
            self._latch_fault(f"control safety failure: {error}")
            return
        with self._gate.lock, self._lock:
            self._feedback_pause = str(error)
            self._feedback_stable_since = None
            self._feedback_last_good = None
            self._feedback_manual_grant = None
            self._gate.invalidate(reason)
            self._sync_control()
            # Invalidate any already-completed pre-fault response waiting to be
            # drained on the next inference tick.
            self._future_window = ""
            self._diagnostic_counts["feedback_pauses"] += 1
            self.get_logger().error(
                f"Feedback paused: {error}; require 1 s stable feedback, "
                "then manual takeover and release to AUTO"
            )

    def _poll_feedback_recovery(self) -> None:
        """Require a progressing stream, not repeated reads of one sample."""
        now = time.monotonic()
        try:
            sample = self.observations.latest_joints()
            self._check_feedback_freshness(sample)
        except ValueError:
            self._feedback_stable_since = None
            self._feedback_last_good = None
            self._feedback_manual_grant = None
            return
        previous = self._feedback_last_good
        if previous is not None and sample.timestamp_ns == previous[0]:
            if now - previous[1] > 0.1:
                self._feedback_stable_since = None
                self._feedback_manual_grant = None
            return
        if (
            previous is None
            or sample.timestamp_ns < previous[0]
            or now - previous[1] > 0.1
        ):
            self._feedback_stable_since = now
            self._feedback_manual_grant = None
        self._feedback_last_good = (sample.timestamp_ns, now)

    def _request_inference(
        self,
        files: dict[str, tuple[str, bytes, str]],
        form: dict[str, str],
    ) -> tuple[np.ndarray | None, float]:
        """Execute HTTP in the worker; subclasses may observe responses."""
        return _post_inference(self.config, files, form)

    def _inference_tick(self) -> None:
        if self._feedback_pause is not None:
            self._inference_wait = "feedback_recovery_requires_manual"
            return
        if self.fault is not None:
            self._inference_wait = "fault"
            return
        self._inference_wait = "ready"
        state = self._sync_control() if self.config.enable_dagger else None
        window = state["window_id"] if state else ""
        allowed = state is None or (
            state["allowed"] and self._relay.ready(window)
        )
        if allowed and self._jump_rejections >= _MAX_CONSECUTIVE_DAGGER_JUMPS:
            self._inference_wait = "awaiting_new_auto_grant_after_jump"
            return
        with self._lock:
            if not self._reset_complete:
                return
        now = time.monotonic()
        if self._discard_future is not None and self._discard_future.done():
            discarded, self._discard_future = self._discard_future, None
            try:
                discarded.result()
            except Exception as error:
                self.get_logger().warning(
                    f"Suppressed observation request failed: {error}"
                )
        if self._future is not None and self._future.done():
            future, self._future = self._future, None
            future_window = self._future_window
            try:
                actions, elapsed = future.result()
                if self._future_started > 0:
                    elapsed = max(elapsed, now - self._future_started)
                self._diagnostic_counts["completed"] += 1
                self._request_elapsed_ms = elapsed * 1000
                if actions is not None and self._window_allowed(future_window):
                    with self._lock:
                        has_trajectory = self._native_actions is not None
                    starting = (
                        self.config.enable_dagger
                        and state["ownership"]["dagger_enabled"]
                        and not has_trajectory
                    )
                    if starting:
                        # Start fresh prediction at point zero, keeping only
                        # its unexpired tail duration.
                        age = max(
                            elapsed,
                            time.monotonic() - self._future_observed_s,
                        )
                        steps = len(trim_elapsed_actions(actions, age))
                        if age >= self.config.camera_timeout_s or steps == 0:
                            self._diagnostic_counts[
                                "expired_start_chunks"
                            ] += 1
                            self._inference_wait = "expired_start_prediction"
                            return
                        entry_chunk, response_index = actions[:steps], 0
                    else:
                        # Keep full native chunk anchored at now - elapsed;
                        # validate only the instantaneous handoff point.
                        steps = len(trim_elapsed_actions(actions, elapsed))
                        if steps == 0:
                            self._diagnostic_counts["chunk_fully_elapsed"] += 1
                            entry_chunk = actions[-1:]
                            response_index = len(actions) - 1
                        else:
                            entry_chunk = sample_actions(
                                actions, np.asarray([elapsed])
                            )
                            response_index = len(actions) - steps
                    feedback_sample = self.observations.latest_joints()
                    self._check_feedback_freshness(feedback_sample)
                    feedback = feedback_sample.value[: self.limiter.dim]
                    include_waist = self.config.predict_waist
                    limits = self.motion_limits
                    if limits is None:
                        # Unreachable while _window_allowed requires limits.
                        return
                    try:
                        validate_action_chunk(
                            entry_chunk,
                            feedback,
                            first_point_jump_rad=limits.first_point_jump_rad,
                            action_dim=len(self.config.model_joint_names),
                        )
                    except ActionDiscontinuityError as error:
                        raw_jump = np.max(
                            np.abs(
                                body_command_targets(
                                    actions[0], include_waist=include_waist
                                )
                                - feedback
                            )
                        )
                        raise ActionDiscontinuityError(
                            f"{error}; response_index={response_index} "
                            f"raw_first_max_delta_rad={raw_jump:.6f} "
                            f"request_ms={elapsed * 1000:.2f}"
                        ) from error
                    with self._gate.lock, self._lock:
                        if not self._window_allowed(future_window):
                            return
                        alpha = self.config.latency_ewma_alpha
                        self._latency_ewma = (
                            elapsed
                            if self._latency_ewma is None
                            else alpha * elapsed
                            + (1 - alpha) * self._latency_ewma
                        )
                        had_trajectory = self._native_actions is not None
                        self._native_actions = (
                            entry_chunk.copy() if starting else actions.copy()
                        )
                        self._native_started = (
                            time.monotonic() if starting else now - elapsed
                        )
                        if not had_trajectory:
                            self.limiter.reset(feedback)
                            self._last_publish_time = None
                            self._diagnostic_counts["limiter_resets"] += 1
                        self._jump_rejections = 0
                        self._diagnostic_counts["chunks_accepted"] += 1
            except _FeedbackTimingError as error:
                self._pause_feedback(error)
                return
            except ActionDiscontinuityError as error:
                with self._gate.lock:
                    if self.config.enable_dagger:
                        if not self._window_allowed(future_window):
                            return
                        if self._gate.state()["ownership"]["dagger_enabled"]:
                            with self._lock:
                                self._clear_trajectory()
                                self._replan_cutoff_s = time.monotonic()
                                self._jump_rejections += 1
                                self._diagnostic_counts[
                                    "jump_chunks_rejected"
                                ] += 1
                            outcome = (
                                "waiting for a new HC AUTO grant"
                                if self._jump_rejections
                                >= _MAX_CONSECUTIVE_DAGGER_JUMPS
                                else "replanning from fresh observations"
                            )
                            self.get_logger().warning(
                                f"Rejected DAgger chunk "
                                f"({self._jump_rejections}/"
                                f"{_MAX_CONSECUTIVE_DAGGER_JUMPS}), "
                                f"{outcome}: {error}"
                            )
                            return
                    self._latch_fault(f"inference/protocol failure: {error}")
                return
            except Exception as error:
                if state is None or self._gate.allows(future_window):
                    if self.config.enable_dagger and isinstance(
                        error, requests.RequestException
                    ):
                        self._gate.invalidate("inference_unavailable")
                        self._sync_control()
                        self.get_logger().warning(
                            f"Inference transport interrupted: {error}"
                        )
                        return
                    self._latch_fault(f"inference/protocol failure: {error}")
                    return

        if self._future is not None and allowed:
            self._inference_wait = "inference_inflight"
            return
        if not allowed and self._discard_future is not None:
            self._inference_wait = "suppressed_observation_inflight"
            return
        now = time.monotonic()
        if now - self._last_request < 1.0 / self.config.inference_hz:
            self._inference_wait = "configured_request_period"
            return
        try:
            snapshot, extra_cameras = self.observations.synchronized()
        except ValueError as error:
            self._inference_wait = "observation_sync: " + str(error)
            return
        observed_items = list(snapshot[:3])
        for cam_obs in extra_cameras.values():
            observed_items.extend(cam_obs[:2])
        if allowed and self.config.enable_dagger:
            cutoff = max(self._gate.resume_started, self._replan_cutoff_s)
            if any(
                item.timestamp_ns <= self._resume_stamp_ns
                or item.received_monotonic_s <= cutoff
                for item in observed_items
            ):
                self._inference_wait = "fresh_observation_after_authority"
                return
        if any(
            now - item.received_monotonic_s > self.config.camera_timeout_s
            for item in (
                snapshot[0],
                *(cam_obs[0] for cam_obs in extra_cameras.values()),
            )
        ):
            self._inference_wait = "camera_stale"
            if allowed and self.config.enable_dagger:
                self._gate.invalidate("camera_unavailable")
                self._sync_control()
            elif allowed:
                self._latch_fault("synchronized camera observation is stale")
            return
        if snapshot[0].timestamp_ns == self._last_observation_timestamp_ns:
            self._inference_wait = "duplicate_camera_frame"
            return
        remaining = self._remaining_actions(now) if allowed else None
        with self._lock:
            latency = self._latency_ewma or 0.0
            right_hand = self._right_hand_observation
            left_hand = self._left_hand_observation
        delay = (
            min(math.ceil(latency * ACTION_HZ), len(remaining))
            if remaining is not None
            else 0
        )
        extra_form = (
            {
                "control_window": window,
                "control_server": self._relay.server_instance,
            }
            if self.config.enable_dagger
            else {}
        )
        self._last_request = now
        self._last_observation_timestamp_ns = snapshot[0].timestamp_ns
        self._diagnostic_counts["requests"] += 1

        def run_request() -> tuple[np.ndarray | None, float]:
            files, form = _build_request(
                snapshot,
                self.config,
                right_hand,
                left_hand,
                remaining,
                delay,
                extra_cameras,
            )
            form.update(extra_form)
            return self._request_inference(files, form)

        future = self._worker.submit(run_request)
        if not allowed:
            self._discard_future = future
        else:
            self._future_started = now
            self._future_observed_s = min(
                item.received_monotonic_s for item in observed_items
            )
            self._future_window = window
            self._future = future

    def _control_tick(self) -> None:
        self._control_wait = "ready"
        with self._gate.lock:
            if self._feedback_pause is not None:
                self._poll_feedback_recovery()
                self._control_wait = "feedback_recovery_requires_manual"
                return
            if self.config.enable_dagger:
                if self._motion_limits is None:
                    self._control_wait = "awaiting_robot_motion_limits"
                    return
                state = self._sync_control()
                if not state["allowed"] or not self._relay.ready(
                    state["window_id"]
                ):
                    self._control_wait = "authority_or_relay_closed"
                    return
            if not self.config.enable_control or self.fault is not None:
                self._control_wait = "disabled_or_fault"
                return
            with self._lock:
                if self._reset_complete and self._native_actions is None:
                    self._control_wait = "awaiting_first_action"
                    return
            if not self.config.allow_competing_publishers:
                now_check = time.monotonic()
                if (
                    self._last_publish_time is None
                    or now_check - self._last_publisher_check
                    >= _COMPETING_PUBLISHER_CHECK_INTERVAL_S
                ):
                    self._last_publisher_check = now_check
                    for topic in self.config.robot_profile.command_topics:
                        if publishers := _other_publisher_names(
                            self.get_publishers_info_by_topic(topic),
                            self.get_name(),
                            self.get_namespace(),
                        ):
                            self._latch_fault(
                                f"competing publishers on {topic}: "
                                f"{publishers}"
                            )
                            return
            try:
                feedback_sample = self.observations.latest_joints()
            except ValueError:
                return
            try:
                self._check_feedback_freshness(feedback_sample)
                now = time.monotonic()
                max_step_s = 1.0 / self.config.control_hz
                period = max_step_s
                if self._last_publish_time is not None:
                    period = now - self._last_publish_time
                    if period <= 0:
                        return
                with self._lock:
                    limited = self.limiter.dim
                    if not self._reset_complete:
                        if self.limiter.previous_command is None:
                            self.limiter.reset(feedback_sample.value[:limited])
                        body = self.limiter.step(
                            self._default_joint_positions[:limited],
                            period,
                            max_step_seconds=max_step_s,
                        )
                        action = None
                        waist_tail = self._default_joint_positions[limited:]
                        reset_complete = bool(
                            np.all(
                                np.abs(
                                    feedback_sample.value
                                    - self._default_joint_positions
                                )
                                <= _RESET_POSITION_TOLERANCE_RAD
                            )
                        )
                        if reset_complete:
                            self._reset_complete = True
                    else:
                        if self._native_actions is None:
                            self._control_wait = "awaiting_first_action"
                            return
                        elapsed = max(0.0, now - self._native_started)
                        if elapsed >= len(self._native_actions) / ACTION_HZ:
                            self._control_wait = (
                                "trajectory_exhausted_hold_last"
                            )
                        action = sample_actions(
                            self._native_actions, np.asarray([elapsed])
                        )[0]
                        body = self.limiter.step(
                            body_command_targets(
                                action,
                                include_waist=self.config.predict_waist,
                            ),
                            period,
                            max_step_seconds=max_step_s,
                        )
                        # Unpredicted waist joints hold measured feedback.
                        waist_tail = feedback_sample.value[limited:]
                        reset_complete = False
                # Predicted waist targets are limited together with the arms.
                arm = body[: len(ARM_JOINT_NAMES)]
                body_tail = np.concatenate(
                    (body[len(ARM_JOINT_NAMES) :], waist_tail)
                )
                if not self._window_allowed(self._control_window):
                    self._sync_control()
                    return
                if self._tracking_limit_rad is not None:
                    measured = feedback_sample.value[:14]
                    error = np.abs(arm - measured)
                    joint = int(np.argmax(error))
                    deviation = float(error[joint])
                    self._tracking_error_max_rad = max(
                        self._tracking_error_max_rad, deviation
                    )
                    if deviation > self._tracking_limit_rad:
                        self._diagnostic_counts["tracking_limit_pauses"] += 1
                        self._pause_feedback(
                            ValueError(
                                "arm command exceeds measured tracking limit: "
                                f"joint={ARM_JOINT_NAMES[joint]} "
                                f"target_rad={arm[joint]:.6f} "
                                f"measured_rad={measured[joint]:.6f} "
                                f"error_rad={deviation:.6f} "
                                f"limit_rad={self._tracking_limit_rad:.6f}"
                            ),
                            reason="target_tracking_error",
                        )
                        return
                profile = self.config.robot_profile
                joint_message = self._joint_state_type()
                joint_message.header.stamp = self.get_clock().now().to_msg()
                joint_message.name = list(profile.control_joints)
                joint_message.position = [
                    *arm.tolist(),
                    *body_tail.tolist(),
                ]
                self._joint_publisher.publish(joint_message)
                published = time.monotonic()
                if self._last_publish_time is not None:
                    self._publish_gap_max_ms = max(
                        self._publish_gap_max_ms,
                        (published - self._last_publish_time) * 1000,
                    )
                self._last_publish_time = published
                self._diagnostic_counts["published"] += 1

                if action is None:
                    if reset_complete:
                        self.get_logger().info(
                            "default robot posture reached; inference enabled"
                        )
                    return

                for side, closure, publisher in (
                    ("right", action[7], self._right_hand_publisher),
                    ("left", action[15], self._left_hand_publisher),
                ):
                    hand_message = self._joint_state_type()
                    hand_message.header.stamp = joint_message.header.stamp
                    names, positions = profile.build_hand_command(
                        side, float(closure)
                    )
                    hand_message.name = list(names)
                    hand_message.position = positions.tolist()
                    publisher.publish(hand_message)
                    if positions[-1] == 1.0:
                        self._diagnostic_counts[
                            f"{side}_hand_close_ticks"
                        ] += 1
                with self._lock:
                    self._right_hand_observation = float(
                        np.clip(action[7], 0, 1)
                    )
                    self._left_hand_observation = float(
                        np.clip(action[15], 0, 1)
                    )
            except _FeedbackTimingError as error:
                self._pause_feedback(error)
            except Exception as error:
                self._latch_fault(f"control safety failure: {error}")

    def _log_diagnostics(self) -> None:
        """Emit bounded summaries without per-tick log I/O."""
        now = time.monotonic()
        elapsed = max(now - self._diagnostic_time, 1e-6)
        counts = self._diagnostic_counts.copy()
        counts.update(
            position_clipped=self.limiter.position_clipped,
            velocity_clipped=self.limiter.velocity_clipped,
        )
        delta = counts - self._diagnostic_previous
        state = self._gate.state() if self.config.enable_dagger else {}
        if self._authority_events:
            self.get_logger().info(
                "[motion-authority] "
                + json.dumps(list(self._authority_events))
            )
            self._authority_events.clear()
        self.get_logger().info(
            "[motion-diag] "
            + json.dumps(
                {
                    "window_s": round(elapsed, 3),
                    "hz": {
                        k: round(delta[k] / elapsed, 2)
                        for k in (
                            "color",
                            "depth",
                            "joints",
                            "requests",
                            "completed",
                            "published",
                        )
                    },
                    "counts": dict(delta),
                    "inference_wait": self._inference_wait,
                    "control_wait": self._control_wait,
                    "fault": self.fault,
                    "feedback_pause": self._feedback_pause,
                    "feedback_timing": self._feedback_timing,
                    "feedback_stable_s": (
                        round(now - self._feedback_stable_since, 3)
                        if self._feedback_stable_since is not None
                        else 0
                    ),
                    "feedback_manual_seen": self._feedback_manual_grant
                    is not None,
                    "request_ms": round(self._request_elapsed_ms, 2),
                    "inflight_age_ms": round(
                        (now - self._future_started) * 1000, 2
                    )
                    if self._future
                    else 0,
                    "publish_gap_max_ms": round(self._publish_gap_max_ms, 2),
                    "action_points_left": max(
                        0,
                        math.ceil(
                            (
                                len(self._native_actions) / ACTION_HZ
                                - max(0.0, now - self._native_started)
                            )
                            * self.config.control_hz
                        ),
                    )
                    if self._native_actions is not None
                    else 0,
                    "max_clip_rad": self.limiter.max_clip_rad,
                    "tracking_error_max_rad": round(
                        self._tracking_error_max_rad, 6
                    ),
                    "motion_limits": self._motion_limits_summary(),
                    "allowed": state.get("allowed"),
                    "gate_reason": state.get("reason"),
                    "ownership_timing": state.get("timing"),
                    "ownership_timing_rejections": state.get(
                        "timing_rejections"
                    ),
                    "ownership": state.get("ownership"),
                }
            )
        )
        self._diagnostic_previous = counts
        self._diagnostic_time = now
        self._publish_gap_max_ms = 0.0
        self._tracking_error_max_rad = 0.0
        self.limiter.max_clip_rad = 0.0

    def destroy_node(self) -> bool:
        """Stop the HTTP worker before releasing ROS resources."""
        if self._relay is not None:
            self._relay.close()
        self._worker.shutdown(wait=False, cancel_futures=True)
        return super().destroy_node()


def _ros_node_class() -> type:
    """Bind the client implementation to the active ROS 2 Node base class."""
    try:
        from rclpy.node import Node
        from rclpy.qos import QoSProfile  # noqa: F401
        from sensor_msgs.msg import JointState  # noqa: F401
        from std_msgs.msg import String  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "HC-TJ client requires a sourced ROS 2 environment with rclpy, "
            "sensor_msgs, and std_msgs"
        ) from error

    class HcTjAsyncNode(_HcTjAsyncNode, Node):
        """Concrete ROS 2 node bound to the active rclpy runtime."""

    return HcTjAsyncNode


def _parse_args() -> HcTjAsyncClientConfig:
    defaults = {f.name: f.default for f in fields(HcTjAsyncClientConfig)}

    def env_float(env_key: str, field_name: str) -> float:
        raw = os.environ.get(env_key)
        return float(raw) if raw is not None else float(defaults[field_name])

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--robot-type", choices=LIVE_ROBOT_PROFILES, default=X1_REAL.name
    )
    parser.add_argument(
        "--predict-waist",
        action="store_true",
        help="Serve a 20-DoF model that also predicts the waist (X1L)",
    )
    parser.add_argument("--urdf-path", type=Path)
    parser.add_argument("--depth-units-per-meter", type=float, required=True)
    parser.add_argument("--enable-control", action="store_true")
    parser.add_argument("--enable-dagger", action="store_true")
    parser.add_argument(
        "--ownership-topic",
        default="",
        help="Override the robot profile's control-ownership topic for DAgger",
    )
    parser.add_argument(
        "--control-token",
        default=(
            os.environ.get("HC_TJ_CONTROL_TOKEN")
            or os.environ.get("HC_TJ_GATEWAY_TOKEN", "")
        ),
    )
    parser.add_argument(
        "--control-hz",
        type=float,
        default=env_float("HC_TJ_CONTROL_HZ", "control_hz"),
    )
    parser.add_argument("--allow-competing-publishers", action="store_true")
    parser.add_argument(
        "--inference-hz",
        type=float,
        default=env_float("HC_TJ_INFERENCE_HZ", "inference_hz"),
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        default=defaults["request_timeout_s"],
    )
    parser.add_argument(
        "--camera-timeout-s",
        type=float,
        default=defaults["camera_timeout_s"],
    )
    parser.add_argument(
        "--state-timeout-s",
        type=float,
        default=env_float("HC_TJ_STATE_TIMEOUT_S", "state_timeout_s"),
    )
    options = vars(parser.parse_args())
    profile = LIVE_ROBOT_PROFILES[options.pop("robot_type")]
    urdf_path = options.pop("urdf_path") or profile.urdf
    return HcTjAsyncClientConfig(
        robot_profile=profile,
        urdf_path=urdf_path,
        **options,
    )


def main() -> None:
    """Run the ROS executor until interrupted."""
    config = _parse_args()
    try:
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
    except ImportError as error:
        raise RuntimeError(
            "source the ROS 2 environment before starting the client"
        ) from error
    node_class = _ros_node_class()
    rclpy.init()
    node = node_class(config)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        # rclpy's SIGINT handler may already have shut down the default
        # context before control reaches this block.
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
