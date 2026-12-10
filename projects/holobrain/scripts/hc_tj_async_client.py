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
from dataclasses import dataclass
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

from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    ACTION_HZ,
    ARM_JOINT_NAMES,
    HC_TJ_JOINT_NAMES,
    ActionDiscontinuityError,
    ArmCommandLimiter,
    TimedValue,
    arm_actions,
    load_arm_joint_limits,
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
    ControlRelay,
    RobotControlGate,
)
from projects.holobrain.scripts.hc_tj_mcap_profiles import (  # noqa: E402
    CAMERA_INFO,
    LIVE_ROBOT_PROFILES,
    TRANSFORM_STAMPED,
    X1_REAL,
    RobotProfile,
)

__all__ = [
    "HcTjAsyncClientConfig",
    "ObservationBuffer",
    "main",
]


class _FeedbackTimingError(ValueError):
    """Timing violation requiring stable feedback and fresh human authority."""


_RESET_POSITION_TOLERANCE_RAD = 0.02
_MAX_CONSECUTIVE_DAGGER_JUMPS = 3
_COMPETING_PUBLISHER_CHECK_INTERVAL_S = 0.1
_DEFAULT_INFERENCE_HZ = 15.0
_DEFAULT_CONTROL_HZ = 100.0
_DEFAULT_REQUEST_TIMEOUT_S = 30.0
_DEFAULT_CAMERA_TIMEOUT_S = 1.0
_DEFAULT_STATE_TIMEOUT_S = 0.6
_DEFAULT_MAX_ARM_VELOCITY_RAD_S = 10.0
_DEFAULT_MAX_ARM_ACCELERATION_RAD_S2 = 1.0
_DEFAULT_FIRST_POINT_JUMP_RAD = 2.0


@dataclass(frozen=True, slots=True)
class HcTjAsyncClientConfig:
    """Configure the HC-TJ observation, inference, and control boundaries.

    robot_profile supplies ROS topics, message types, body joint layout,
    hand command format, and DAgger safety bounds. The first camera
    supplies the head RGB-D streams used for inference.
    ownership_topic overrides the profile's DAgger control-ownership topic
    when explicitly provided.
    Hands use command-derived estimates, including with DAgger.
    """

    server_url: str
    instruction: str
    urdf_path: Path
    depth_units_per_meter: float
    enable_control: bool = False
    enable_dagger: bool = False
    control_token: str = ""
    allow_competing_publishers: bool = False
    inference_hz: float = _DEFAULT_INFERENCE_HZ
    control_hz: float = _DEFAULT_CONTROL_HZ
    request_timeout_s: float = _DEFAULT_REQUEST_TIMEOUT_S
    camera_timeout_s: float = _DEFAULT_CAMERA_TIMEOUT_S
    state_timeout_s: float = _DEFAULT_STATE_TIMEOUT_S
    max_arm_velocity_rad_s: float = _DEFAULT_MAX_ARM_VELOCITY_RAD_S
    max_arm_acceleration_rad_s2: float = _DEFAULT_MAX_ARM_ACCELERATION_RAD_S2
    """Command acceleration bound retained across chunks, in rad/s²."""
    first_point_jump_rad: float = _DEFAULT_FIRST_POINT_JUMP_RAD
    latency_ewma_alpha: float = 0.9
    robot_profile: RobotProfile = X1_REAL
    ownership_topic: str = ""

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
        if (
            not math.isfinite(self.control_hz)
            or self.control_hz <= 0
            or self.request_timeout_s <= 0
        ):
            raise ValueError(
                "control_hz and request_timeout_s must be positive"
            )
        if self.camera_timeout_s <= 0 or self.state_timeout_s <= 0:
            raise ValueError("camera and state timeouts must be positive")
        if (
            not math.isfinite(self.max_arm_velocity_rad_s)
            or self.max_arm_velocity_rad_s <= 0
        ):
            raise ValueError("arm velocity must be finite and positive")
        if (
            not math.isfinite(self.max_arm_acceleration_rad_s2)
            or self.max_arm_acceleration_rad_s2 <= 0
        ):
            raise ValueError("arm acceleration must be finite and positive")
        if self.first_point_jump_rad <= 0:
            raise ValueError("first_point_jump_rad must be positive")
        if not 0 < self.latency_ewma_alpha <= 1:
            raise ValueError("latency_ewma_alpha must be in (0, 1]")
        profile = self.robot_profile
        if not profile.cameras:
            raise ValueError("robot_profile must have an RGB-D camera")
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
            if posture.shape != (
                len(profile.control_joints),
            ) or not np.all(np.isfinite(posture)):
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
    """Cache bounded ROS observations and synchronize on RGB time."""

    def __init__(
        self, capacity: int = 120, *, robot_profile: RobotProfile = X1_REAL
    ) -> None:
        if not robot_profile.cameras:
            raise ValueError("robot_profile must have an RGB-D camera")
        self._lock = threading.Lock()
        self._profile = robot_profile
        self._camera = robot_profile.cameras[0]
        self._joint_dim = len(robot_profile.control_joints)
        self._waist_indices = robot_profile.waist_indices
        self._colors: deque[TimedValue] = deque(maxlen=capacity)
        self._depths: deque[TimedValue] = deque(maxlen=capacity)
        self._joints: deque[TimedValue] = deque(maxlen=capacity)
        self._intrinsic_mat: np.ndarray | None = None
        self._robot_to_eye_mat: np.ndarray | None = None
        self._extrinsics_transform: Any | None = None

    def add_color(self, timestamp_ns: int, data: bytes) -> None:
        """Cache one JPEG payload under its message timestamp."""
        with self._lock:
            self._colors.append(
                TimedValue(timestamp_ns, bytes(data), time.monotonic())
            )

    def add_depth(self, timestamp_ns: int, data: bytes) -> None:
        """Cache one 16UC1 PNG payload under its message timestamp."""
        with self._lock:
            self._depths.append(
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

    def set_calibration(self, payload: str) -> None:
        """Validate and atomically replace the camera intrinsic matrix."""
        value = parse_camera_calibration(
            payload, camera_name=self._camera.frame_id
        )
        with self._lock:
            self._intrinsic_mat = value

    def set_camera_info(self, message: Any) -> None:
        """Validate and replace the intrinsic matrix from CameraInfo."""
        value = parse_camera_info_msg(message)
        with self._lock:
            self._intrinsic_mat = value

    def set_extrinsics(self, payload: str) -> None:
        """Validate and replace the reference-to-camera transform."""
        value = parse_robot_camera_extrinsics(
            payload,
            reference_frame=self._profile.reference_frame,
            child_frame=self._camera.pose_child,
        )
        with self._lock:
            self._robot_to_eye_mat = value
            self._extrinsics_transform = None

    def _resolve_stamped_extrinsics(
        self, message: Any, waist: tuple[float, ...] | None
    ) -> np.ndarray:
        if self._camera.stamped_pose is None:
            raise ValueError(
                f"profile {self._profile.name} does not configure "
                "TransformStamped extrinsics"
            )
        return np.linalg.inv(self._camera.stamped_pose(message, waist))

    def set_extrinsics_transform(self, message: Any) -> None:
        """Validate and cache a TransformStamped extrinsics message."""
        frame_id = str(
            getattr(getattr(message, "header", None), "frame_id", "")
        ).strip()
        if frame_id == self._profile.reference_frame:
            value = self._resolve_stamped_extrinsics(message, None)
            with self._lock:
                self._robot_to_eye_mat = value
                self._extrinsics_transform = None
        elif (
            self._profile.waist_parent
            and frame_id == self._profile.waist_parent
        ):
            self._resolve_stamped_extrinsics(
                message, (0.0,) * len(self._waist_indices)
            )
            with self._lock:
                self._extrinsics_transform = message
                self._robot_to_eye_mat = None
        else:
            raise ValueError(
                f"unsupported extrinsics frame_id {frame_id!r} for profile "
                f"{self._profile.name}"
            )

    def synchronized(
        self,
    ) -> tuple[TimedValue, TimedValue, TimedValue, np.ndarray, np.ndarray]:
        """Return newest RGB with depth <=50 ms and joints <=20 ms."""
        with self._lock:
            if (
                not self._colors
                or self._intrinsic_mat is None
                or (
                    self._robot_to_eye_mat is None
                    and self._extrinsics_transform is None
                )
            ):
                raise ValueError(
                    "color, calibration, or extrinsics are unavailable"
                )
            color = self._colors[-1]
            depth = nearest_timed_value(
                self._depths,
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
            if self._extrinsics_transform is not None:
                waist = tuple(
                    float(joints.value[index]) for index in self._waist_indices
                )
                robot_to_eye = self._resolve_stamped_extrinsics(
                    self._extrinsics_transform,
                    waist,
                )
            else:
                robot_to_eye = self._robot_to_eye_mat.copy()
            return (
                color,
                depth,
                joints,
                self._intrinsic_mat.copy(),
                robot_to_eye,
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


def _decode_compressed(data: bytes, *, color: bool) -> np.ndarray:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "opencv-python is required to decode HC-TJ camera messages"
        ) from error
    flags = cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    if image is None:
        raise ValueError("OpenCV could not decode CompressedImage")
    if color and (
        image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3
    ):
        raise ValueError("head color must decode as uint8 HxWx3")
    if not color and (image.dtype != np.uint16 or image.ndim != 2):
        raise ValueError("head depth must decode as 16UC1 PNG")
    return image


def _npy_upload(name: str, value: np.ndarray) -> tuple[str, bytes, str]:
    payload = BytesIO()
    np.save(payload, value, allow_pickle=False)
    return f"{name}.npy", payload.getvalue(), "application/octet-stream"


def _build_request(
    snapshot: tuple[
        TimedValue, TimedValue, TimedValue, np.ndarray, np.ndarray
    ],
    config: HcTjAsyncClientConfig,
    right_hand_observation: float,
    left_hand_observation: float,
    remaining_actions: np.ndarray | None,
    delay_horizon: int,
) -> tuple[dict[str, tuple[str, bytes, str]], dict[str, str]]:
    color, depth, joints, intrinsic, zhi_to_eye = snapshot
    color_image = _decode_compressed(color.value, color=True)
    depth_m = _decode_compressed(depth.value, color=False).astype(np.float32)
    depth_m /= config.depth_units_per_meter
    arm_state = np.asarray(joints.value[:14], dtype=np.float32)
    current_state = np.concatenate(
        (
            arm_state[:7],
            np.asarray([right_hand_observation], dtype=np.float32),
            arm_state[7:],
            np.asarray([left_hand_observation], dtype=np.float32),
        )
    )
    arrays = {
        "head_color": color_image,
        "head_depth": depth_m,
        "head_intrinsic": intrinsic,
        "zhi_to_eye": zhi_to_eye,
        "current_state": current_state,
    }
    if remaining_actions is not None and len(remaining_actions):
        arrays["remaining_actions"] = remaining_actions.astype(np.float32)
    files = {name: _npy_upload(name, value) for name, value in arrays.items()}
    form = {
        "joint_names": json.dumps(HC_TJ_JOINT_NAMES),
        "instruction": config.instruction,
    }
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
    actions = validate_inference_response(payload)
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


def _ros_node_class():
    """Load ROS only on the robot and return the concrete client node class."""
    try:
        from rclpy.node import Node
        from rclpy.qos import (
            DurabilityPolicy,
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
        )
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import String

    except ImportError as error:
        raise RuntimeError(
            "HC-TJ client requires a sourced ROS 2 environment with rclpy, "
            "sensor_msgs, and std_msgs"
        ) from error

    class HcTjAsyncNode(Node):
        """Own observations, one HTTP request, and safe publication."""

        def __init__(self, config: HcTjAsyncClientConfig) -> None:
            node_suffix = uuid.uuid4().hex[:8]
            super().__init__(f"holobrain_hc_tj_async_client_{node_suffix}")
            self.config = config
            profile = config.robot_profile
            camera = profile.cameras[0]
            self.observations = ObservationBuffer(robot_profile=profile)
            lower, upper = load_arm_joint_limits(config.urdf_path)
            arm_velocity = config.max_arm_velocity_rad_s
            if (
                config.enable_dagger
                and profile.dagger_arm_velocity_rad_s is not None
            ):
                arm_velocity = min(
                    arm_velocity, profile.dagger_arm_velocity_rad_s
                )
            self._tracking_limit_rad = (
                profile.dagger_tracking_limit_rad
                if config.enable_dagger
                else None
            )
            self.limiter = ArmCommandLimiter(
                lower,
                upper,
                arm_velocity,
                max_acceleration_rad_s2=config.max_arm_acceleration_rad_s2,
            )
            self._default_joint_positions = (
                np.asarray(profile.default_joint_positions, dtype=np.float64)
                if not config.enable_dagger
                and profile.default_joint_positions is not None
                else None
            )
            if self._default_joint_positions is not None and (
                np.any(self._default_joint_positions[:14] < lower)
                or np.any(self._default_joint_positions[:14] > upper)
            ):
                raise ValueError(
                    "default arm posture is outside the URDF joint limits"
                )
            self._lock = threading.RLock()
            # One inference plus at most one server-suppressed observation
            # while an invalidated inference is still finishing.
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
            self._reset_limiter_initialized = False
            self._diagnostic_counts = Counter()
            self._diagnostic_previous = Counter()
            self._authority_events = deque(maxlen=16)
            self._diagnostic_time = time.monotonic()
            self._last_publish_time = None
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
            # A one-sample reliable reader loses throughput over the wired
            # DDS link under delivery bursts. Retain feedback history for
            # timestamp alignment; command publishers still keep depth=1.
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
            self.create_subscription(
                CompressedImage,
                camera.color,
                self._on_color,
                latest_best_effort,
            )
            self.create_subscription(
                CompressedImage,
                camera.depth,
                self._on_depth,
                latest_best_effort,
            )
            self.create_subscription(
                JointState,
                profile.joint_state,
                self._on_joints,
                joint_feedback_qos,
            )
            if camera.calibration_type == CAMERA_INFO:
                try:
                    from sensor_msgs.msg import CameraInfo
                except ImportError as error:
                    raise RuntimeError(
                        f"{CAMERA_INFO} is required for {camera.calibration}"
                    ) from error
                self.create_subscription(
                    CameraInfo,
                    camera.calibration,
                    self._on_camera_info,
                    latched,
                )
            else:
                self.create_subscription(
                    String, camera.calibration, self._on_calibration, latched
                )
            if camera.extrinsics_type == TRANSFORM_STAMPED:
                try:
                    from geometry_msgs.msg import TransformStamped
                except ImportError as error:
                    raise RuntimeError(
                        f"{TRANSFORM_STAMPED} is required for"
                        f" {camera.extrinsics}"
                    ) from error
                self.create_subscription(
                    TransformStamped,
                    camera.extrinsics,
                    self._on_extrinsics_transform,
                    latched,
                )
            else:
                self.create_subscription(
                    String, camera.extrinsics, self._on_extrinsics, latched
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
                    JointState,
                    profile.right_hand,
                    latest_best_effort,
                )
                self._left_hand_publisher = self.create_publisher(
                    JointState,
                    profile.left_hand,
                    latest_best_effort,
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
                        "arm_velocity_rad_s": arm_velocity,
                        "configured_arm_velocity_rad_s": (
                            config.max_arm_velocity_rad_s
                        ),
                        "tracking_limit_rad": self._tracking_limit_rad,
                        "arm_acceleration_rad_s2": (
                            config.max_arm_acceleration_rad_s2
                        ),
                        "step_rad": arm_velocity / config.control_hz,
                        "first_point_jump_rad": config.first_point_jump_rad,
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
                        "publish_gap_max_ms": round(
                            self._publish_gap_max_ms, 2
                        ),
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

        @property
        def fault(self) -> str | None:
            """Return the latched fault reason, if any."""
            with self._lock:
                return self._fault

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
            self.get_logger().error(
                f"Latched fault; restart required: {reason}"
            )

        def _on_color(self, message: Any) -> None:
            self._diagnostic_counts["color"] += 1
            try:
                self.observations.add_color(
                    _timestamp_ns(message), message.data
                )
            except ValueError as error:
                self._latch_fault(str(error))

        def _on_depth(self, message: Any) -> None:
            self._diagnostic_counts["depth"] += 1
            try:
                self.observations.add_depth(
                    _timestamp_ns(message), message.data
                )
            except ValueError as error:
                self._latch_fault(str(error))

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
                        data,
                        self.get_clock().now().nanoseconds,
                    )
                    state = self._gate.state()
                    timing = state["timing"]
                    if (
                        self.config.enable_control
                        and self.config.enable_dagger
                        and self._auto_grant is not None
                        and self._feedback_pause is None
                        and timing.get("valid") is False
                    ):
                        # After any AUTO grant, a clock/transport violation
                        # must not silently reopen on the next heartbeat.
                        self._pause_feedback(
                            _FeedbackTimingError(
                                "ownership timestamp outside safety bounds: "
                                + json.dumps(timing)
                            )
                        )
                        state = self._gate.state()
                    if self._feedback_pause is not None:
                        self._poll_feedback_recovery()
                        owner = state["ownership"]
                        stable = (
                            self._feedback_stable_since is not None
                            and time.monotonic() - self._feedback_stable_since
                            >= 1.0
                        )
                        # Use only the snapshot actually accepted by the gate,
                        # never an out-of-order or stale incoming message.
                        fresh = (
                            timing.get("valid") is True
                            and owner.get("sequence") == data.get("sequence")
                            and all(
                                owner.get(k) == data.get(k)
                                for k in (
                                    "controller_instance_id",
                                    "session_id",
                                    "epoch",
                                    "state",
                                )
                            )
                        )
                        if stable and fresh and owner.get("state") == "MANUAL":
                            self._feedback_manual_grant = (
                                owner["controller_instance_id"],
                                owner["session_id"],
                                owner["epoch"],
                            )
                        manual = self._feedback_manual_grant
                        if (
                            stable
                            and fresh
                            and state["allowed"]
                            and manual
                            and (
                                owner["controller_instance_id"] == manual[0]
                                and owner["session_id"] == manual[1]
                                and owner["epoch"] > manual[2]
                            )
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

        def _reject_action_jump(
            self, window: str, error: ActionDiscontinuityError
        ) -> None:
            with self._gate.lock:
                if self.config.enable_dagger:
                    state = self._gate.state()
                    if not self._gate.allows(window) or not self._relay.ready(
                        window
                    ):
                        return
                    if state["ownership"]["dagger_enabled"]:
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
                            f"Rejected DAgger chunk ({self._jump_rejections}/"
                            f"{_MAX_CONSECUTIVE_DAGGER_JUMPS}), "
                            f"{outcome}: {error}"
                        )
                        return
                self._latch_fault(f"inference/protocol failure: {error}")

        def _on_calibration(self, message: Any) -> None:
            try:
                self.observations.set_calibration(message.data)
            except (json.JSONDecodeError, ValueError) as error:
                self._latch_fault(str(error))

        def _on_camera_info(self, message: Any) -> None:
            try:
                self.observations.set_camera_info(message)
            except ValueError as error:
                self._latch_fault(str(error))

        def _on_extrinsics(self, message: Any) -> None:
            try:
                self.observations.set_extrinsics(message.data)
            except (json.JSONDecodeError, ValueError) as error:
                self._latch_fault(str(error))

        def _on_extrinsics_transform(self, message: Any) -> None:
            try:
                self.observations.set_extrinsics_transform(message)
            except ValueError as error:
                self._latch_fault(str(error))

        def _remaining_actions(self, now: float) -> np.ndarray | None:
            with self._lock:
                if self._native_actions is None:
                    return None
                elapsed = max(0.0, now - self._native_started)
                duration = len(self._native_actions) / ACTION_HZ
                if elapsed >= duration:
                    return None
                times = (
                    elapsed
                    + np.arange(
                        int(math.ceil((duration - elapsed) * ACTION_HZ))
                    )
                    / ACTION_HZ
                )
                return sample_actions(self._native_actions, times)

        def _execution_chunk(
            self, actions: np.ndarray, elapsed: float, starting: bool
        ) -> tuple[np.ndarray, int]:
            if starting:
                # No previous trajectory was running. Start this prediction
                # at point zero, but keep only its unexpired duration.
                age = max(elapsed, time.monotonic() - self._future_observed_s)
                if age >= self.config.camera_timeout_s:
                    return actions[:0], 0
                steps = len(trim_elapsed_actions(actions, age))
                return actions[:steps], 0
            steps = len(trim_elapsed_actions(actions, elapsed))
            if steps == 0:
                self._diagnostic_counts["chunk_fully_elapsed"] += 1
                return actions[-1:], len(actions) - 1
            # Continuation keeps the full native chunk anchored at
            # now - elapsed; only the instantaneous handoff point is needed
            # for discontinuity validation.
            return sample_actions(actions, np.asarray([elapsed])), (
                len(actions) - steps
            )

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
            detail = json.dumps(self._feedback_timing)
            if receive_age > self.config.state_timeout_s:
                raise _FeedbackTimingError(
                    "joint feedback is stale: " + detail
                )
            if self.config.enable_control:
                # A DDS sample can reach its callback long after publication.
                # Active control requires synchronized robot/client ROS clocks,
                # including posture reset and limiter reseeding.
                if not -0.05 <= age <= self.config.state_timeout_s:
                    reason = "future" if age < -0.05 else "old"
                    raise _FeedbackTimingError(
                        f"joint feedback source stamp is stale ({reason}): "
                        + detail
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
                # Keep the worker bounded, but make even an already-completed
                # pre-fault response unusable when it is eventually drained.
                self._future_window = ""
                self._diagnostic_counts["feedback_pauses"] += 1
                self.get_logger().error(
                    f"Feedback paused: {error}; require 1 s stable feedback, "
                    "then manual takeover and release to AUTO"
                )

        def _poll_feedback_recovery(self) -> None:
            """Require a progressing stream, not repeated reads of a sample."""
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

        def _inference_tick(self) -> None:
            if self._feedback_pause is not None:
                self._inference_wait = "feedback_recovery_requires_manual"
                return
            self._inference_wait = "fault" if self.fault else "ready"
            if self.fault is not None:
                return
            state = self._sync_control() if self.config.enable_dagger else None
            window = state["window_id"] if state else ""
            allowed = state is None or (
                state["allowed"] and self._relay.ready(window)
            )
            if (
                allowed
                and self._jump_rejections >= _MAX_CONSECUTIVE_DAGGER_JUMPS
            ):
                self._inference_wait = "awaiting_new_auto_grant_after_jump"
                return
            with self._lock:
                if not self._reset_complete:
                    return
            now = time.monotonic()
            if (
                self._discard_future is not None
                and self._discard_future.done()
            ):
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
                    # Include worker preparation, response decoding and the
                    # wait for this callback, all from the RTC snapshot time.
                    if self._future_started > 0:
                        elapsed = max(elapsed, now - self._future_started)
                    self._diagnostic_counts["completed"] += 1
                    self._request_elapsed_ms = elapsed * 1000
                    # Invalidated results and errors cannot poison a new
                    # execution session.
                    if actions is not None and (
                        not self.config.enable_dagger
                        or (
                            self._gate.allows(future_window)
                            and self._relay.ready(future_window)
                        )
                    ):
                        with self._lock:
                            has_trajectory = self._native_actions is not None
                        starting = (
                            self.config.enable_dagger
                            and state["ownership"]["dagger_enabled"]
                            and not has_trajectory
                        )
                        entry_chunk, response_index = self._execution_chunk(
                            actions, elapsed, starting
                        )
                        if len(entry_chunk) == 0:
                            self._diagnostic_counts[
                                "expired_start_chunks"
                            ] += 1
                            self._inference_wait = "expired_start_prediction"
                            return
                        feedback_sample = self.observations.latest_joints()
                        self._check_feedback_freshness(feedback_sample)
                        feedback = feedback_sample.value[:14]
                        try:
                            validate_action_chunk(
                                entry_chunk,
                                feedback,
                                first_point_jump_rad=(
                                    self.config.first_point_jump_rad
                                ),
                            )
                        except ActionDiscontinuityError as error:
                            # Compare the untrimmed prediction with the same
                            # feedback used to reject the execution point.
                            raw_jump = np.max(
                                np.abs(arm_actions(actions[0]) - feedback)
                            )
                            raise ActionDiscontinuityError(
                                f"{error}; response_index="
                                f"{response_index} "
                                f"raw_first_max_delta_rad={raw_jump:.6f} "
                                f"request_ms={elapsed * 1000:.2f}"
                            ) from error
                        with self._gate.lock, self._lock:
                            if self.config.enable_dagger and (
                                not self._gate.allows(future_window)
                                or not self._relay.ready(future_window)
                            ):
                                return
                            alpha = self.config.latency_ewma_alpha
                            self._latency_ewma = (
                                elapsed
                                if self._latency_ewma is None
                                else alpha * elapsed
                                + (1 - alpha) * self._latency_ewma
                            )
                            had_trajectory = self._native_actions is not None
                            self._native_actions, self._native_started = (
                                entry_chunk.copy()
                                if starting
                                else actions.copy(),
                                time.monotonic()
                                if starting
                                else now - elapsed,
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
                    self._reject_action_jump(future_window, error)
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
                        self._latch_fault(
                            f"inference/protocol failure: {error}"
                        )
                        return
            # At most one old in-flight request and one fast dropped request.
            # Do not queue more inference behind the old GPU call.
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
                snapshot = self.observations.synchronized()
            except ValueError as error:
                self._inference_wait = "observation_sync: " + str(error)
                return
            if allowed and self.config.enable_dagger:
                cutoff = max(self._gate.resume_started, self._replan_cutoff_s)
                if any(
                    item.timestamp_ns <= self._resume_stamp_ns
                    or item.received_monotonic_s <= cutoff
                    for item in snapshot[:3]
                ):
                    self._inference_wait = "fresh_observation_after_authority"
                    return
            if (
                now - snapshot[0].received_monotonic_s
                > self.config.camera_timeout_s
            ):
                self._inference_wait = "camera_stale"
                if allowed and self.config.enable_dagger:
                    self._gate.invalidate("camera_unavailable")
                    self._sync_control()
                elif allowed:
                    self._latch_fault(
                        "synchronized camera observation is stale"
                    )
                return
            if snapshot[0].timestamp_ns == self._last_observation_timestamp_ns:
                self._inference_wait = "duplicate_camera_frame"
                return
            remaining = self._remaining_actions(now) if allowed else None
            with self._lock:
                latency = self._latency_ewma or 0.0
                right_hand, left_hand = (
                    self._right_hand_observation,
                    self._left_hand_observation,
                )
            delay = (
                int(math.ceil(latency * ACTION_HZ))
                if remaining is not None
                else 0
            )
            if remaining is not None:
                delay = min(delay, len(remaining))
            form = {}
            if self.config.enable_dagger:
                form.update(
                    control_window=window,
                    control_server=self._relay.server_instance,
                )
            self._last_request = now
            self._last_observation_timestamp_ns = snapshot[0].timestamp_ns
            self._diagnostic_counts["requests"] += 1

            future = self._worker.submit(
                self._prepare_and_request,
                snapshot,
                right_hand,
                left_hand,
                remaining,
                delay,
                form,
            )
            if not allowed:
                self._discard_future = future
            else:
                self._future_started = now
                self._future_observed_s = min(
                    item.received_monotonic_s for item in snapshot[:3]
                )
                self._future_window = window
                self._future = future

        def _prepare_and_request(
            self,
            snapshot: tuple[
                TimedValue, TimedValue, TimedValue, np.ndarray, np.ndarray
            ],
            right_hand: float,
            left_hand: float,
            remaining: np.ndarray | None,
            delay: int,
            metadata: dict[str, str],
        ) -> tuple[np.ndarray | None, float]:
            """Build and send a snapshot in the worker, without ROS mutation.

            Snapshot arrays are owned copies or immutable buffer entries.
            Authority metadata belongs to submission time; the ROS callback
            rejects completions from invalidated windows. Exceptions travel
            through the future into the existing fault handling.
            """
            files, form = _build_request(
                snapshot, self.config, right_hand, left_hand, remaining, delay
            )
            form.update(metadata)
            return self._request_inference(files, form)

        def _request_inference(
            self,
            files: dict[str, tuple[str, bytes, str]],
            form: dict[str, str],
        ) -> tuple[np.ndarray | None, float]:
            """Execute HTTP in the worker; subclasses may observe responses."""
            return _post_inference(self.config, files, form)

        def _control_tick(self) -> None:
            self._control_wait = "ready"
            # Permission invalidation and final arm/hand publication share this
            # lock, including the initial posture reset branch.
            with self._gate.lock:
                if self._feedback_pause is not None:
                    self._poll_feedback_recovery()
                    self._control_wait = "feedback_recovery_requires_manual"
                    return
                if self.config.enable_dagger:
                    state = self._sync_control()
                    if not state["allowed"] or not self._relay.ready(
                        state["window_id"]
                    ):
                        self._control_wait = "authority_or_relay_closed"
                        return
                self._control_tick_permitted()

        def _control_tick_permitted(self) -> None:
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
                # A timer may fire before the first ROS feedback. Keep waiting;
                # subsequent stale or non-finite data is still a latched fault.
                return
            try:
                self._check_feedback_freshness(feedback_sample)
                now = time.monotonic()
                period = 1.0 / self.config.control_hz
                if self._last_publish_time is not None:
                    period = now - self._last_publish_time
                    if period <= 0:
                        return
                with self._lock:
                    if not self._reset_complete:
                        if not self._reset_limiter_initialized:
                            self.limiter.reset(feedback_sample.value[:14])
                            self._reset_limiter_initialized = True
                        arm = self.limiter.step(
                            self._default_joint_positions[:14],
                            period,
                            max_step_seconds=1.0 / self.config.control_hz,
                        )
                        action = None
                        reset_complete = np.all(
                            np.abs(
                                feedback_sample.value
                                - self._default_joint_positions
                            )
                            <= _RESET_POSITION_TOLERANCE_RAD
                        )
                        if reset_complete:
                            self._reset_complete = True
                    else:
                        if self._native_actions is None:
                            self._control_wait = "awaiting_first_action"
                            return
                        elapsed = max(0.0, now - self._native_started)
                        if elapsed >= len(self._native_actions) / ACTION_HZ:
                            self._diagnostic_counts["tail_hold_ticks"] += 1
                            self._control_wait = (
                                "trajectory_exhausted_hold_last"
                            )
                        action = sample_actions(
                            self._native_actions, np.asarray([elapsed])
                        )[0]
                        arm = self.limiter.step(
                            arm_actions(action),
                            period,
                            max_step_seconds=1.0 / self.config.control_hz,
                        )
                profile = self.config.robot_profile
                joint_message = JointState()
                joint_message.header.stamp = self.get_clock().now().to_msg()
                joint_message.name = list(profile.control_joints)
                joint_message.position = [
                    *arm.tolist(),
                    *(
                        self._default_joint_positions[14:].tolist()
                        if action is None
                        else feedback_sample.value[14:].tolist()
                    ),
                ]
                if self.config.enable_dagger and (
                    not self._gate.allows(self._control_window)
                    or not self._relay.ready(self._control_window)
                ):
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
                    hand_message = JointState()
                    hand_message.header.stamp = joint_message.header.stamp
                    names, positions = profile.build_hand_command(
                        side, float(closure)
                    )
                    hand_message.name = list(names)
                    hand_message.position = positions.tolist()
                    publisher.publish(hand_message)
                    if positions[-1] == 1.0:
                        count = f"{side}_hand_close_ticks"
                        self._diagnostic_counts[count] += 1
                with self._lock:
                    # Estimate hand input from the last published command.
                    # This is not measured hand position feedback.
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

        def destroy_node(self) -> bool:
            """Stop the HTTP worker before releasing ROS resources."""
            if self._relay is not None:
                self._relay.close()
            self._worker.shutdown(wait=False, cancel_futures=True)
            return super().destroy_node()

    return HcTjAsyncNode


def _parse_args() -> HcTjAsyncClientConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--robot-type", choices=LIVE_ROBOT_PROFILES, default=X1_REAL.name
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
        default=float(
            os.environ.get("HC_TJ_CONTROL_HZ", str(_DEFAULT_CONTROL_HZ))
        ),
    )
    parser.add_argument(
        "--max-arm-velocity-rad-s",
        type=float,
        default=_DEFAULT_MAX_ARM_VELOCITY_RAD_S,
        help="Command velocity limit before profile DAgger cap",
    )
    parser.add_argument(
        "--max-arm-acceleration-rad-s2",
        type=float,
        default=_DEFAULT_MAX_ARM_ACCELERATION_RAD_S2,
        help="Command acceleration limit retained across inference chunks",
    )
    parser.add_argument("--allow-competing-publishers", action="store_true")
    parser.add_argument(
        "--inference-hz",
        type=float,
        default=float(
            os.environ.get("HC_TJ_INFERENCE_HZ", str(_DEFAULT_INFERENCE_HZ))
        ),
    )
    parser.add_argument(
        "--request-timeout-s", type=float, default=_DEFAULT_REQUEST_TIMEOUT_S
    )
    parser.add_argument(
        "--camera-timeout-s", type=float, default=_DEFAULT_CAMERA_TIMEOUT_S
    )
    parser.add_argument(
        "--state-timeout-s",
        type=float,
        default=float(
            os.environ.get(
                "HC_TJ_STATE_TIMEOUT_S", str(_DEFAULT_STATE_TIMEOUT_S)
            )
        ),
    )
    parser.add_argument(
        "--first-point-jump-rad",
        type=float,
        default=float(
            os.environ.get(
                "HC_TJ_FIRST_POINT_JUMP_RAD",
                str(_DEFAULT_FIRST_POINT_JUMP_RAD),
            )
        ),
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
    executor = MultiThreadedExecutor(num_threads=2)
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
