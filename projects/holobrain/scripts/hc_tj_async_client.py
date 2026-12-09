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
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Protocol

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
    CONTROL_JOINT_NAMES,
    HC_TJ_JOINT_NAMES,
    ActionDiscontinuityError,
    ArmCommandLimiter,
    TimedValue,
    arm_actions,
    gripper_hand_command,
    hand_command,
    hand_command_with_binary,
    load_arm_joint_limits,
    measured_hand_closures,
    nearest_timed_value,
    parse_camera_calibration,
    parse_camera_info_msg,
    parse_robot_camera_extrinsics,
    parse_transform_stamped_extrinsics,
    sample_actions,
    trim_elapsed_actions,
    validate_action_chunk,
    validate_inference_response,
)
from projects.holobrain.scripts.hc_tj_control import (  # noqa: E402
    ControlRelay,
    RobotControlGate,
)
from projects.holobrain.scripts.hc_tj_motion import MotionInterface  # noqa: E402

__all__ = [
    "DEFAULT_JOINT_POSITIONS",
    "HcTjAsyncClientConfig",
    "ObservationBuffer",
    "RobotInterface",
    "main",
]


class _FeedbackTimingError(ValueError):
    """Timing violation requiring stable feedback and fresh human authority."""


# Positions follow CONTROL_JOINT_NAMES: both 7-axis arms, then leg_1,
# leg_2, and zhi. Hands are commanded by their dedicated publishers.
DEFAULT_JOINT_POSITIONS = (
    -1.130321733036805,
    -0.7488408179558761,
    1.2421810235648036,
    -1.5615996326025259,
    0.14459746322931552,
    0.436243163681092,
    -0.03755520693488968,
    1.4708313794854644,
    -0.7665212115377759,
    -1.5988311572740517,
    -1.612405156192131,
    0.03962631818631988,
    0.13397872423862664,
    -0.010267844630530324,
    0.21072105306881997,
    0.6668054431158328,
    0.15834697039601572,
)
_RESET_POSITION_TOLERANCE_RAD = 0.02
_MAX_CONSECUTIVE_DAGGER_JUMPS = 3
# Match the X1 middleware's legacy program-control envelope.
_LEGACY_DAGGER_ARM_VELOCITY_RAD_S = 3.0
_LEGACY_DAGGER_TRACKING_LIMIT_RAD = 0.30


class RobotInterface(str, Enum):
    """Select one command backend without changing legacy defaults."""

    LEGACY = "legacy"
    MOTION = "hc_motion"


@dataclass(frozen=True, slots=True)
class HcTjAsyncClientConfig:
    """Configure the HC-TJ observation, inference, and control boundaries.

    Legacy hands use command-derived estimates, including with DAgger;
    measured hand feedback is required only by the Motion backend.
    Legacy DAgger arm output is capped to the X1 program-control velocity.
    """

    server_url: str
    instruction: str
    urdf_path: Path
    depth_units_per_meter: float
    enable_control: bool = False
    robot_interface: RobotInterface = RobotInterface.LEGACY
    motion_identity_mapping: bool = False
    enable_dagger: bool = False
    control_token: str = ""
    ownership_topic: str = "/status/control/ownership"
    robot_info_topic: str = "/status/robot/info"
    hand_state_topic: str = "/observation/hands/joint_states"
    allow_competing_publishers: bool = False
    inference_hz: float = 2.0
    control_hz: float = 100.0
    request_timeout_s: float = 30.0
    camera_timeout_s: float = 1.0
    state_timeout_s: float = 0.25
    max_arm_velocity_rad_s: float = 10
    max_arm_acceleration_rad_s2: float = 10
    """Command acceleration bound retained across chunks, in rad/s²."""
    first_point_jump_rad: float = 0.30
    latency_ewma_alpha: float = 0.2
    color_topic: str = "/observation/cameras/head/color/compressed"
    depth_topic: str = "/observation/cameras/head/depth/compressed"
    calibration_topic: str = "/observation/cameras/head/camera_info"
    extrinsics_topic: str = "/observation/cameras/head/extrinsics"
    extrinsics_format: str = "transform_stamped"
    hand_command_mode: str = "fingers_with_bin"
    joint_state_topic: str = "/observation/joint_states"
    joint_command_topic: str = "/hc_teleop/joint_cmd"
    right_hand_topic: str = "/hc_teleop/joint_cmd_finger_right"
    left_hand_topic: str = "/hc_teleop/joint_cmd_finger_left"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "robot_interface", RobotInterface(self.robot_interface)
        )
        version = "v2" if self.enable_dagger else "v1"
        if not self.server_url.endswith(f"/hc_tj_async/{version}"):
            raise ValueError(f"server_url must target /hc_tj_async/{version}")
        if self.enable_dagger and len(self.control_token) < 16:
            raise ValueError(
                "DAgger requires a control_token of at least 16 characters"
            )
        if self.robot_interface is RobotInterface.MOTION:
            if not self.motion_identity_mapping:
                raise ValueError(
                    "Motion requires explicit identity mapping opt-in"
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
        if self.extrinsics_format not in ("transform_stamped", "json"):
            raise ValueError(
                "extrinsics_format must be 'transform_stamped' or 'json'"
            )
        if self.hand_command_mode not in (
            "fingers_with_bin",
            "gripper",
            "legacy_fingers",
        ):
            raise ValueError(
                "hand_command_mode must be 'fingers_with_bin', 'gripper', or 'legacy_fingers'"
            )


class ObservationBuffer:
    """Cache bounded ROS observations and synchronize on RGB time."""

    def __init__(self, capacity: int = 120) -> None:
        self._lock = threading.Lock()
        self._colors: deque[TimedValue] = deque(maxlen=capacity)
        self._depths: deque[TimedValue] = deque(maxlen=capacity)
        self._joints: deque[TimedValue] = deque(maxlen=capacity)
        self._intrinsic_mat: np.ndarray | None = None
        self._zhi_to_eye_mat: np.ndarray | None = None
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
        """Cache one canonical 17-axis feedback sample."""
        values = np.asarray(positions, dtype=np.float64)
        if values.shape != (17,) or not np.all(np.isfinite(values)):
            raise ValueError("joint feedback must be finite with shape [17]")
        with self._lock:
            self._joints.append(
                TimedValue(timestamp_ns, values.copy(), time.monotonic())
            )

    def set_calibration(self, payload: str) -> None:
        """Validate and atomically replace the camera intrinsic matrix."""
        value = parse_camera_calibration(payload)
        with self._lock:
            self._intrinsic_mat = value

    def set_camera_info(self, message: Any) -> None:
        """Validate and atomically replace the intrinsic matrix from CameraInfo."""
        value = parse_camera_info_msg(message)
        with self._lock:
            self._intrinsic_mat = value

    def set_extrinsics(self, payload: str) -> None:
        """Validate and atomically replace the static zhi-to-eye transform."""
        value = parse_robot_camera_extrinsics(payload)
        with self._lock:
            self._zhi_to_eye_mat = value
            self._extrinsics_transform = None

    def set_extrinsics_transform(self, message: Any) -> None:
        """Validate and cache a TransformStamped extrinsics message."""
        frame_id = str(
            getattr(getattr(message, "header", None), "frame_id", "")
        ).strip()
        if frame_id == "zhi_Link":
            value = parse_transform_stamped_extrinsics(message)
            with self._lock:
                self._zhi_to_eye_mat = value
                self._extrinsics_transform = None
        elif frame_id == "base_link":
            parse_transform_stamped_extrinsics(
                message, waist_positions=(0.0, 0.0, 0.0)
            )
            with self._lock:
                self._extrinsics_transform = message
                self._zhi_to_eye_mat = None
        else:
            parse_transform_stamped_extrinsics(message)

    def synchronized(
        self,
    ) -> tuple[TimedValue, TimedValue, TimedValue, np.ndarray, np.ndarray]:
        """Return newest RGB with depth <=50 ms and joints <=20 ms."""
        with self._lock:
            if (
                not self._colors
                or self._intrinsic_mat is None
                or (
                    self._zhi_to_eye_mat is None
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
                waist = tuple(float(v) for v in joints.value[14:17])
                zhi_to_eye = parse_transform_stamped_extrinsics(
                    self._extrinsics_transform,
                    waist_positions=waist,
                )
            else:
                zhi_to_eye = self._zhi_to_eye_mat.copy()
            return (
                color,
                depth,
                joints,
                self._intrinsic_mat.copy(),
                zhi_to_eye,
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


class _InferenceRequestConfig(Protocol):
    instruction: str
    depth_units_per_meter: float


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
    config: _InferenceRequestConfig,
    right_hand_observation: float,
    left_hand_observation: float,
    remaining_actions: np.ndarray | None,
    delay_horizon: int,
) -> tuple[dict[str, tuple[str, bytes, str]], dict[str, str], int]:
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
    return files, form, joints.timestamp_ns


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


def _state_is_stale(
    now_monotonic_s: float,
    received_monotonic_s: float,
    timeout_s: float,
) -> bool:
    """Check freshness using only the receiving host's monotonic clock."""
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if not math.isfinite(now_monotonic_s) or not math.isfinite(
        received_monotonic_s
    ):
        raise ValueError("monotonic timestamps must be finite")
    if now_monotonic_s < received_monotonic_s:
        raise ValueError("monotonic clock moved backwards")
    return now_monotonic_s - received_monotonic_s > timeout_s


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
        import sensor_msgs.msg as _sensor_msgs_msg
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import String

        CameraInfo = getattr(_sensor_msgs_msg, "CameraInfo", None)
        try:
            from geometry_msgs.msg import TransformStamped
        except ImportError:
            TransformStamped = None
        try:
            from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        except ImportError:
            MutuallyExclusiveCallbackGroup = None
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
            self.observations = ObservationBuffer()
            lower, upper = load_arm_joint_limits(config.urdf_path)
            self._check_legacy_dagger_tracking = (
                config.enable_dagger
                and config.robot_interface is RobotInterface.LEGACY
            )
            arm_velocity = config.max_arm_velocity_rad_s
            if self._check_legacy_dagger_tracking:
                arm_velocity = min(
                    arm_velocity, _LEGACY_DAGGER_ARM_VELOCITY_RAD_S
                )
            self.limiter = ArmCommandLimiter(
                lower,
                upper,
                arm_velocity,
                max_acceleration_rad_s2=config.max_arm_acceleration_rad_s2,
            )
            self._default_joint_positions = np.asarray(
                DEFAULT_JOINT_POSITIONS, dtype=np.float64
            )
            if np.any(self._default_joint_positions[:14] < lower) or np.any(
                self._default_joint_positions[:14] > upper
            ):
                raise ValueError(
                    "default arm posture is outside the HC-TJ URDF limits"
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
            self._control_window = self._gate.snapshot()["window_id"]
            self._resume_stamp_ns = 0
            self._replan_cutoff_s = -math.inf
            self._auto_grant: tuple[str, str, int] | None = None
            self._jump_rejections = 0
            self._relay = None
            self._motion: MotionInterface | None = None
            self._motion_publishers = {}
            self._hand_received = -math.inf
            self._hand_stamp_ns = 0
            self._last_request = -math.inf
            self._last_observation_timestamp_ns: int | None = None
            self._latency_ewma: float | None = None
            self._native_actions: np.ndarray | None = None
            self._native_started = 0.0
            self._received_action_chunk = False
            self._right_hand_observation = 0.0
            self._left_hand_observation = 0.0
            self._fault: str | None = None
            self._feedback_pause: str | None = None
            self._feedback_stable_since: float | None = None
            self._feedback_last_good: tuple[int, float] | None = None
            self._feedback_manual_grant: tuple[str, str, int] | None = None
            self._feedback_timing: dict[str, Any] = {}
            self._reset_complete = (
                not config.enable_control
                or config.enable_dagger
                or config.robot_interface is RobotInterface.MOTION
            )
            self._reset_limiter_initialized = False
            self._diag_lock = threading.Lock()
            self._diagnostic_counts = Counter()
            self._diagnostic_previous = Counter()
            self._authority_events = deque(maxlen=16)
            self._diagnostic_time = time.monotonic()
            self._last_publish_time = None
            self._gripper_targets: dict[str, float] = {}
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
            # Use BEST_EFFORT with bounded 10-sample (~100 ms) history so a
            # transient client stall or UDP drop never causes RELIABLE
            # head-of-line blocking or a 600+ ms FIFO backlog, while retaining
            # enough history for +/-20 ms camera alignment.
            joint_feedback_qos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self._joint_cb_group = (
                MutuallyExclusiveCallbackGroup()
                if MutuallyExclusiveCallbackGroup is not None
                else None
            )
            self._camera_cb_group = (
                MutuallyExclusiveCallbackGroup()
                if MutuallyExclusiveCallbackGroup is not None
                else None
            )
            camera_sub_kwargs = (
                {"callback_group": self._camera_cb_group}
                if self._camera_cb_group is not None
                else {}
            )
            joint_sub_kwargs = (
                {"callback_group": self._joint_cb_group}
                if self._joint_cb_group is not None
                else {}
            )
            self.create_subscription(
                CompressedImage,
                config.color_topic,
                self._on_color,
                latest_best_effort,
                **camera_sub_kwargs,
            )
            self.create_subscription(
                CompressedImage,
                config.depth_topic,
                self._on_depth,
                latest_best_effort,
                **camera_sub_kwargs,
            )
            self.create_subscription(
                JointState,
                config.joint_state_topic,
                self._on_joints,
                joint_feedback_qos,
                **joint_sub_kwargs,
            )
            if config.calibration_topic.endswith("/camera_info"):
                if CameraInfo is None:
                    raise RuntimeError(
                        "sensor_msgs.msg.CameraInfo is required for "
                        f"{config.calibration_topic}"
                    )
                self.create_subscription(
                    CameraInfo,
                    config.calibration_topic,
                    self._on_camera_info,
                    latched,
                    **camera_sub_kwargs,
                )
            else:
                self.create_subscription(
                    String,
                    config.calibration_topic,
                    self._on_calibration,
                    latched,
                )
            if config.extrinsics_format == "transform_stamped":
                if TransformStamped is None:
                    raise RuntimeError(
                        "geometry_msgs.msg.TransformStamped is required for "
                        "extrinsics_format='transform_stamped'"
                    )
                self.create_subscription(
                    TransformStamped,
                    config.extrinsics_topic,
                    self._on_extrinsics_transform,
                    latched,
                    **camera_sub_kwargs,
                )
            else:
                self.create_subscription(
                    String, config.extrinsics_topic, self._on_extrinsics, latched
                )

            self._command_qos = latest_best_effort
            if config.robot_interface is RobotInterface.MOTION:
                self.create_subscription(
                    String,
                    config.robot_info_topic,
                    self._on_robot_info,
                    latched,
                )
            if config.robot_interface is RobotInterface.MOTION:
                self.create_subscription(
                    JointState,
                    config.hand_state_topic,
                    self._on_hands,
                    latest_best_effort,
                    **camera_sub_kwargs,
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
            if (
                config.enable_control
                and config.robot_interface is RobotInterface.LEGACY
            ):
                self._joint_publisher = self.create_publisher(
                    JointState, config.joint_command_topic, latest_reliable
                )
                self._right_hand_publisher = self.create_publisher(
                    JointState,
                    config.right_hand_topic,
                    latest_best_effort,
                )
                self._left_hand_publisher = self.create_publisher(
                    JointState,
                    config.left_hand_topic,
                    latest_best_effort,
                )
            elif not config.enable_control:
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
                        "tracking_limit_rad": _LEGACY_DAGGER_TRACKING_LIMIT_RAD
                        if self._check_legacy_dagger_tracking
                        else None,
                        "arm_acceleration_rad_s2": (
                            config.max_arm_acceleration_rad_s2
                        ),
                        "step_rad": arm_velocity / config.control_hz,
                        "first_point_jump_rad": config.first_point_jump_rad,
                        "control_hz": config.control_hz,
                        "inference_hz": config.inference_hz,
                        "state_timeout_s": config.state_timeout_s,
                        "joint_feedback_qos": {
                            "reliability": (
                                "BEST_EFFORT"
                                if joint_feedback_qos.reliability
                                == ReliabilityPolicy.BEST_EFFORT
                                else "RELIABLE"
                            ),
                            "depth": joint_feedback_qos.depth,
                        },
                        "arm_lower": lower.tolist(),
                        "arm_upper": upper.tolist(),
                    }
                )
            )

        def _bump_diag(self, key: str, delta: int = 1) -> None:
            with self._diag_lock:
                self._diagnostic_counts[key] += delta

        def _log_diagnostics(self) -> None:
            """Emit bounded summaries without per-tick log I/O."""
            now = time.monotonic()
            elapsed = max(now - self._diagnostic_time, 1e-6)
            with self._diag_lock:
                counts = self._diagnostic_counts.copy()
                authority_events = list(self._authority_events)
                self._authority_events.clear()
            counts.update(
                position_clipped=self.limiter.position_clipped,
                velocity_clipped=self.limiter.velocity_clipped,
            )
            delta = counts - self._diagnostic_previous
            state = self._gate.snapshot() if self.config.enable_dagger else {}
            if authority_events:
                self.get_logger().info(
                    "[motion-authority] "
                    + json.dumps(authority_events)
                )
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
            if self.config.enable_dagger:
                self._gate.invalidate("client_fault")
                self._sync_control()
            with self._lock:
                first_fault = self._fault is None
                if first_fault:
                    self._fault = reason
                    self._native_actions = None
            if first_fault:
                self.get_logger().error(
                    f"Latched fault; restart required: {reason}"
                )
            else:
                self._bump_diag("repeated_faults")

        def _on_color(self, message: Any) -> None:
            self._bump_diag("color")
            try:
                self.observations.add_color(
                    _timestamp_ns(message), message.data
                )
            except ValueError as error:
                self._latch_fault(str(error))

        def _on_depth(self, message: Any) -> None:
            self._bump_diag("depth")
            try:
                self.observations.add_depth(
                    _timestamp_ns(message), message.data
                )
            except ValueError as error:
                self._latch_fault(str(error))

        def _on_joints(self, message: Any) -> None:
            self._bump_diag("joints")
            try:
                if self.config.robot_interface is RobotInterface.MOTION:
                    motion = self._motion
                    if motion is None:
                        return
                    positions = motion.feedback(
                        message.name, message.position
                    )
                elif tuple(message.name) != CONTROL_JOINT_NAMES:
                    raise ValueError(
                        "joint feedback order does not match HC-TJ "
                        "17-axis order"
                    )
                else:
                    positions = np.asarray(message.position)
                self.observations.add_joints(_timestamp_ns(message), positions)
            except ValueError as error:
                self._latch_fault(str(error))

        def _on_robot_info(self, message: Any) -> None:
            try:
                motion = MotionInterface.from_info(
                    json.loads(message.data),
                    identity_mapping=self.config.motion_identity_mapping,
                )
                if 1 / self.config.control_hz >= motion.servo_lease_s:
                    raise ValueError(
                        "control_hz is too slow for the Motion servo lease"
                    )
                with self._lock:
                    if self._motion is not None:
                        if self._motion != motion:
                            raise ValueError(
                                "Motion profile changed; restart and "
                                "verify mapping"
                            )
                        return
                    self._motion = motion
                    if self.config.enable_control:
                        self._motion_publishers = {
                            topic: self.create_publisher(
                                JointState, topic, self._command_qos
                            )
                            for topic in motion.topics
                        }
            except (ValueError, TypeError) as error:
                self._latch_fault(str(error))

        def _on_hands(self, message: Any) -> None:
            try:
                stamp = _timestamp_ns(message)
                age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
                if not -0.05 <= age <= self.config.state_timeout_s:
                    return
                right, left = measured_hand_closures(
                    message.name, message.position
                )
                with self._lock:
                    if stamp <= self._hand_stamp_ns:
                        return
                    (
                        self._right_hand_observation,
                        self._left_hand_observation,
                    ) = right, left
                    self._hand_received, self._hand_stamp_ns = (
                        time.monotonic(),
                        stamp,
                    )
            except ValueError as error:
                self.get_logger().warning(
                    f"Rejected measured hand feedback: {error}"
                )

        def _on_ownership(self, message: Any) -> None:
            try:
                with self._gate.lock:
                    data = json.loads(message.data)
                    self._gate.update_ownership(
                        data,
                        self.get_clock().now().nanoseconds,
                    )
                    timing = self._gate.snapshot().get("timing", {})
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
                    if self._feedback_pause is not None:
                        self._poll_feedback_recovery()
                        state = self._gate.snapshot()
                        owner = state["ownership"]
                        stable = (
                            self._feedback_stable_since is not None
                            and time.monotonic() - self._feedback_stable_since
                            >= 1.0
                        )
                        # Use only the snapshot actually accepted by the gate,
                        # never an out-of-order or stale incoming message.
                        fresh = (
                            owner.get("sequence") == data.get("sequence")
                            and -0.05
                            <= (
                                self.get_clock().now().nanoseconds
                                - data["published_stamp_ns"]
                            )
                            * 1e-9
                            <= self._gate.timeout_s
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
                            self._bump_diag("feedback_rearmed")
                            self.get_logger().info(
                                "Feedback recovered; manual-to-AUTO accepted; "
                                "waiting for fresh observations and actions"
                            )
                        self._gate.invalidate("feedback_recovery")
            except (ValueError, TypeError, KeyError):
                self._gate.invalidate("invalid ownership state")
            self._sync_control()

        def _clear_trajectory(self) -> None:
            """Drop queued output and RTC history under the action lock."""
            self._native_actions = None
            self._native_started = 0.0
            self._received_action_chunk = False
            self._last_publish_time = None
            self._latency_ewma = None
            self._resume_stamp_ns = self.get_clock().now().nanoseconds

        def _sync_control(self) -> dict[str, Any]:
            with self._gate.lock:
                state = self._gate.snapshot()
                if state["window_id"] == self._control_window:
                    return state
                with self._diag_lock:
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
                    state = self._gate.snapshot()
                    if not self._gate.allows(window) or not self._relay.ready(
                        window
                    ):
                        return
                    if state["ownership"]["dagger_enabled"]:
                        with self._lock:
                            self._clear_trajectory()
                            self._replan_cutoff_s = time.monotonic()
                            self._jump_rejections += 1
                            self._bump_diag("jump_chunks_rejected")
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

        def _hands_ready(self) -> bool:
            # Legacy hands keep the v1 open-loop contract in DAgger too.
            if self.config.robot_interface is RobotInterface.LEGACY:
                return True
            ready = (
                time.monotonic() - self._hand_received
                <= self.config.state_timeout_s
                and (
                    not self.config.enable_dagger
                    or self._hand_stamp_ns > self._resume_stamp_ns
                )
            )
            if not ready and self.config.enable_dagger:
                with self._gate.lock:
                    if self._received_action_chunk or (
                        self._future is not None
                        and self._future_window == self._control_window
                    ):
                        self._gate.invalidate("measured hand feedback stale")
                        self._sync_control()
            return ready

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
                self._bump_diag("chunk_fully_elapsed")
                return actions[-1:], len(actions) - 1
            return sample_actions(
                actions, elapsed + np.arange(steps) / ACTION_HZ
            ), len(actions) - steps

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
                # All control backends require synchronized robot/client ROS
                # clocks, including legacy reset and limiter reseeding.
                if not -0.05 <= age <= self.config.state_timeout_s:
                    reason = "future" if age < -0.05 else "old"
                    raise _FeedbackTimingError(
                        f"joint feedback source stamp is stale ({reason}): "
                        + detail
                    )

        def _pause_feedback(
            self, error: ValueError, *, reason: str = "feedback_timing"
        ) -> None:
            """Stop output and rearm only after stable feedback and manual control."""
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
                self._clear_trajectory()
                # Keep the worker bounded, but make even an already-completed
                # pre-fault response unusable when it is eventually drained.
                self._future_window = ""
                self._bump_diag("feedback_pauses")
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
                    self._bump_diag("completed")
                    self._request_elapsed_ms = elapsed * 1000
                    # Invalidated results and errors cannot poison a new
                    # execution session.
                    if actions is not None and (
                        state is None
                        or (
                            self._gate.allows(future_window)
                            and self._relay.ready(future_window)
                        )
                    ):
                        starting = (
                            state is not None
                            and state["ownership"]["dagger_enabled"]
                            and not self._received_action_chunk
                        )
                        remaining, response_index = self._execution_chunk(
                            actions, elapsed, starting
                        )
                        if len(remaining) == 0:
                            self._bump_diag("expired_start_chunks")
                            self._inference_wait = "expired_start_prediction"
                            return
                        feedback_sample = self.observations.latest_joints()
                        self._check_feedback_freshness(feedback_sample)
                        feedback = feedback_sample.value[:14]
                        try:
                            validate_action_chunk(
                                remaining,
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
                            if state is not None and (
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
                            self._native_actions, self._native_started = (
                                remaining.copy()
                                if starting
                                else actions.copy(),
                                time.monotonic()
                                if starting
                                else now - elapsed,
                            )
                            if not self._received_action_chunk:
                                self.limiter.reset(feedback)
                                self._last_publish_time = None
                                self._bump_diag("limiter_resets")
                            self._received_action_chunk = True
                            self._jump_rejections = 0
                            self._bump_diag("chunks_accepted")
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
            if _state_is_stale(
                now,
                snapshot[0].received_monotonic_s,
                self.config.camera_timeout_s,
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
            if allowed and (
                self.config.enable_dagger
                or self.config.robot_interface is RobotInterface.MOTION
            ):
                if not self._hands_ready():
                    self._inference_wait = "measured_hands_stale"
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
            if state is not None:
                form.update(
                    control_window=window,
                    control_server=self._relay.server_instance,
                )
            self._last_request = now
            self._last_observation_timestamp_ns = snapshot[0].timestamp_ns
            self._bump_diag("requests")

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
            files, form, _ = _build_request(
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

        def _other_publishers(self, topic: str) -> list[str]:
            return _other_publisher_names(
                self.get_publishers_info_by_topic(topic),
                self.get_name(),
                self.get_namespace(),
            )

        def _control_tick(self) -> None:
            self._control_wait = "ready"
            # Permission invalidation and final arm/hand publication share this
            # lock, including the legacy initial posture branch.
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
                    if not self._hands_ready():
                        self._control_wait = "measured_hands_stale"
                        return
                self._control_tick_permitted()

        def _control_tick_permitted(self) -> None:
            if not self.config.enable_control or self.fault is not None:
                self._control_wait = "disabled_or_fault"
                return
            if (
                self.config.robot_interface is RobotInterface.MOTION
                and self._motion is None
            ):
                return
            with self._lock:
                if (
                    self._reset_complete
                    and self._native_actions is None
                    and not self._received_action_chunk
                ):
                    self._control_wait = "awaiting_first_action"
                    return
            if not self.config.allow_competing_publishers:
                topics = (
                    self._motion.topics
                    if self._motion is not None
                    else (
                        self.config.joint_command_topic,
                        self.config.right_hand_topic,
                        self.config.left_hand_topic,
                    )
                )
                for topic in topics:
                    if publishers := self._other_publishers(topic):
                        self._latch_fault(
                            f"competing publishers on {topic}: {publishers}"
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
                            if not self._received_action_chunk:
                                return
                            raise ValueError("action trajectory is empty")
                        elapsed = max(0.0, now - self._native_started)
                        if elapsed >= len(self._native_actions) / ACTION_HZ:
                            self._bump_diag("tail_hold_ticks")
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
                joint_message = JointState()
                joint_message.header.stamp = self.get_clock().now().to_msg()
                joint_message.name = list(CONTROL_JOINT_NAMES)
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
                if self._check_legacy_dagger_tracking:
                    measured = feedback_sample.value[:14]
                    error = np.abs(arm - measured)
                    joint = int(np.argmax(error))
                    deviation = float(error[joint])
                    self._tracking_error_max_rad = max(
                        self._tracking_error_max_rad, deviation
                    )
                    if deviation > _LEGACY_DAGGER_TRACKING_LIMIT_RAD:
                        self._bump_diag("tracking_limit_pauses")
                        self._pause_feedback(
                            ValueError(
                                "arm command exceeds measured tracking limit: "
                                f"joint={CONTROL_JOINT_NAMES[joint]} "
                                f"target_rad={arm[joint]:.6f} "
                                f"measured_rad={measured[joint]:.6f} "
                                f"error_rad={deviation:.6f} "
                                f"limit_rad={_LEGACY_DAGGER_TRACKING_LIMIT_RAD:.6f}"
                            ),
                            reason="target_tracking_error",
                        )
                        return
                if self._motion is not None:
                    for topic, names, positions in self._motion.commands(arm):
                        message = JointState()
                        message.header.stamp = joint_message.header.stamp
                        message.name, message.position = list(names), positions
                        self._motion_publishers[topic].publish(message)
                else:
                    if (
                        action is not None
                        and self.config.hand_command_mode == "legacy_fingers"
                    ):
                        # Match legacy X1 teleop: virtual angle in the
                        # combined action when legacy_fingers mode is enabled.
                        step = 3.5 / self.config.control_hz
                        for name, closure in (
                            ("R_ban", action[7]),
                            ("L_ban", action[15]),
                        ):
                            previous = self._gripper_targets.get(name, 0.0)
                            target = float(np.clip(closure, 0, 1)) * 1.5707
                            position = float(
                                np.clip(
                                    target, previous - step, previous + step
                                )
                            )
                            self._gripper_targets[name] = position
                            joint_message.name.append(name)
                            joint_message.position.append(position)
                    self._joint_publisher.publish(joint_message)
                published = time.monotonic()
                if self._last_publish_time is not None:
                    self._publish_gap_max_ms = max(
                        self._publish_gap_max_ms,
                        (published - self._last_publish_time) * 1000,
                    )
                self._last_publish_time = published
                self._bump_diag("published")
                if self._motion is not None:
                    return  # Hands must never bypass HC through legacy topics.

                if action is None:
                    if reset_complete:
                        self.get_logger().info(
                            "default HC-TJ posture reached; inference enabled"
                        )
                    return

                for side, closure, publisher in (
                    ("right", action[7], self._right_hand_publisher),
                    ("left", action[15], self._left_hand_publisher),
                ):
                    hand_message = JointState()
                    hand_message.header.stamp = joint_message.header.stamp
                    if self.config.hand_command_mode == "fingers_with_bin":
                        names, positions = hand_command_with_binary(
                            side, float(closure)
                        )
                        hand_message.name = list(names)
                        hand_message.position = positions.tolist()
                    elif self.config.hand_command_mode == "gripper":
                        names, positions = gripper_hand_command(float(closure))
                        hand_message.name = list(names)
                        hand_message.position = positions.tolist()
                    else:
                        names, positions = hand_command(side, float(closure))
                        hand_message.name = list(names)
                        hand_message.position = positions.tolist()
                        hand_message.name.append(
                            "R_ban" if side == "right" else "L_ban"
                        )
                        hand_message.position.append(float(closure >= 0.5))
                    publisher.publish(hand_message)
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
    repository_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument(
        "--urdf-path",
        type=Path,
        default=repository_root / "projects/holobrain/assets/hc_tj_robot.urdf",
    )
    parser.add_argument("--depth-units-per-meter", type=float, required=True)
    parser.add_argument("--enable-control", action="store_true")
    parser.add_argument(
        "--robot-interface",
        type=RobotInterface,
        choices=list(RobotInterface),
        default=RobotInterface.LEGACY,
    )
    parser.add_argument("--motion-identity-mapping", action="store_true")
    parser.add_argument("--enable-dagger", action="store_true")
    parser.add_argument(
        "--control-token", default=os.environ.get("HC_TJ_GATEWAY_TOKEN", "")
    )
    parser.add_argument(
        "--ownership-topic", default="/status/control/ownership"
    )
    parser.add_argument("--robot-info-topic", default="/status/robot/info")
    parser.add_argument(
        "--hand-state-topic", default="/observation/hands/joint_states"
    )
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument(
        "--max-arm-acceleration-rad-s2",
        type=float,
        default=1.0,
        help="Command acceleration limit retained across inference chunks",
    )
    parser.add_argument("--allow-competing-publishers", action="store_true")
    parser.add_argument("--inference-hz", type=float, default=2.0)
    parser.add_argument("--request-timeout-s", type=float, default=30.0)
    parser.add_argument("--camera-timeout-s", type=float, default=1.0)
    parser.add_argument("--state-timeout-s", type=float, default=0.25)
    parser.add_argument(
        "--first-point-jump-rad",
        type=float,
        default=float(os.environ.get("HC_TJ_FIRST_POINT_JUMP_RAD", "0.30")),
    )
    for name, default in (
        ("color-topic", "/observation/cameras/head/color/compressed"),
        ("depth-topic", "/observation/cameras/head/depth/compressed"),
        ("calibration-topic", "/observation/cameras/head/camera_info"),
        ("extrinsics-topic", "/observation/cameras/head/extrinsics"),
        ("joint-state-topic", "/observation/joint_states"),
        ("joint-command-topic", "/hc_teleop/joint_cmd"),
        ("right-hand-topic", "/hc_teleop/joint_cmd_finger_right"),
        ("left-hand-topic", "/hc_teleop/joint_cmd_finger_left"),
    ):
        parser.add_argument(f"--{name}", default=default)
    parser.add_argument(
        "--extrinsics-format",
        choices=("transform_stamped", "json"),
        default="transform_stamped",
    )
    parser.add_argument(
        "--hand-command-mode",
        choices=("fingers_with_bin", "gripper", "legacy_fingers"),
        default="fingers_with_bin",
    )
    return HcTjAsyncClientConfig(**vars(parser.parse_args()))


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
