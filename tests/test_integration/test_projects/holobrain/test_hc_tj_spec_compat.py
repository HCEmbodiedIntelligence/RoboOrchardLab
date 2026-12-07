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

"""Compatibility tests for the X1/X1L MCAP & ROS2 deployment spec."""

from __future__ import annotations
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from projects.holobrain.scripts import hc_tj_async_client as client
from projects.holobrain.scripts.hc_tj_async_core import (
    CONTROL_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    RIGHT_HAND_JOINT_NAMES,
    base_to_zhi_transform,
    gripper_hand_command,
    hand_command,
    hand_command_with_binary,
    parse_camera_info_msg,
    parse_transform_stamped_extrinsics,
)


def _import_convert_hc_tj_mcap():
    """Use dataset stubs when the optional converter runtime is absent."""
    try:
        from projects.holobrain.scripts import convert_hc_tj_mcap as module

        return module
    except ModuleNotFoundError:

        class _Dummy:
            pass

        stubs = {
            "robo_orchard_lab": {},
            "robo_orchard_lab.dataset": {},
            "robo_orchard_lab.dataset.datatypes": {
                k: _Dummy
                for k in (
                    "BatchCameraDataEncoded",
                    "BatchCameraDataEncodedFeature",
                    "BatchFrameTransform",
                    "BatchJointsState",
                    "BatchJointsStateFeature",
                    "Distortion",
                )
            },
            "robo_orchard_lab.dataset.robot": {},
            "robo_orchard_lab.dataset.robot.packaging": {
                k: _Dummy
                for k in (
                    "DataFrame",
                    "DatasetPackaging",
                    "EpisodeData",
                    "EpisodeMeta",
                    "EpisodePackaging",
                    "InstructionData",
                    "RobotData",
                    "RobotDescriptionFormat",
                    "TaskData",
                )
            },
        }
        for mod_name, attrs in stubs.items():
            if mod_name not in sys.modules:
                mod = ModuleType(mod_name)
                for attr, val in attrs.items():
                    setattr(mod, attr, val)
                sys.modules[mod_name] = mod
        from projects.holobrain.scripts import convert_hc_tj_mcap as module

        return module


conv = _import_convert_hc_tj_mcap()


@dataclass
class _FakeJointState:
    header: Any = None
    name: list[str] = field(default_factory=list)
    position: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    velocity: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    effort: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )


def _make_camera_info(
    width: int = 640,
    height: int = 480,
    fx: float = 610.0,
    fy: float = 611.0,
    cx: float = 320.5,
    cy: float = 240.5,
    d: list[float] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        width=width,
        height=height,
        k=[fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
        d=[0.01, -0.02, 0.001, -0.002, 0.0] if d is None else d,
    )


def _make_transform_stamped(
    frame_id: str,
    child_frame_id: str,
    mat: np.ndarray,
    sec: int = 1,
    nanosec: int = 0,
) -> SimpleNamespace:
    qx, qy, qz, qw = Rotation.from_matrix(mat[:3, :3]).as_quat()
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame_id,
            stamp=SimpleNamespace(sec=sec, nanosec=nanosec),
        ),
        child_frame_id=child_frame_id,
        transform=SimpleNamespace(
            translation=SimpleNamespace(
                x=float(mat[0, 3]), y=float(mat[1, 3]), z=float(mat[2, 3])
            ),
            rotation=SimpleNamespace(x=qx, y=qy, z=qz, w=qw),
        ),
    )


def _sample_zhi_to_cam() -> np.ndarray:
    angle_z = 0.25
    angle_y = -0.35
    rz = np.array(
        [
            [np.cos(angle_z), -np.sin(angle_z), 0.0],
            [np.sin(angle_z), np.cos(angle_z), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    ry = np.array(
        [
            [np.cos(angle_y), 0.0, np.sin(angle_y)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle_y), 0.0, np.cos(angle_y)],
        ]
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rz @ ry
    mat[:3, 3] = np.array([0.095, -0.012, 0.565], dtype=np.float64)
    return mat


def test_core_base_to_zhi_and_transform_stamped_round_trip() -> None:
    t_zero = base_to_zhi_transform(0.0, 0.0, 0.0)
    np.testing.assert_allclose(t_zero[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(
        t_zero[:3, 3],
        np.array(
            [
                0.14903 + 0.0026826,
                -0.072533 + 0.00018389 - 0.0066,
                0.347 + 0.37383 + 0.35,
            ]
        ),
        atol=1e-12,
    )

    waist = (0.18, -0.27, 0.42)
    t_zhi_to_cam = _sample_zhi_to_cam()
    t_base_to_cam = base_to_zhi_transform(*waist) @ t_zhi_to_cam

    msg_base = _make_transform_stamped(
        "base_link", "camera_head", t_base_to_cam
    )
    parsed_from_base = parse_transform_stamped_extrinsics(
        msg_base, waist_positions=waist
    )
    np.testing.assert_allclose(
        parsed_from_base, np.linalg.inv(t_zhi_to_cam), atol=1e-12
    )

    msg_zhi = _make_transform_stamped("zhi_Link", "camera_head", t_zhi_to_cam)
    parsed_from_zhi = parse_transform_stamped_extrinsics(msg_zhi)
    np.testing.assert_allclose(
        parsed_from_zhi, np.linalg.inv(t_zhi_to_cam), atol=1e-12
    )

    with pytest.raises(ValueError, match="waist_positions"):
        parse_transform_stamped_extrinsics(msg_base)
    with pytest.raises(ValueError, match="unsupported extrinsics frame_id"):
        parse_transform_stamped_extrinsics(
            _make_transform_stamped("world", "camera_head", t_zhi_to_cam)
        )


def test_core_camera_info_and_gripper_command() -> None:
    intrinsic = parse_camera_info_msg(_make_camera_info())
    expected = np.eye(4, dtype=np.float64)
    expected[0, 0], expected[1, 1] = 610.0, 611.0
    expected[0, 2], expected[1, 2] = 320.5, 240.5
    np.testing.assert_allclose(intrinsic, expected, atol=1e-12)

    with pytest.raises(ValueError, match="CameraInfo"):
        parse_camera_info_msg(_make_camera_info(fx=0.0))

    names, pos = gripper_hand_command(0.49)
    assert names == ("gripper", "gripper_bin")
    np.testing.assert_allclose(pos, [0.49, 0.0])

    names, pos = gripper_hand_command(1.3)
    assert names == ("gripper", "gripper_bin")
    np.testing.assert_allclose(pos, [1.0, 1.0])

    names, pos = gripper_hand_command(-0.2)
    np.testing.assert_allclose(pos, [0.0, 0.0])

    r_names, r_pos = hand_command_with_binary("right", 0.5)
    assert r_names == (*RIGHT_HAND_JOINT_NAMES, "gripper_bin")
    assert len(r_pos) == 11 and r_pos[-1] == 1.0
    _, base_r = hand_command("right", 0.5)
    np.testing.assert_allclose(r_pos[:10], base_r)

    l_names, l_pos = hand_command_with_binary("left", 0.49)
    assert l_names == (*LEFT_HAND_JOINT_NAMES, "gripper_bin")
    assert len(l_pos) == 11 and l_pos[-1] == 0.0


def test_convert_camera_info_and_moving_waist_extrinsics() -> None:
    profile = conv.profiles.ROBOT_PROFILES["X1"]
    camera = profile.cameras[0]
    calibration = conv._parse_calibration(_make_camera_info(), 0, camera)
    assert calibration.image_hw == (480, 640)
    assert calibration.intrinsic_mat.dtype == np.float32
    np.testing.assert_allclose(
        calibration.distortion, [0.01, -0.02, 0.001, -0.002, 0.0], atol=1e-6
    )
    empty = conv._parse_calibration(_make_camera_info(d=[]), 0, camera)
    np.testing.assert_array_equal(empty.distortion, np.zeros(5))
    with pytest.raises(ValueError, match="changes within the episode"):
        conv._check_static_camera(
            {camera.calibration: [calibration, empty]}, camera
        )

    # The camera pose in zhi_Link stays fixed while the waist moves.
    t_zhi_to_cam = _sample_zhi_to_cam()
    joint_states = []
    extrinsics_samples = []
    for step, waist in enumerate(
        [(0.0, 0.0, 0.0), (0.15, -0.22, 0.35), (-0.1, 0.3, -0.4)]
    ):
        ts = 1_000_000_000 + step * 50_000_000
        joint_msg = _FakeJointState(
            name=list(CONTROL_JOINT_NAMES),
            position=np.array([0.0] * 14 + list(waist), dtype=np.float64),
        )
        joint_states.append(
            conv._parse_joint_sample(
                joint_msg, ts, profile.joint_state, profile
            )
        )
        t_base_to_cam = base_to_zhi_transform(*waist) @ t_zhi_to_cam
        # At the midpoint the incoming X1 interface selects the later state.
        pose_stamp = ts - 25_000_000 if step == 1 else ts + 1_000_000
        extrinsics_samples.append(
            (
                pose_stamp,
                _make_transform_stamped(
                    "base_link", "camera_head", t_base_to_cam
                ),
            )
        )

    def check_poses():
        poses, atol = conv._resolve_stamped_poses(
            extrinsics_samples, joint_states, profile, camera
        )
        conv._check_static_camera(
            {
                camera.calibration: [calibration],
                camera.extrinsics: poses,
                camera.color: [],
                camera.depth: [],
            },
            camera,
            pose_atol=atol,
        )
        return poses

    for pose in check_poses():
        np.testing.assert_allclose(pose.xyz, t_zhi_to_cam[:3, 3], atol=1e-5)
        rotation = Rotation.from_quat(pose.quat_wxyz[[1, 2, 3, 0]])
        np.testing.assert_allclose(
            rotation.as_matrix(), t_zhi_to_cam[:3, :3], atol=1e-5
        )

    # Corrupt one frame to verify consistency rejection.
    bad_mat = t_zhi_to_cam.copy()
    bad_mat[0, 3] += 0.05
    extrinsics_samples.append(
        (
            2_000_000_000,
            _make_transform_stamped(
                "base_link",
                "camera_head",
                base_to_zhi_transform(-0.1, 0.3, -0.4) @ bad_mat,
            ),
        )
    )
    with pytest.raises(ValueError, match="changes? within the episode"):
        check_poses()


@pytest.mark.parametrize(
    "side, names, values, binary",
    [
        (
            "right",
            [*RIGHT_HAND_JOINT_NAMES, "gripper_bin"],
            [0.65] * 10 + [1],
            1,
        ),
        (
            "left",
            [*LEFT_HAND_JOINT_NAMES, "gripper_bin"],
            [0.25] * 10 + [0],
            0,
        ),
        ("right", ["gripper", "gripper_bin"], [0.82, 1], 1),
        ("right", ["unused", "R_ban"], [0.2, 0], 0),
    ],
)
def test_convert_x1_hand_projection(side, names, values, binary) -> None:
    profile = conv.profiles.ROBOT_PROFILES["X1"]
    topic = profile.right_hand if side == "right" else profile.left_hand
    msg = _FakeJointState(name=names, position=np.array(values))
    assert (
        conv._parse_finger_sample(msg, 100, topic, profile).position == binary
    )


@pytest.mark.parametrize(
    "values, error", [([0.5, 0.5], "binary"), ([1.5, 1.0], "continuous value")]
)
def test_convert_x1_invalid_gripper(values, error) -> None:
    profile = conv.profiles.ROBOT_PROFILES["X1"]
    msg = _FakeJointState(
        name=["gripper", "gripper_bin"], position=np.array(values)
    )
    with pytest.raises(ValueError, match=error):
        conv._parse_finger_sample(msg, 100, profile.left_hand, profile)


@pytest.fixture
def urdf_file(tmp_path: Path) -> Path:
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        "<robot>"
        + "".join(
            f'<joint name="{name}"><limit lower="-4" upper="4"/></joint>'
            for name in CONTROL_JOINT_NAMES[:14]
        )
        + "</robot>"
    )
    return urdf


@pytest.fixture
def fake_ros(monkeypatch: pytest.MonkeyPatch):
    class Message:
        def __init__(self) -> None:
            self.header = SimpleNamespace(
                stamp=SimpleNamespace(sec=1, nanosec=0)
            )
            self.name: list[str] = []
            self.position: list[float] = []
            self.data = ""

    class Publisher:
        def __init__(self) -> None:
            self.messages: list[Any] = []

        def publish(self, message: Any) -> None:
            self.messages.append(message)

    class Node:
        def __init__(self, name: str) -> None:
            self.name = name
            self.subscriptions: dict[str, tuple[Any, Any, Any]] = {}
            self.publishers: dict[str, Publisher] = {}
            self.timers: list[tuple[float, Any]] = []
            self.now_ns = 1_000_000_000

        def create_subscription(self, kind, topic, callback, qos):
            self.subscriptions[topic] = (kind, callback, qos)

        def create_publisher(self, kind, topic, qos):
            pub = Publisher()
            pub.qos = qos
            self.publishers[topic] = pub
            return pub

        def create_timer(self, period, callback):
            self.timers.append((period, callback))

        def get_clock(self):
            return SimpleNamespace(
                now=lambda: SimpleNamespace(
                    nanoseconds=self.now_ns,
                    to_msg=lambda: SimpleNamespace(
                        sec=self.now_ns // 1_000_000_000,
                        nanosec=self.now_ns % 1_000_000_000,
                    ),
                )
            )

        def get_publishers_info_by_topic(self, topic):
            return []

        def get_name(self):
            return self.name

        def get_namespace(self):
            return "/"

        def get_logger(self):
            return SimpleNamespace(
                info=lambda *a: None,
                warning=lambda *a: None,
                error=lambda *a: None,
            )

        def destroy_node(self):
            return True

    class Relay:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def snapshot(self) -> dict[str, Any]:
            return {
                "ownership": "inference",
                "window_id": "win-1",
                "resume_stamp_ns": 0,
            }

        def send_motion(self, *args, **kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    class CameraInfo(Message):
        pass

    class TransformStamped(Message):
        pass

    for mod_name, mod in {
        "rclpy.node": SimpleNamespace(Node=Node),
        "rclpy.qos": SimpleNamespace(
            QoSProfile=lambda **kwargs: SimpleNamespace(**kwargs),
            DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL="latched"),
            HistoryPolicy=SimpleNamespace(KEEP_LAST="latest"),
            ReliabilityPolicy=SimpleNamespace(
                RELIABLE="reliable", BEST_EFFORT="best_effort"
            ),
        ),
        "sensor_msgs": ModuleType("sensor_msgs"),
        "sensor_msgs.msg": SimpleNamespace(
            JointState=Message,
            CompressedImage=Message,
            CameraInfo=CameraInfo,
        ),
        "geometry_msgs.msg": SimpleNamespace(
            TransformStamped=TransformStamped
        ),
        "std_msgs.msg": SimpleNamespace(String=Message),
    }.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(client, "ControlRelay", Relay)
    nodes = []

    def create(cfg):
        node = client._ros_node_class()(cfg)
        nodes.append(node)
        return node

    yield SimpleNamespace(
        create=create,
        Message=Message,
        CameraInfo=CameraInfo,
        TransformStamped=TransformStamped,
    )
    for node in nodes:
        node.destroy_node()


def test_client_config_defaults_and_cli_options(
    urdf_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = client.HcTjAsyncClientConfig(
        server_url="http://localhost/holobrain/hc_tj_async/v1",
        instruction="pick",
        urdf_path=urdf_file,
        depth_units_per_meter=1000,
    )
    assert cfg.calibration_topic == "/observation/cameras/head/camera_info"
    assert cfg.extrinsics_topic == "/observation/cameras/head/extrinsics"
    assert cfg.extrinsics_format == "transform_stamped"
    assert cfg.hand_command_mode == "fingers_with_bin"

    with pytest.raises(ValueError, match="extrinsics_format"):
        client.HcTjAsyncClientConfig(
            server_url="http://localhost/holobrain/hc_tj_async/v1",
            instruction="pick",
            urdf_path=urdf_file,
            depth_units_per_meter=1000,
            extrinsics_format="bad",
        )
    with pytest.raises(ValueError, match="hand_command_mode"):
        client.HcTjAsyncClientConfig(
            server_url="http://localhost/holobrain/hc_tj_async/v1",
            instruction="pick",
            urdf_path=urdf_file,
            depth_units_per_meter=1000,
            hand_command_mode="bad",
        )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hc_tj_async_client.py",
            "--server-url",
            "http://localhost/holobrain/hc_tj_async/v1",
            "--instruction",
            "pick",
            "--urdf-path",
            str(urdf_file),
            "--depth-units-per-meter",
            "1000",
        ],
    )
    parsed = client._parse_args()
    assert parsed.calibration_topic == "/observation/cameras/head/camera_info"
    assert parsed.extrinsics_format == "transform_stamped"
    assert parsed.hand_command_mode == "fingers_with_bin"


def test_observation_buffer_camera_info_and_base_link_extrinsics() -> None:
    buf = client.ObservationBuffer()
    buf.set_camera_info(_make_camera_info())
    waist = (0.12, -0.34, 0.25)
    t_zhi_to_cam = _sample_zhi_to_cam()
    t_base_to_cam = base_to_zhi_transform(*waist) @ t_zhi_to_cam
    buf.set_extrinsics_transform(
        _make_transform_stamped("base_link", "camera_head", t_base_to_cam)
    )
    joints = np.zeros(17, dtype=np.float64)
    joints[14:17] = waist
    buf.add_color(1_000_000_000, b"rgb")
    buf.add_depth(1_000_000_000, b"depth")
    buf.add_joints(1_000_000_000, joints)

    _, _, _, intrinsic, zhi_to_eye = buf.synchronized()
    assert intrinsic[0, 0] == 610.0
    np.testing.assert_allclose(
        zhi_to_eye, np.linalg.inv(t_zhi_to_cam), atol=1e-12
    )


def test_client_node_subscribes_new_spec_and_publishes_gripper_only(
    urdf_file: Path, fake_ros
) -> None:
    cfg = client.HcTjAsyncClientConfig(
        server_url="http://localhost/holobrain/hc_tj_async/v1",
        instruction="pick",
        urdf_path=urdf_file,
        depth_units_per_meter=1000,
        enable_control=True,
    )
    node = fake_ros.create(cfg)
    assert node.subscriptions[cfg.calibration_topic][0] is fake_ros.CameraInfo
    assert (
        node.subscriptions[cfg.extrinsics_topic][0]
        is fake_ros.TransformStamped
    )

    node._reset_complete = node._received_action_chunk = True
    q = np.asarray(client.DEFAULT_JOINT_POSITIONS)
    node.limiter.reset(q[:14])
    node.now_ns += 10_000_000
    feedback_msg = fake_ros.Message()
    feedback_msg.name = list(CONTROL_JOINT_NAMES)
    feedback_msg.position = q.tolist()
    feedback_msg.header.stamp = node.get_clock().now().to_msg()
    node._on_joints(feedback_msg)
    node._native_actions = np.r_[q[:7], 0.85, q[7:14], 0.25][None, :]
    node._native_started = time.monotonic()
    node._control_tick()

    assert node.fault is None
    combined = node.publishers[cfg.joint_command_topic].messages[-1]
    assert combined.name == list(CONTROL_JOINT_NAMES)
    assert "R_ban" not in combined.name and "L_ban" not in combined.name

    right_msg = node.publishers[cfg.right_hand_topic].messages[-1]
    left_msg = node.publishers[cfg.left_hand_topic].messages[-1]
    exp_r_names, exp_r_pos = hand_command_with_binary("right", 0.85)
    exp_l_names, exp_l_pos = hand_command_with_binary("left", 0.25)
    assert right_msg.name == list(exp_r_names)
    np.testing.assert_allclose(right_msg.position, exp_r_pos)
    assert left_msg.name == list(exp_l_names)
    np.testing.assert_allclose(left_msg.position, exp_l_pos)

    # Legacy mode preserves 10-finger + R_ban/L_ban output for compatibility.
    legacy_cfg = replace(
        cfg,
        calibration_topic="/observation/cameras/head/calibration",
        extrinsics_format="json",
        hand_command_mode="legacy_fingers",
    )
    legacy_node = fake_ros.create(legacy_cfg)
    legacy_node._reset_complete = legacy_node._received_action_chunk = True
    legacy_node.limiter.reset(q[:14])
    legacy_node.now_ns += 10_000_000
    feedback_msg.header.stamp = legacy_node.get_clock().now().to_msg()
    legacy_node._on_joints(feedback_msg)
    legacy_node._native_actions = np.r_[q[:7], 0.85, q[7:14], 0.25][None, :]
    legacy_node._native_started = time.monotonic()
    legacy_node._control_tick()
    assert legacy_node.publishers[legacy_cfg.joint_command_topic].messages[
        -1
    ].name == (list(CONTROL_JOINT_NAMES) + ["R_ban", "L_ban"])
    expected_right_names, _ = hand_command("right", 0.85)
    assert legacy_node.publishers[legacy_cfg.right_hand_topic].messages[
        -1
    ].name == (list(expected_right_names) + ["R_ban"])
