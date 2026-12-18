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

from projects.holobrain.configs.hc_tj_mcap_profiles import (
    DEFAULT_X1_JOINT_POSITIONS,
    LIVE_ROBOT_PROFILES,
    ROBOT_PROFILES,
    X1,
    X1_REAL,
    X1L,
    X1L_REAL,
    HandCommandMode,
)
from projects.holobrain.scripts import hc_tj_async_client as client
from projects.holobrain.scripts.hc_tj_async_core import (
    ARM_JOINT_NAMES,
    CONTROL_JOINT_NAMES,
    HC_TJ_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    RIGHT_HAND_JOINT_NAMES,
    base_to_zhi_transform,
    camera_to_base_transform,
    gripper_hand_command,
    hand_command,
    hand_command_with_binary,
    parse_camera_info_msg,
    project_joint_positions,
    x1_camera_to_zhi_transform,
)
from projects.holobrain.scripts.replay_hc_tj_async import _replay_robot_profile
from projects.holobrain.scripts.simulate_hc_tj_async_e2e import (
    SimulatedRobot,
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
    parsed_from_base = np.linalg.inv(
        x1_camera_to_zhi_transform(msg_base, waist_positions=waist)
    )
    np.testing.assert_allclose(
        parsed_from_base, np.linalg.inv(t_zhi_to_cam), atol=1e-12
    )

    msg_zhi = _make_transform_stamped("zhi_Link", "camera_head", t_zhi_to_cam)
    parsed_from_zhi = np.linalg.inv(x1_camera_to_zhi_transform(msg_zhi))
    np.testing.assert_allclose(
        parsed_from_zhi, np.linalg.inv(t_zhi_to_cam), atol=1e-12
    )

    with pytest.raises(ValueError, match="waist_positions"):
        x1_camera_to_zhi_transform(msg_base)
    with pytest.raises(ValueError, match="unsupported extrinsics frame_id"):
        x1_camera_to_zhi_transform(
            _make_transform_stamped("world", "camera_head", t_zhi_to_cam)
        )


def test_core_camera_info_and_finger_command() -> None:
    intrinsic = parse_camera_info_msg(_make_camera_info())
    expected = np.eye(4, dtype=np.float64)
    expected[0, 0], expected[1, 1] = 610.0, 611.0
    expected[0, 2], expected[1, 2] = 320.5, 240.5
    np.testing.assert_allclose(intrinsic, expected, atol=1e-12)

    with pytest.raises(ValueError, match="CameraInfo"):
        parse_camera_info_msg(_make_camera_info(fx=0.0))

    r_names, r_pos = hand_command_with_binary("right", 0.5)
    assert r_names == (*RIGHT_HAND_JOINT_NAMES, "gripper_bin")
    assert len(r_pos) == 11 and r_pos[-1] == 1.0
    _, base_r = hand_command("right", 0.5)
    np.testing.assert_allclose(r_pos[:10], base_r)

    l_names, l_pos = hand_command_with_binary("left", 0.49)
    assert l_names == (*LEFT_HAND_JOINT_NAMES, "gripper_bin")
    assert len(l_pos) == 11 and l_pos[-1] == 0.0

    g_names, g_pos = gripper_hand_command(0.82)
    assert g_names == ("gripper", "gripper_bin")
    np.testing.assert_allclose(g_pos, [0.82, 1.0])
    _, g_open = gripper_hand_command(-0.2)
    np.testing.assert_allclose(g_open, [0.0, 0.0])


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
        conv._check_static_calibration(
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
        streams = {
            camera.calibration: [calibration],
            camera.extrinsics: poses,
            camera.color: [],
            camera.depth: [],
        }
        conv._check_static_calibration(streams, camera)
        conv._check_static_extrinsics(streams, camera, pose_atol=atol)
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


@pytest.mark.parametrize("profile_name", ["X1", "X1L"])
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
def test_convert_x1_and_x1l_hand_projection(
    profile_name, side, names, values, binary
) -> None:
    profile = conv.profiles.ROBOT_PROFILES[profile_name]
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
            self.server_instance = "srv"

        def start(self) -> None:
            pass

        def ready(self, window: str) -> bool:
            return True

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


def test_live_profile_only_changes_command_topics() -> None:
    expected_topics = (
        "/hc_teleop/joint_cmd",
        "/hc_teleop/joint_cmd_finger_right",
        "/hc_teleop/joint_cmd_finger_left",
    )
    assert X1_REAL.command_topics == expected_topics
    assert X1L_REAL.command_topics == expected_topics
    assert set(LIVE_ROBOT_PROFILES) == {"X1_REAL", "X1L_REAL"}
    assert (
        replace(
            X1_REAL,
            name=X1.name,
            joint_command=X1.joint_command,
            right_hand=X1.right_hand,
            left_hand=X1.left_hand,
        )
        == X1
    )
    assert (
        replace(
            X1L_REAL,
            name=X1L.name,
            joint_command=X1L.joint_command,
            right_hand=X1L.right_hand,
            left_hand=X1L.left_hand,
        )
        == X1L
    )
    assert X1_REAL.name not in conv.profiles.ROBOT_PROFILES
    assert X1L_REAL.name not in conv.profiles.ROBOT_PROFILES


def test_waist_prediction_is_a_model_choice_not_a_profile() -> None:
    waist = ("JGJ_Joint", "QGJ_Joint", "YGJ_Joint", "QG_Joint")
    assert X1L.waist_fk_joints == waist
    assert X1L.model_joint_names() == HC_TJ_JOINT_NAMES
    assert X1L.model_joint_names(predict_waist=True)[16:] == waist
    assert X1L.fk_joint_names() == waist
    assert X1L.fk_joint_names(predict_waist=True) == ()
    # X1's leg_1/leg_2/zhi only re-express head extrinsics in zhi_Link.
    assert X1.waist_fk_joints == ()
    assert X1.fk_joint_names() == ()
    with pytest.raises(ValueError, match="cannot predict the waist"):
        X1.model_joint_names(predict_waist=True)


def test_client_config_defaults_and_cli_options(
    urdf_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = client.HcTjAsyncClientConfig(
        server_url="http://localhost/holobrain/hc_tj_async/v1",
        instruction="pick",
        urdf_path=urdf_file,
        depth_units_per_meter=1000,
    )
    assert cfg.robot_profile is X1_REAL

    args = [
        "hc_tj_async_client.py",
        "--server-url",
        cfg.server_url,
        "--instruction",
        cfg.instruction,
        "--depth-units-per-meter",
        "1000",
    ]
    monkeypatch.setattr(sys, "argv", args)
    profile = replace(X1_REAL, urdf=urdf_file)
    monkeypatch.setitem(client.LIVE_ROBOT_PROFILES, X1_REAL.name, profile)
    default_config = client._parse_args()
    assert default_config.robot_profile is profile
    assert default_config.urdf_path == urdf_file
    override_urdf = urdf_file.parent / "override_robot.urdf"
    override_urdf.write_text(urdf_file.read_text())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *args,
            "--robot-type",
            X1_REAL.name,
            "--urdf-path",
            str(override_urdf),
        ],
    )
    assert client._parse_args().urdf_path == override_urdf

    for flag, value in (
        ("--hand-command-mode", "gripper"),
        ("--hand-command-mode", "legacy_fingers"),
        ("--joint-command-topic", "/custom/joint_cmd"),
        ("--robot-interface", "hc_motion"),
        ("--robot-type", "X1"),
    ):
        monkeypatch.setattr(sys, "argv", [*args, flag, value])
        with pytest.raises(SystemExit) as error:
            client._parse_args()
        assert error.value.code == 2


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

    head_snap, extra = buf.synchronized()
    assert extra == {}
    _, _, _, intrinsic, zhi_to_eye = head_snap
    assert intrinsic[0, 0] == 610.0
    np.testing.assert_allclose(
        zhi_to_eye, np.linalg.inv(t_zhi_to_cam), atol=1e-12
    )


@pytest.mark.parametrize("live", [False, True])
def test_client_node_binds_profile_and_publishes_finger_targets(
    urdf_file: Path, fake_ros, live: bool
) -> None:
    profile = X1_REAL if live else _replay_robot_profile("/isolated")
    camera = profile.cameras[0]
    cfg = client.HcTjAsyncClientConfig(
        server_url="http://localhost/holobrain/hc_tj_async/v1",
        instruction="pick",
        urdf_path=urdf_file,
        depth_units_per_meter=1000,
        enable_control=True,
        robot_profile=profile,
    )
    node = fake_ros.create(cfg)
    assert set(node.publishers) == set(profile.command_topics)
    assert set(node.subscriptions) == {
        camera.color,
        camera.depth,
        camera.calibration,
        camera.extrinsics,
        profile.joint_state,
    }
    calibration_type = fake_ros.CameraInfo if live else fake_ros.Message
    extrinsics_type = fake_ros.TransformStamped if live else fake_ros.Message
    assert node.subscriptions[camera.calibration][0] is calibration_type
    assert node.subscriptions[camera.extrinsics][0] is extrinsics_type

    node._reset_complete = True
    q = np.asarray(DEFAULT_X1_JOINT_POSITIONS)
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
    combined = node.publishers[cfg.robot_profile.joint_command].messages[-1]
    assert combined.name == list(CONTROL_JOINT_NAMES)

    right_msg = node.publishers[cfg.robot_profile.right_hand].messages[-1]
    left_msg = node.publishers[cfg.robot_profile.left_hand].messages[-1]
    exp_r_names, exp_r_pos = hand_command_with_binary("right", 0.85)
    exp_l_names, exp_l_pos = hand_command_with_binary("left", 0.25)
    assert right_msg.name == list(exp_r_names)
    np.testing.assert_allclose(right_msg.position, exp_r_pos)
    assert left_msg.name == list(exp_l_names)
    np.testing.assert_allclose(left_msg.position, exp_l_pos)

    simulation = SimulatedRobot(profile)
    simulation.apply_hand_command("right", right_msg)
    simulation.apply_hand_command("left", left_msg)
    _, closures = simulation.snapshot()
    assert closures["right"] == pytest.approx(0.85)
    assert closures["left"] == pytest.approx(0.25)


def test_x1l_profile_unordered_joints_base_link_three_cameras_and_hands(
    tmp_path: Path, urdf_file: Path, fake_ros, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from io import BytesIO

    import cv2

    x1l_urdf = tmp_path / "x1l.urdf"
    x1l_urdf.write_text(urdf_file.read_text())
    x1l_live = replace(
        ROBOT_PROFILES["X1L"],
        name="X1L_REAL",
        urdf=x1l_urdf,
        joint_command="/hc_teleop/x1l/joint_cmd",
        right_hand="/hc_teleop/x1l/right_hand",
        left_hand="/hc_teleop/x1l/left_hand",
        ownership_topic="/x1l/status/ownership",
    )
    assert x1l_live.hand_command_mode is HandCommandMode.FINGERS_WITH_BINARY
    assert x1l_live.reference_frame == "base_link"
    assert len(x1l_live.cameras) == 3
    assert len(x1l_live.control_joints) == 18

    # Non-X1 profiles must keep their own URDF when installed X1 URDF exists.
    installed_x1_urdf = tmp_path / "projects/holobrain/assets/hc_tj_robot.urdf"
    installed_x1_urdf.parent.mkdir(parents=True, exist_ok=True)
    installed_x1_urdf.write_text(urdf_file.read_text())
    monkeypatch.setattr(client, "_REPOSITORY_ROOT", tmp_path)
    monkeypatch.setitem(client.LIVE_ROBOT_PROFILES, x1l_live.name, x1l_live)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hc_tj_async_client.py",
            "--robot-type",
            x1l_live.name,
            "--server-url",
            "http://localhost/holobrain/hc_tj_async/v2",
            "--instruction",
            "pick",
            "--depth-units-per-meter",
            "1000",
            "--enable-dagger",
            "--control-token",
            "t" * 16,
        ],
    )
    parsed = client._parse_args()
    assert parsed.urdf_path == x1l_urdf
    assert parsed.ownership_topic == "/x1l/status/ownership"
    assert parsed.latency_ewma_alpha == pytest.approx(0.1)

    # Legacy non-DAgger control requires a calibrated reset posture.
    with pytest.raises(ValueError, match="default_joint_positions"):
        client.HcTjAsyncClientConfig(
            server_url="http://localhost/holobrain/hc_tj_async/v1",
            instruction="pick",
            urdf_path=x1l_urdf,
            depth_units_per_meter=1000,
            enable_control=True,
            robot_profile=x1l_live,
        )

    cfg = replace(parsed, enable_control=True)
    node = fake_ros.create(cfg)
    expected_subs = {x1l_live.joint_state, x1l_live.ownership_topic}
    for cam in x1l_live.cameras:
        expected_subs.update(
            (cam.color, cam.depth, cam.calibration, cam.extrinsics)
        )
    assert set(node.subscriptions) == expected_subs

    waist_vals = (-0.45, 0.90, -0.45, -0.01)
    shuffled_names = [
        "YGJ_Joint",
        *reversed(ARM_JOINT_NAMES),
        "QG_Joint",
        "JGJ_Joint",
        "QGJ_Joint",
    ]
    target_by_name = {
        name: float(idx) * 0.05
        for idx, name in enumerate(x1l_live.control_joints)
    }
    for name, val in zip(x1l_live.waist_joints, waist_vals, strict=True):
        target_by_name[name] = val
    shuffled_positions = [target_by_name[name] for name in shuffled_names]
    projected = project_joint_positions(
        shuffled_names, shuffled_positions, x1l_live.control_joints
    )
    assert projected.shape == (18,)

    node.now_ns += 10_000_000
    sec = node.now_ns // 1_000_000_000
    nsec = node.now_ns % 1_000_000_000
    ok_jpg, jpg_buf = cv2.imencode(".jpg", np.zeros((4, 6, 3), dtype=np.uint8))
    ok_png, png_buf = cv2.imencode(
        ".png", np.full((4, 6), 1500, dtype=np.uint16)
    )
    assert ok_jpg and ok_png
    for idx, cam in enumerate(x1l_live.cameras):
        node.observations.set_camera_info(
            _make_camera_info(fx=500.0 + idx, fy=501.0 + idx),
            camera=cam.column,
        )
        cam_to_base = np.eye(4, dtype=np.float64)
        cam_to_base[:3, 3] = [0.1 * (idx + 1), -0.2, 1.4]
        tf_msg = _make_transform_stamped(
            "base_link", f"{cam.column}_optical", cam_to_base, sec, nsec
        )
        np.testing.assert_allclose(
            camera_to_base_transform(tf_msg), cam_to_base, atol=1e-12
        )
        node.observations.set_extrinsics_transform(tf_msg, camera=cam.column)
        node.observations.add_color(
            node.now_ns, jpg_buf.tobytes(), camera=cam.column
        )
        node.observations.add_depth(
            node.now_ns, png_buf.tobytes(), camera=cam.column
        )

    feedback_msg = fake_ros.Message()
    feedback_msg.name = shuffled_names
    feedback_msg.position = shuffled_positions
    feedback_msg.header.stamp = node.get_clock().now().to_msg()
    node._on_joints(feedback_msg)

    head_snap, extra_snaps = node.observations.synchronized()
    assert set(extra_snaps) == {"left_wrist", "right_wrist"}
    np.testing.assert_allclose(head_snap[2].value, projected)
    np.testing.assert_allclose(head_snap[4][:3, 3], [-0.1, 0.2, -1.4])

    files, form = client._build_request(
        head_snap, cfg, 0.8, 0.2, None, 0, extra_snaps
    )
    assert json.loads(form["camera_names"]) == [
        "head",
        "left_wrist",
        "right_wrist",
    ]
    assert {
        "head_color",
        "head_depth",
        "head_intrinsic",
        "zhi_to_eye",
        "left_wrist_color",
        "left_wrist_depth",
        "left_wrist_intrinsic",
        "left_wrist_extrinsic",
        "right_wrist_color",
        "right_wrist_depth",
        "right_wrist_intrinsic",
        "right_wrist_extrinsic",
        "current_state",
        "fk_joint_state",
    } <= set(files)
    fk_uploaded = np.load(BytesIO(files["fk_joint_state"][1]))
    np.testing.assert_allclose(fk_uploaded, waist_vals, atol=1e-6)

    # Authorize DAgger window and verify 18-joint body (waist held at feedback)
    # + 10-finger OmniHand + gripper_bin commands.
    node._gate.update_ownership(
        {
            "controller_instance_id": "hc",
            "session_id": "s1",
            "epoch": 1,
            "sequence": 1,
            "state": "AUTO",
            "phase": "grant",
            "source": "motion",
            "dagger_enabled": True,
            "published_stamp_ns": node.now_ns,
        },
        node.now_ns,
    )
    node._relay.ready = lambda window: True
    node._sync_control()
    # DAgger output stays blocked until HC broadcasts protection limits.
    node.apply_motion_limits(client.OFFLINE_MOTION_LIMITS, "test")
    node.limiter.reset(projected[:14])
    node._native_actions = np.r_[projected[:7], 0.8, projected[7:14], 0.2][
        None, :
    ]
    node._native_started = time.monotonic()
    node._control_tick()

    assert node.fault is None
    body_cmd = node.publishers[x1l_live.joint_command].messages[-1]
    assert tuple(body_cmd.name) == x1l_live.control_joints
    np.testing.assert_allclose(body_cmd.position, projected)
    right_cmd = node.publishers[x1l_live.right_hand].messages[-1]
    left_cmd = node.publishers[x1l_live.left_hand].messages[-1]
    exp_r_names, exp_r_pos = hand_command_with_binary("right", 0.8)
    exp_l_names, exp_l_pos = hand_command_with_binary("left", 0.2)
    assert right_cmd.name == list(exp_r_names)
    np.testing.assert_allclose(right_cmd.position, exp_r_pos)
    assert left_cmd.name == list(exp_l_names)
    np.testing.assert_allclose(left_cmd.position, exp_l_pos)
