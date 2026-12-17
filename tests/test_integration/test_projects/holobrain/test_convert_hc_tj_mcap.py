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
import json
import struct
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("rosbags")

from projects.holobrain.configs.hc_tj_mcap_profiles import (
    HOLOBRAIN_JOINT_NAMES,
    ROBOT_PROFILES,
    X1L_JOINT_NAMES,
    X1L_WAIST_JOINT_NAMES,
)
from projects.holobrain.scripts.convert_hc_tj_mcap import (
    MCAP_MAGIC,
    _deserialize_message,
    _parse_finger_sample,
    _readable_mcap_path,
    convert_hc_tj_mcap,
)
from projects.holobrain.scripts.hc_tj_async_core import (
    hand_command_with_binary,
)
from projects.holobrain.scripts.replay_hc_tj_mcap_urdf import (
    DatasetSpec as ReplayDatasetSpec,
    _load_episode as _load_replay_episode,
)
from robo_orchard_lab.dataset.hc_tj import AddNormTaskProgress, HcTjRODataset
from robo_orchard_lab.dataset.robot import RODataset
from robo_orchard_lab.dataset.robot.db_orm import Episode, Robot

# Use recorded names independently of converter profile definitions.
COLOR_TOPIC = "/io_teleop/camera_head/color"
DEPTH_TOPIC = "/io_teleop/camera_head/depth"
CALIBRATION_TOPIC = "/io_teleop/camera_head/calibration"
EXTRINSICS_TOPIC = "/io_teleop/camera_head/extrinsics"
JOINT_STATE_TOPIC = "io_teleop/joint_states"
JOINT_COMMAND_TOPIC = "io_teleop/joint_cmd"
RIGHT_FINGER_COMMAND_TOPIC = "/io_teleop/joint_cmd_finger_right"
LEFT_FINGER_COMMAND_TOPIC = "/io_teleop/joint_cmd_finger_left"
EXPECTED_SOURCE_JOINT_NAMES = tuple(
    f"Joint{i}_{side}" for side in ("R", "L") for i in range(1, 8)
) + ("leg_1", "leg_2", "zhi")


@pytest.fixture
def synthetic_urdf(tmp_path: Path) -> Path:
    path = tmp_path / "robot.urdf"
    path.write_text('<robot name="fixture"><link name="base_link"/></robot>')
    return path


def _encode_image(image: np.ndarray, suffix: str) -> bytes:
    success, encoded = cv2.imencode(suffix, image)
    assert success
    return encoded.tobytes()


def _calibration() -> dict:
    return {
        "schema": "hc_camera_calibration/v1",
        "camera": "eye",
        "resolution": {
            "color": {"width": 6, "height": 4},
            "depth": {"width": 6, "height": 4},
        },
        "rgb": {
            "fx": 4.0,
            "fy": 4.1,
            "cx": 3.0,
            "cy": 2.0,
            "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
            "distortion_coefficients": [0.0] * 5,
        },
    }


def _extrinsics() -> dict:
    return {
        "schema": "hc_robot_camera_extrinsics/v1",
        "common_frame": "zhi_Link",
        "transforms": [
            {
                "parent_frame": "zhi_Link",
                "child_frame": "camera_head",
                "translation_m": [0.1, 0.2, 0.3],
                "rotation_xyzw": [0.1, 0.2, 0.3, 0.9273618495],
            }
        ],
    }


def _write_synthetic_mcap(
    path: Path,
    *,
    october: bool = False,
    camera_info: bool = False,
    stamped_pose: bool = False,
) -> Path:
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    types = typestore.types
    time_type = types["builtin_interfaces/msg/Time"]
    header_type = types["std_msgs/msg/Header"]
    string_type = types["std_msgs/msg/String"]
    compressed_type = types["sensor_msgs/msg/CompressedImage"]
    joint_type = types["sensor_msgs/msg/JointState"]
    rgb = _encode_image(np.full((4, 6, 3), 31, np.uint8), ".jpg")
    depth = _encode_image(np.arange(24, dtype=np.uint16).reshape(4, 6), ".png")

    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        topic_map = {
            COLOR_TOPIC: "/observation/cameras/head/color/compressed",
            DEPTH_TOPIC: "/observation/cameras/head/depth/compressed",
            JOINT_STATE_TOPIC: "/observation/joint_states",
            JOINT_COMMAND_TOPIC: "/action/joint_states",
            RIGHT_FINGER_COMMAND_TOPIC: "/action/right_hand/joint_states",
            LEFT_FINGER_COMMAND_TOPIC: "/action/left_hand/joint_states",
            CALIBRATION_TOPIC: "/observation/cameras/head/calibration",
            EXTRINSICS_TOPIC: "/observation/cameras/head/extrinsics",
        }
        if camera_info:
            topic_map[CALIBRATION_TOPIC] = (
                "/observation/cameras/head/camera_info"
            )
        connections = {
            topic: writer.add_connection(
                topic_map[topic] if october else topic,
                msgtype,
                typestore=typestore,
            )
            for topic, msgtype in {
                COLOR_TOPIC: "sensor_msgs/msg/CompressedImage",
                DEPTH_TOPIC: "sensor_msgs/msg/CompressedImage",
                JOINT_STATE_TOPIC: "sensor_msgs/msg/JointState",
                JOINT_COMMAND_TOPIC: "sensor_msgs/msg/JointState",
                RIGHT_FINGER_COMMAND_TOPIC: "sensor_msgs/msg/JointState",
                LEFT_FINGER_COMMAND_TOPIC: "sensor_msgs/msg/JointState",
                CALIBRATION_TOPIC: "sensor_msgs/msg/CameraInfo"
                if camera_info
                else "std_msgs/msg/String",
                EXTRINSICS_TOPIC: "geometry_msgs/msg/TransformStamped"
                if stamped_pose
                else "std_msgs/msg/String",
            }.items()
        }

        def write(topic: str, message, timestamp_ns: int, zero_tail=False):
            if october and topic == JOINT_COMMAND_TOPIC:
                # Startup includes waist targets; later commands omit them.
                size = 17 if timestamp_ns < 1_040_000_000 else 14
                message = replace(
                    message,
                    name=message.name[:size]
                    + ["head_1", "head_2", "R_ban", "L_ban"],
                    position=np.concatenate(
                        [message.position[:size], [9.0] * 4]
                    ),
                    velocity=np.array([], dtype=np.float64),
                    effort=np.array([], dtype=np.float64),
                )
                # The adapter must select by name, not positional prefixes.
                message = replace(
                    message,
                    name=message.name[::-1],
                    position=message.position[::-1].copy(),
                )
            elif october and topic in (
                RIGHT_FINGER_COMMAND_TOPIC,
                LEFT_FINGER_COMMAND_TOPIC,
            ):
                if camera_info or stamped_pose:
                    side = (
                        "right"
                        if topic == RIGHT_FINGER_COMMAND_TOPIC
                        else "left"
                    )
                    names, positions = hand_command_with_binary(
                        side, float(message.position[0])
                    )
                    message = replace(
                        message, name=list(names), position=positions
                    )
                else:
                    prefix = message.name[0][0]
                    message = replace(
                        message,
                        name=[f"{prefix}_finger_{i}" for i in range(10)]
                        + message.name,
                        position=np.concatenate(
                            [[0.25] * 10, message.position]
                        ),
                    )
            raw = bytes(typestore.serialize_cdr(message, message.__msgtype__))
            writer.write(
                connections[topic],
                timestamp_ns,
                raw + (bytes(8) if zero_tail and not october else b""),
            )

        calibration = string_type(data=json.dumps(_calibration()))
        pose = string_type(data=json.dumps(_extrinsics()))
        header = header_type(stamp=time_type(0, 900_000_000), frame_id="eye")
        if camera_info:
            # The recorder can publish both formats during a camera upgrade.
            old = writer.add_connection(
                "/observation/cameras/head/calibration",
                "std_msgs/msg/String",
                typestore=typestore,
            )
            writer.write(
                old,
                900_000_000,
                typestore.serialize_cdr(
                    string_type(data="obsolete"), "std_msgs/msg/String"
                ),
            )
            calibration = types["sensor_msgs/msg/CameraInfo"](
                header=header,
                height=4,
                width=6,
                distortion_model="plumb_bob",
                d=np.array([0.25]),
                k=np.array([4.0, 0, 3, 0, 4.1, 2, 0, 0, 1]),
                r=np.eye(3).ravel(),
                p=np.zeros(12),
                binning_x=0,
                binning_y=0,
                roi=types["sensor_msgs/msg/RegionOfInterest"](
                    0, 0, 0, 0, False
                ),
            )
        if stamped_pose:
            pose = types["geometry_msgs/msg/TransformStamped"](
                replace(header, frame_id="zhi_Link"),
                "camera_head",
                types["geometry_msgs/msg/Transform"](
                    types["geometry_msgs/msg/Vector3"](0.1, 0.2, 0.3),
                    types["geometry_msgs/msg/Quaternion"](
                        0.1, 0.2, 0.3, 0.9273618495
                    ),
                ),
            )
        write(CALIBRATION_TOPIC, calibration, 900_000_000)
        write(EXTRINSICS_TOPIC, pose, 900_000_001)
        for index, timestamp_ns in enumerate((1_000_000_000, 1_040_000_000)):
            stamp = time_type(
                sec=timestamp_ns // 1_000_000_000,
                nanosec=timestamp_ns % 1_000_000_000,
            )
            header = header_type(stamp=stamp, frame_id="eye")
            write(
                COLOR_TOPIC,
                compressed_type(
                    header=header,
                    format="jpeg",
                    data=np.frombuffer(rgb, dtype=np.uint8),
                ),
                timestamp_ns,
            )
            write(
                DEPTH_TOPIC,
                compressed_type(
                    header=header,
                    format="16UC1; compressedDepth png",
                    data=np.frombuffer(depth, dtype=np.uint8),
                ),
                timestamp_ns + 1_000_000,
            )
            position = np.arange(17, dtype=np.float64) / 100 + index
            joint = joint_type(
                header=header,
                name=list(EXPECTED_SOURCE_JOINT_NAMES),
                position=position,
                velocity=np.zeros(17, dtype=np.float64),
                effort=np.zeros(17, dtype=np.float64),
            )
            write(JOINT_STATE_TOPIC, joint, timestamp_ns + 2_000_000)
            write(
                JOINT_COMMAND_TOPIC,
                joint,
                timestamp_ns + 3_000_000,
                zero_tail=True,
            )
            write(
                RIGHT_FINGER_COMMAND_TOPIC,
                joint_type(
                    header=header,
                    name=["R_ban"],
                    position=np.asarray([index % 2], dtype=np.float64),
                    velocity=np.asarray([], dtype=np.float64),
                    effort=np.asarray([], dtype=np.float64),
                ),
                timestamp_ns + 4_000_000,
            )
            write(
                LEFT_FINGER_COMMAND_TOPIC,
                joint_type(
                    header=header,
                    name=["L_ban"],
                    position=np.asarray([1 - index % 2], dtype=np.float64),
                    velocity=np.asarray([], dtype=np.float64),
                    effort=np.asarray([], dtype=np.float64),
                ),
                timestamp_ns + 4_000_000,
            )
    return path / f"{path.name}.mcap"


def test_recovery_is_explicit_and_temporary(tmp_path: Path) -> None:
    complete = b"\x01" + struct.pack("<Q", 3) + b"abc"
    partial = b"\x06" + struct.pack("<Q", 10) + b"bad"
    source = tmp_path / "truncated.mcap"
    source.write_bytes(MCAP_MAGIC + complete + partial)

    with pytest.raises(ValueError, match="recover-truncated"):
        with _readable_mcap_path(source, recover_truncated=False):
            pass

    with _readable_mcap_path(source, recover_truncated=True) as (
        recovered,
        info,
    ):
        temporary_parent = recovered.parent
        assert recovered != source
        assert recovered.exists()
        assert recovered.read_bytes().startswith(MCAP_MAGIC + complete)
        assert recovered.read_bytes().endswith(MCAP_MAGIC)
        assert info.recovery_offset == len(MCAP_MAGIC + complete)
        assert info.discarded_bytes == len(partial)
    assert not temporary_parent.exists()
    assert source.read_bytes() == MCAP_MAGIC + complete + partial


def test_zero_tail_compatibility_is_exact() -> None:
    class FakeTypestore:
        def deserialize_cdr(self, raw: bytes, msgtype: str):
            if raw == b"payload":
                return msgtype
            raise AssertionError

    store = FakeTypestore()
    message, trimmed = _deserialize_message(
        store,
        b"payload" + bytes(8),
        "sensor_msgs/msg/JointState",
        allow_zero_tail=True,
    )
    assert message == "sensor_msgs/msg/JointState"
    assert trimmed is True
    message, trimmed = _deserialize_message(
        store,
        b"payloadtaildata",
        "sensor_msgs/msg/JointState",
        allow_zero_tail=False,
        allow_eight_byte_tail=True,
    )
    assert message == "sensor_msgs/msg/JointState"
    assert trimmed is True
    with pytest.raises(ValueError, match="unsupported trailing data"):
        _deserialize_message(
            store,
            b"payload" + b"\x00" * 7 + b"\x01",
            "sensor_msgs/msg/JointState",
            allow_zero_tail=True,
        )
    with pytest.raises(ValueError, match="after removing"):
        _deserialize_message(
            store,
            b"bad" + bytes(16),
            "sensor_msgs/msg/JointState",
            allow_zero_tail=True,
        )


@pytest.mark.parametrize("october", [False, True])
def test_synthetic_mcap_converts_to_ro_dataset(
    tmp_path: Path, october: bool, synthetic_urdf: Path
) -> None:
    mcap_path = _write_synthetic_mcap(tmp_path / "bag", october=october)
    output = tmp_path / "dataset"
    source_digest = mcap_path.read_bytes()

    report = convert_hc_tj_mcap(
        input_path=mcap_path,
        output_path=output,
        urdf_path=synthetic_urdf,
        task_name="synthetic_hc_tj",
        instruction="Move both arms.",
    )

    assert report["robot_type"] == ("X1_old" if october else "X1_io")
    assert report["recovery"]["recovered"] is False
    assert report["episode_count"] == 1
    assert report["total_frames"] == 2
    assert len(report["episodes"]) == 1
    assert report["frames"]["candidate_rgb_frames"] == 2
    assert report["frames"]["output_frames"] == 2
    assert report["joint_command_zero_tail_messages"] == (0 if october else 2)
    assert report["finger_command_trimmed_tail_messages"] == 0
    assert mcap_path.read_bytes() == source_digest
    assert {
        "state.json",
        "dataset_info.json",
        "meta_db.duckdb",
        "conversion_report.json",
    }.issubset(path.name for path in output.iterdir())

    dataset = RODataset(str(output))
    assert len(dataset) == 2
    frame = dataset[0]
    assert frame["joints"].names == list(HOLOBRAIN_JOINT_NAMES)
    assert tuple(frame["joints"].position.shape) == (1, 16)
    np.testing.assert_array_equal(
        frame["joints"].position.numpy()[0, [7, 15]], [0, 1]
    )
    np.testing.assert_array_equal(
        frame["actions"].position.numpy()[0, [7, 15]], [0, 1]
    )
    np.testing.assert_array_equal(
        frame["joints"].velocity.numpy()[0, [7, 15]], [0, 0]
    )
    replay_spec = ReplayDatasetSpec(
        paths=[str(output)],
        profile=ROBOT_PROFILES["X1_old" if october else "X1_io"],
        joint_names=HOLOBRAIN_JOINT_NAMES,
    )
    _, _, episode_count, replay_streams = _load_replay_episode(
        replay_spec, episode_index=0
    )
    assert episode_count == 1
    assert (
        len(replay_streams["actions"].timestamps_ns)
        == len(replay_streams["joints"].timestamps_ns)
        == 2
    )
    np.testing.assert_array_equal(
        replay_streams["actions"].positions[0, [7, 15]], [0.0, 1.0]
    )
    right_topic = (
        "/action/right_hand/joint_states"
        if october
        else RIGHT_FINGER_COMMAND_TOPIC
    )
    left_topic = (
        "/action/left_hand/joint_states"
        if october
        else LEFT_FINGER_COMMAND_TOPIC
    )
    assert report["messages"][right_topic] == 2
    assert report["messages"][left_topic] == 2
    np.testing.assert_allclose(
        frame["actions"].position.numpy()[0, :7], np.arange(7) / 100
    )
    np.testing.assert_allclose(
        dataset[1]["actions"].position.numpy()[0, 8:15],
        np.arange(7, 14) / 100 + 1,
    )
    assert (
        report["frames"]["nearest_neighbor_error_ms"]["right_finger_command"][
            "tolerance"
        ]
        == 150.0
    )
    assert frame["head"].frame_id == "eye"
    assert frame["head"].pose.parent_frame_id == "zhi_Link"
    assert frame["head"].pose.child_frame_id == "eye"
    np.testing.assert_allclose(
        frame["head"].pose.quat.numpy()[0],
        [0.92736185, 0.1, 0.2, 0.3],
        atol=1e-6,
    )
    decoded_depth = cv2.imdecode(
        np.frombuffer(frame["head_depth"].sensor_data[0], np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    assert decoded_depth.dtype == np.uint16
    assert decoded_depth.shape == (4, 6)


@pytest.mark.parametrize(
    "camera_info,stamped_pose,requested",
    [(True, True, "auto"), (True, False, "X1"), (False, True, "auto")],
)
def test_x1_camera_formats_round_trip(
    tmp_path: Path,
    synthetic_urdf: Path,
    camera_info: bool,
    stamped_pose: bool,
    requested: str,
) -> None:
    path = _write_synthetic_mcap(
        tmp_path / "bag",
        october=True,
        camera_info=camera_info,
        stamped_pose=stamped_pose,
    )
    output = tmp_path / "dataset"
    report = convert_hc_tj_mcap(
        input_path=path,
        output_path=output,
        urdf_path=synthetic_urdf,
        robot_type=requested,
        task_name="task",
        instruction="Move.",
    )
    assert report["robot_type"] == "X1"
    assert report["total_frames"] == 2
    frame = RODataset(str(output))[1]
    for column in ("head", "head_depth"):
        image = frame[column]
        assert image.pose.parent_frame_id == "zhi_Link"
        np.testing.assert_allclose(image.pose.xyz[0], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(
            image.pose.quat[0], [0.92736185, 0.1, 0.2, 0.3], atol=1e-6
        )
        np.testing.assert_allclose(
            image.distortion.coefficients.reshape(-1),
            [0.25 if camera_info else 0, 0, 0, 0, 0],
        )
    np.testing.assert_array_equal(
        frame["actions"].position[0, [7, 15]], [1, 0]
    )


def test_october_projection_validates_and_does_not_mutate() -> None:
    from rosbags.typesys import Stores, get_typestore

    joint_type = get_typestore(Stores.ROS2_HUMBLE).types[
        "sensor_msgs/msg/JointState"
    ]
    message = joint_type(
        header=None,
        name=["unused", "R_ban"],
        position=np.array([0.25, 1.0]),
        velocity=np.array([]),
        effort=np.array([]),
    )
    topic = "/action/right_hand/joint_states"
    sample = _parse_finger_sample(message, 1, topic, ROBOT_PROFILES["X1_old"])
    assert sample.position == 1.0
    assert message.position.tolist() == [0.25, 1.0]
    assert message.name == ["unused", "R_ban"]
    for invalid in (
        replace(message, name=["R_ban", "R_ban"]),
        replace(message, name=["unused", "missing"]),
        replace(message, position=np.array([1.0])),
        replace(message, velocity=np.array([1.0])),
    ):
        with pytest.raises(ValueError, match="joint names|values"):
            _parse_finger_sample(invalid, 1, topic, ROBOT_PROFILES["X1_old"])
    for value in (0.5, np.nan):
        invalid = replace(message, position=np.array([0.25, value]))
        with pytest.raises(ValueError, match="binary"):
            _parse_finger_sample(invalid, 1, topic, ROBOT_PROFILES["X1_old"])


@pytest.mark.parametrize("mixed", [False, True])
def test_incomplete_or_mixed_layout_rejected(
    tmp_path: Path, mixed: bool
) -> None:
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    path = tmp_path / "bad"
    store = get_typestore(Stores.ROS2_HUMBLE)
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        writer.add_connection(
            "/observation/cameras/head/color/compressed",
            "sensor_msgs/msg/CompressedImage",
            typestore=store,
        )
        if mixed:
            writer.add_connection(
                COLOR_TOPIC, "sensor_msgs/msg/CompressedImage", typestore=store
            )
    with pytest.raises(ValueError, match="Mixed" if mixed else "missing"):
        convert_hc_tj_mcap(
            input_path=path,
            output_path=tmp_path / "out",
            task_name="test",
            instruction="Move.",
        )


def test_mcap_directory_converts_to_multi_episode_dataset(
    tmp_path: Path,
    synthetic_urdf: Path,
) -> None:
    source_root = tmp_path / "sources"
    nested = source_root / "nested"
    nested.mkdir(parents=True)
    first = _write_synthetic_mcap(source_root / "episode_b")
    second = _write_synthetic_mcap(nested / "episode_a", october=True)
    output = tmp_path / "dataset"

    report = convert_hc_tj_mcap(
        input_path=source_root,
        output_path=output,
        urdf_path=synthetic_urdf,
        task_name="synthetic_hc_tj",
        instruction="Move both arms.",
    )

    assert report["episode_count"] == 2
    assert report["total_frames"] == 4
    assert [item["source"]["path"] for item in report["episodes"]] == sorted(
        [str(first.resolve()), str(second.resolve())]
    )
    assert all(
        item["frames"]["output_frames"] == 2 for item in report["episodes"]
    )
    dataset = RODataset(str(output))
    assert len(dataset) == 4
    assert len(list(dataset.iterate_meta(Episode))) == 2
    assert [dataset[index]["frame_index"] for index in range(4)] == [
        0,
        1,
        0,
        1,
    ]

    clip_dir = tmp_path / "synthetic_only_human"
    clip_dir.symlink_to(output, target_is_directory=True)
    for path, count_progress in ((output, True), (clip_dir, False)):
        # The training config installs this transform per dataset.
        hc_dataset = HcTjRODataset(
            [str(path)], 2, 3, transforms=[AddNormTaskProgress(count_progress)]
        )
        samples = hc_dataset.__getitems__([1, 2])
        assert [x["task_progress"] for x in samples] == [1.0, 0.0]
        assert all(x["task_progress_mask"] is count_progress for x in samples)
        assert hc_dataset[1]["task_progress_mask"] is count_progress


def test_empty_mcap_directory_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "empty"
    source.mkdir()
    with pytest.raises(FileNotFoundError, match="No .mcap files"):
        convert_hc_tj_mcap(
            input_path=source,
            output_path=tmp_path / "dataset",
            urdf_path=tmp_path / "unused.urdf",
            task_name="hc_tj",
            instruction="Move both arms.",
        )


def test_failed_force_overwrite_preserves_existing_dataset(
    tmp_path: Path,
    synthetic_urdf: Path,
) -> None:
    source = tmp_path / "sources"
    source.mkdir()
    _write_synthetic_mcap(source / "episode_a")
    (source / "episode_z.mcap").write_bytes(b"not an MCAP")
    output = tmp_path / "dataset"
    output.mkdir()
    marker = output / "existing.txt"
    marker.write_text("keep me", encoding="utf-8")

    with pytest.raises(ValueError, match="leading magic is invalid"):
        convert_hc_tj_mcap(
            input_path=source,
            output_path=output,
            urdf_path=synthetic_urdf,
            task_name="synthetic_hc_tj",
            instruction="Move both arms.",
            force_overwrite=True,
        )

    assert marker.read_text(encoding="utf-8") == "keep me"
    assert list(output.iterdir()) == [marker]


def _write_x1l(
    path: Path,
    *,
    missing_depth=False,
    stale_pose=False,
    bad_frame=False,
    legacy_json=False,
) -> Path:
    """Write three moving cameras with distinct RGB/depth sampling times."""
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    image_type = types["sensor_msgs/msg/CompressedImage"]
    joint_type = types["sensor_msgs/msg/JointState"]
    string_type = types["std_msgs/msg/String"]
    camera_info_type = types["sensor_msgs/msg/CameraInfo"]
    tf_type = types["geometry_msgs/msg/TransformStamped"]
    transform_type = types["geometry_msgs/msg/Transform"]
    vec3_type = types["geometry_msgs/msg/Vector3"]
    quat_type = types["geometry_msgs/msg/Quaternion"]
    cameras = ("head", "left_wrist", "right_wrist")

    def header(timestamp, frame_id=""):
        sec, nsec = divmod(timestamp, 1_000_000_000)
        return types["std_msgs/msg/Header"](
            stamp=types["builtin_interfaces/msg/Time"](sec=sec, nanosec=nsec),
            frame_id=frame_id,
        )

    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as writer:
        connections = {}

        def write(topic, timestamp, message):
            if topic not in connections:
                connections[topic] = writer.add_connection(
                    topic, message.__msgtype__, typestore=store
                )
            writer.write(
                connections[topic],
                timestamp,
                store.serialize_cdr(message, message.__msgtype__),
            )

        if not legacy_json:
            for camera_index, camera in enumerate(cameras):
                fx = float(10 + camera_index)
                ci = camera_info_type(
                    header=header(1_000_000_000, f"{camera}_optical"),
                    height=4,
                    width=6,
                    distortion_model="plumb_bob",
                    d=np.zeros(5),
                    k=np.array([fx, 0, 3, 0, 4.1, 2, 0, 0, 1]),
                    r=np.eye(3).ravel(),
                    p=np.zeros(12),
                    binning_x=0,
                    binning_y=0,
                    roi=types["sensor_msgs/msg/RegionOfInterest"](
                        0, 0, 0, 0, False
                    ),
                )
                write(
                    f"/observation/cameras/{camera}/camera_info",
                    1_000_000_000,
                    ci,
                )

        for index, anchor in enumerate((1_000_000_000, 1_100_000_000)):
            arms = list(EXPECTED_SOURCE_JOINT_NAMES[:14])
            names = [
                "YGJ_Joint",
                *reversed(arms),
                "JGJ_Joint",
                "QGJ_Joint",
                "QG_Joint",
            ]
            for topic in ("/observation/joint_states", "/action/joint_states"):
                positions = [100.0, *reversed(range(14)), 0, 1, 2]
                write(
                    topic,
                    anchor,
                    joint_type(
                        header=header(anchor),
                        name=names,
                        position=np.asarray(positions),
                        velocity=np.array([]),
                        effort=np.array([]),
                    ),
                )
            for side, joint, value in (
                ("right", "R_ban", index),
                ("left", "L_ban", 1 - index),
            ):
                write(
                    f"/action/{side}_hand/joint_states",
                    anchor,
                    joint_type(
                        header=header(anchor),
                        name=[joint],
                        position=np.array([float(value)]),
                        velocity=np.array([]),
                        effort=np.array([]),
                    ),
                )
            for camera_index, camera in enumerate(cameras):
                prefix = f"/observation/cameras/{camera}"
                frame = "eye" if camera == "head" else camera
                for depth in (False, True):
                    timestamp = (
                        anchor
                        + camera_index * 4_000_000
                        + int(depth) * 12_000_000
                    )
                    value = index * 30 + camera_index * 4 + int(depth) + 1
                    pixels = (
                        np.full((4, 6), value, np.uint16)
                        if depth
                        else np.full((4, 6, 3), value, np.uint8)
                    )
                    encoded = _encode_image(
                        pixels, ".png" if depth else ".jpg"
                    )
                    stream = "depth" if depth else "color"
                    if not (
                        missing_depth and camera == "left_wrist" and depth
                    ):
                        write(
                            f"{prefix}/{stream}/compressed",
                            timestamp,
                            image_type(
                                header=header(timestamp),
                                format="png" if depth else "jpeg",
                                data=np.frombuffer(encoded, np.uint8),
                            ),
                        )
                    if legacy_json:
                        calibration = _calibration()
                        calibration["camera"] = frame
                        write(
                            f"{prefix}/calibration",
                            timestamp,
                            string_type(data=json.dumps(calibration)),
                        )
                        pose = _extrinsics()
                        pose["common_frame"] = "base_link"
                        pose["transforms"][0].update(
                            parent_frame="base_link",
                            child_frame=f"camera_{camera}",
                            translation_m=[value, 0, 0],
                        )
                        write(
                            f"{prefix}/extrinsics",
                            timestamp,
                            string_type(data=json.dumps(pose)),
                        )
                    elif not (
                        stale_pose and camera == "right_wrist" and index
                    ):
                        parent = (
                            "QG_Link"
                            if bad_frame and camera == "right_wrist"
                            else "base_link"
                        )
                        write(
                            f"{prefix}/extrinsics",
                            timestamp,
                            tf_type(
                                header=header(timestamp, parent),
                                child_frame_id=f"{camera}_optical",
                                transform=transform_type(
                                    translation=vec3_type(
                                        x=float(value), y=0.0, z=0.0
                                    ),
                                    rotation=quat_type(
                                        x=0.0, y=0.0, z=0.0, w=1.0
                                    ),
                                ),
                            ),
                        )
    return path / f"{path.name}.mcap"


@pytest.mark.parametrize("stale_pose", [False, True])
def test_x1l_three_camera_round_trip(
    tmp_path: Path,
    stale_pose: bool,
    synthetic_urdf: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise default URDF selection without requiring the local CAD bundle.
    monkeypatch.setitem(
        ROBOT_PROFILES,
        "X1L",
        replace(ROBOT_PROFILES["X1L"], urdf=synthetic_urdf),
    )
    source = _write_x1l(tmp_path / "bag", stale_pose=stale_pose)
    output = tmp_path / "dataset"
    report = convert_hc_tj_mcap(
        input_path=source,
        output_path=output,
        task_name="x1l",
        instruction="Move.",
        robot_type="auto" if stale_pose else "X1L",
    )
    assert report["robot_type"] == "X1L"
    expected = 1 if stale_pose else 2
    assert report["frames"]["output_frames"] == expected
    assert report["frames"]["dropped_by_reason"] == (
        {"right_wrist_extrinsics_outside_tolerance": 1} if stale_pose else {}
    )
    dataset = RODataset(str(output))
    assert len(dataset) == expected
    (robot,) = dataset.iterate_meta(Robot)
    assert robot.name == "X1L"
    assert robot.content == synthetic_urdf.read_text()
    for index in range(expected):
        row = dataset[index]
        for key in ("joints", "actions"):
            assert row[key].names == list(X1L_JOINT_NAMES)
            np.testing.assert_array_equal(
                row[key].position[0],
                [*range(7), index, *range(7, 14), 1 - index, 0, 1, 100.0, 2],
            )
        for camera_index, camera in enumerate(
            ("head", "left_wrist", "right_wrist")
        ):
            for depth in (False, True):
                image = row[camera + ("_depth" if depth else "")]
                value = index * 30 + camera_index * 4 + int(depth) + 1
                decoded = cv2.imdecode(
                    np.frombuffer(image.sensor_data[0], np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )
                assert np.all(decoded == value)
                assert image.intrinsic_matrices[0, 0, 0] == float(
                    10 + camera_index
                )
                assert image.pose.parent_frame_id == "base_link"
                assert (
                    image.frame_id
                    == image.pose.child_frame_id
                    == ("eye" if camera == "head" else camera)
                )
                np.testing.assert_allclose(image.pose.xyz[0], [value, 0, 0])
                assert image.timestamps == [
                    1_000_000_000
                    + index * 100_000_000
                    + camera_index * 4_000_000
                    + int(depth) * 12_000_000
                ]


def test_x1l_rejects_incomplete_or_incompatible_inputs(
    tmp_path: Path, synthetic_urdf: Path
) -> None:
    kwargs = dict(
        output_path=tmp_path / "out",
        task_name="test",
        instruction="Move.",
        urdf_path=synthetic_urdf,
    )
    incomplete = _write_x1l(tmp_path / "incomplete", missing_depth=True)
    with pytest.raises(ValueError, match="X1L.*missing.*left_wrist/depth"):
        convert_hc_tj_mcap(input_path=incomplete, **kwargs)
    invalid = _write_x1l(tmp_path / "invalid", bad_frame=True)
    with pytest.raises(ValueError, match=r"right_wrist/extrinsics.*base_link"):
        convert_hc_tj_mcap(input_path=invalid, **kwargs)
    legacy = _write_x1l(tmp_path / "legacy", legacy_json=True)
    with pytest.raises(
        ValueError, match="conflict|Mixed|CameraInfo|Transform"
    ):
        convert_hc_tj_mcap(input_path=legacy, robot_type="X1L", **kwargs)
    x1 = _write_synthetic_mcap(tmp_path / "single", october=True)
    with pytest.raises(ValueError, match="Incompatible camera columns"):
        convert_hc_tj_mcap(input_path=[invalid, x1], **kwargs)
    with pytest.raises(ValueError, match="requested X1"):
        convert_hc_tj_mcap(input_path=invalid, robot_type="X1", **kwargs)
    assert not kwargs["output_path"].exists()


def test_x1l_camera_info_transform_stamped_and_hc_tj_ro_dataset(
    tmp_path: Path,
    synthetic_urdf: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Convert spec-compliant X1L CameraInfo + TransformStamped and load it."""
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore
    from scipy.spatial.transform import Rotation

    monkeypatch.setitem(
        ROBOT_PROFILES,
        "X1L",
        replace(ROBOT_PROFILES["X1L"], urdf=synthetic_urdf),
    )
    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    image_type = types["sensor_msgs/msg/CompressedImage"]
    joint_type = types["sensor_msgs/msg/JointState"]
    cam_info_type = types["sensor_msgs/msg/CameraInfo"]
    roi_type = types["sensor_msgs/msg/RegionOfInterest"]
    tf_type = types["geometry_msgs/msg/TransformStamped"]
    transform_type = types["geometry_msgs/msg/Transform"]
    vec3_type = types["geometry_msgs/msg/Vector3"]
    quat_type = types["geometry_msgs/msg/Quaternion"]
    header_type = types["std_msgs/msg/Header"]
    time_type = types["builtin_interfaces/msg/Time"]

    bag_dir = tmp_path / "x1l_spec_bag"
    cameras = (
        ("head", (4, 6), "eye_rgb_optical"),
        ("left_wrist", (6, 8), "left_wrist_color_optical_frame"),
        ("right_wrist", (6, 8), "right_wrist_color_optical_frame"),
    )
    waist_by_step = (
        (-0.45, 0.90, -0.45, -0.01),
        (-0.40, 0.85, -0.42, 0.02),
    )
    expected_head_in_base = np.eye(4, dtype=np.float64)
    expected_head_in_base[:3, 3] = [0.13, -0.01, 1.50]

    with Writer(
        bag_dir, version=9, storage_plugin=StoragePlugin.MCAP
    ) as writer:
        connections = {}

        def write(topic, timestamp, message):
            if topic not in connections:
                connections[topic] = writer.add_connection(
                    topic, message.__msgtype__, typestore=store
                )
            writer.write(
                connections[topic],
                timestamp,
                store.serialize_cdr(message, message.__msgtype__),
            )

        def make_header(timestamp, frame_id=""):
            sec, nsec = divmod(timestamp, 1_000_000_000)
            return header_type(
                stamp=time_type(sec=sec, nanosec=nsec), frame_id=frame_id
            )

        for step, anchor in enumerate((1_000_000_000, 1_040_000_000)):
            waist = waist_by_step[step]
            joint_names = [
                *EXPECTED_SOURCE_JOINT_NAMES[:14],
                *X1L_WAIST_JOINT_NAMES,
            ]
            positions = np.asarray(
                [*(np.arange(14) * 0.05 + step * 0.1), *waist],
                dtype=np.float64,
            )
            for topic in ("/observation/joint_states", "/action/joint_states"):
                write(
                    topic,
                    anchor,
                    joint_type(
                        header=make_header(anchor),
                        name=joint_names,
                        position=positions,
                        velocity=np.array([]),
                        effort=np.array([]),
                    ),
                )
            for side, closed in (("right", step), ("left", 1 - step)):
                h_names, h_pos = hand_command_with_binary(side, float(closed))
                write(
                    f"/action/{side}_hand/joint_states",
                    anchor,
                    joint_type(
                        header=make_header(anchor),
                        name=list(h_names),
                        position=h_pos,
                        velocity=np.array([]),
                        effort=np.array([]),
                    ),
                )
            for cam_idx, (cam, (h, w), child_frame) in enumerate(cameras):
                prefix = f"/observation/cameras/{cam}"
                rgb_bytes = _encode_image(
                    np.full((h, w, 3), 20 + step + cam_idx, np.uint8), ".jpg"
                )
                depth_bytes = _encode_image(
                    np.full((h, w), 500, np.uint16), ".png"
                )
                write(
                    f"{prefix}/color/compressed",
                    anchor,
                    image_type(
                        header=make_header(anchor, child_frame),
                        format="jpeg",
                        data=np.frombuffer(rgb_bytes, np.uint8),
                    ),
                )
                write(
                    f"{prefix}/depth/compressed",
                    anchor,
                    image_type(
                        header=make_header(anchor, child_frame),
                        format="16UC1; png",
                        data=np.frombuffer(depth_bytes, np.uint8),
                    ),
                )
                write(
                    f"{prefix}/camera_info",
                    anchor,
                    cam_info_type(
                        header=make_header(anchor, child_frame),
                        height=h,
                        width=w,
                        distortion_model="plumb_bob",
                        d=np.zeros(5),
                        k=np.array(
                            [
                                400.0 + cam_idx,
                                0,
                                w / 2,
                                0,
                                401.0,
                                h / 2,
                                0,
                                0,
                                1,
                            ]
                        ),
                        r=np.eye(3).ravel(),
                        p=np.zeros(12),
                        binning_x=0,
                        binning_y=0,
                        roi=roi_type(0, 0, 0, 0, False),
                    ),
                )
                cam_in_base = expected_head_in_base.copy()
                cam_in_base[0, 3] += cam_idx * 0.2 + step * 0.05
                qx, qy, qz, qw = Rotation.from_matrix(
                    cam_in_base[:3, :3]
                ).as_quat()
                write(
                    f"{prefix}/extrinsics",
                    anchor,
                    tf_type(
                        make_header(anchor, "base_link"),
                        child_frame,
                        transform_type(
                            vec3_type(*cam_in_base[:3, 3].tolist()),
                            quat_type(qx, qy, qz, qw),
                        ),
                    ),
                )

    mcap_file = bag_dir / f"{bag_dir.name}.mcap"
    x1l_out = tmp_path / "x1l_ro"
    report = convert_hc_tj_mcap(
        input_path=mcap_file,
        output_path=x1l_out,
        robot_type="auto",
        task_name="x1l_spec",
        instruction="Organize table.",
    )
    assert report["robot_type"] == "X1L"
    assert report["total_frames"] == 2

    # 16-DOF mode projects arm+hand joints and exposes waist fk_joint_state.
    hc_ds_16 = HcTjRODataset(
        paths=[str(x1l_out)],
        hist_steps=1,
        pred_steps=2,
        joint_names=HOLOBRAIN_JOINT_NAMES,
        fk_joint_names=X1L_WAIST_JOINT_NAMES,
    )
    sample = hc_ds_16[0]
    assert sample["cam_names"] == ["head", "left_wrist", "right_wrist"]
    assert isinstance(sample["imgs"], list) and len(sample["imgs"]) == 3
    assert sample["imgs"][0].shape == (4, 6, 3)
    assert sample["imgs"][1].shape == (6, 8, 3)
    assert sample["joint_state"].shape == (3, 16)
    np.testing.assert_allclose(sample["fk_joint_state"], waist_by_step[0])
    for depth_map in sample["depths"]:
        np.testing.assert_allclose(depth_map, 0.5, atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.inv(sample["T_world2cam"][0]),
        expected_head_in_base,
        atol=1e-5,
    )

    # 20-DOF mode projects arm + hand + waist joints directly.
    hc_ds_20 = HcTjRODataset(
        paths=[str(x1l_out)],
        hist_steps=1,
        pred_steps=2,
        joint_names=X1L_JOINT_NAMES,
    )
    sample_20 = hc_ds_20[0]
    assert sample_20["joint_state"].shape == (3, 20)
    np.testing.assert_allclose(
        sample_20["joint_state"][0, 16:], waist_by_step[0]
    )
    assert "fk_joint_state" not in sample_20

    # Verify HcTjRODataset refuses to mix X1 and X1L datasets.
    x1_mcap = _write_synthetic_mcap(tmp_path / "x1_bag", october=True)
    x1_out = tmp_path / "x1_ro"
    convert_hc_tj_mcap(
        input_path=x1_mcap,
        output_path=x1_out,
        urdf_path=synthetic_urdf,
        task_name="x1",
        instruction="Move.",
    )
    with pytest.raises(ValueError, match="Cannot mix datasets"):
        HcTjRODataset(
            paths=[str(x1_out), str(x1l_out)], hist_steps=1, pred_steps=2
        )
