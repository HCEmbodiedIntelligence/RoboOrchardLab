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

r"""Convert profiled ROS 2 MCAP recordings to HoloBrain RODatasets.

在 holobrain 环境中，从仓库根目录进入 projects/holobrain 后运行以下示例。
请将输入路径和任务指令换成实际值。同一次转换的所有 episode 共用一条指令。

示例一：转换单个文件，自动识别机型并使用对应的默认 URDF。

    python scripts/convert_hc_tj_mcap.py \
      --input ./data/mcap/episode_001.mcap \
      --output ./data/arrow_dataset/hc_tj \
      --instruction "用左手抓起桌上的物体"

示例二：递归转换 X1L 目录，将头部和双腕的 RGB、深度写入独立数据集。

    python scripts/convert_hc_tj_mcap.py \
      --robot-type X1L --input ./data/mcap/x1l \
      --output ./data/arrow_dataset/x1l \
      --instruction "用左手抓起桌上的物体"

默认按录包的主题和消息类型识别机型，也可通过 --robot-type 指定。
X1 使用 CameraInfo 或 TransformStamped；旧 JSON 头部相机布局识别为 X1_old。
--input 可接多个文件或目录，每个 .mcap 对应一个 episode。X1_io、X1_old 和 X1
可以混转；X1L 相机列不同，需单独转换。完成后查看输出目录中的
conversion_report.json，核对识别的机型、有效帧数及丢帧原因。
"""

from __future__ import annotations
import argparse
import bisect
import hashlib
import json
import math
import struct
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator, Iterator, Sequence

import cv2
import datasets as hg_datasets
import numpy as np
import torch
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.holobrain.configs import (  # noqa: E402
    hc_tj_mcap_profiles as profiles,
)
from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    parse_camera_info_msg,
)
from robo_orchard_lab.dataset.datatypes import (  # noqa: E402
    BatchCameraDataEncoded,
    BatchCameraDataEncodedFeature,
    BatchFrameTransform,
    BatchJointsState,
    BatchJointsStateFeature,
    Distortion,
)
from robo_orchard_lab.dataset.robot.packaging import (  # noqa: E402
    DataFrame,
    DatasetPackaging,
    EpisodeData,
    EpisodeMeta,
    EpisodePackaging,
    InstructionData,
    RobotData,
    RobotDescriptionFormat,
    TaskData,
)

__all__ = ["convert_hc_tj_mcap", "main"]

MCAP_MAGIC = b"\x89MCAP0\r\n"
MCAP_DATA_END = b"\x0f" + struct.pack("<Q", 4) + struct.pack("<I", 0)
MCAP_EMPTY_FOOTER = (
    b"\x02" + struct.pack("<Q", 20) + struct.pack("<QQI", 0, 0, 0)
)

DEFAULT_DEPTH_TOLERANCE_NS = 50_000_000
DEFAULT_JOINT_TOLERANCE_NS = 20_000_000
DEFAULT_FINGER_TOLERANCE_NS = 150_000_000


@dataclass(slots=True)
class _RecoveryInfo:
    recovered: bool
    source_size: int
    recovery_offset: int | None
    discarded_bytes: int
    complete_records: int
    complete_chunks: int


@dataclass(slots=True)
class _CompressedSample:
    timestamp_ns: int
    data: bytes
    image_hw: tuple[int, int]


@dataclass(slots=True)
class _JointSample:
    timestamp_ns: int
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    waist: tuple[float, ...] = ()


@dataclass(slots=True)
class _FingerSample:
    timestamp_ns: int
    position: float


@dataclass(slots=True)
class _Calibration:
    timestamp_ns: int
    intrinsic_mat: np.ndarray
    distortion: np.ndarray
    image_hw: tuple[int, int]


@dataclass(slots=True)
class _CameraPose:
    timestamp_ns: int
    xyz: np.ndarray
    quat_wxyz: np.ndarray


@dataclass(slots=True)
class _ParsedSource:
    profile: profiles.RobotProfile
    streams: dict[str, list[Any]]
    message_counts: dict[str, int]
    command_zero_tail_messages: int
    finger_trimmed_tail_messages: int


@dataclass(slots=True)
class _CameraImage:
    sample: _CompressedSample
    calibration: _Calibration
    pose: _CameraPose


@dataclass(slots=True)
class _SynchronizedFrame:
    timestamp_ns: int
    images: dict[str, _CameraImage]
    joint_state: _JointSample
    joint_command: _JointSample
    right_finger_command: _FingerSample
    left_finger_command: _FingerSample


def _normalize_msgtype(msgtype: str) -> str:
    """Normalize ROS 2 type aliases embedded by the source MCAP."""
    if "/msg/" in msgtype:
        return msgtype
    package, separator, type_name = msgtype.partition("/")
    if not separator or not package or not type_name:
        return msgtype
    return f"{package}/msg/{type_name}"


def _scan_complete_mcap_records(data: bytes) -> tuple[int, int, int]:
    """Return the last complete top-level record boundary and counts.

    The returned offset excludes an MCAP trailing magic sequence. A valid
    closed file is recognized by its trailing magic and does not need this
    boundary for reading.
    """
    if not data.startswith(MCAP_MAGIC):
        raise ValueError("Input is not an MCAP file: leading magic is invalid")

    offset = len(MCAP_MAGIC)
    records = 0
    chunks = 0
    while offset + 9 <= len(data):
        if data[offset : offset + len(MCAP_MAGIC)] == MCAP_MAGIC:
            break
        opcode = data[offset]
        record_size = struct.unpack_from("<Q", data, offset + 1)[0]
        record_end = offset + 9 + record_size
        if record_end > len(data):
            break
        records += 1
        chunks += opcode == 0x06
        offset = record_end
    return offset, records, chunks


def _scan_complete_mcap_file(source_path: Path) -> tuple[int, int, int, bool]:
    """Scan top-level MCAP record boundaries without loading the file."""
    source_size = source_path.stat().st_size
    with source_path.open("rb") as source:
        if source.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
            raise ValueError(
                "Input is not an MCAP file: leading magic is invalid"
            )
        if source_size >= len(MCAP_MAGIC):
            source.seek(source_size - len(MCAP_MAGIC))
            normally_closed = source.read(len(MCAP_MAGIC)) == MCAP_MAGIC
        else:
            normally_closed = False

        offset = len(MCAP_MAGIC)
        records = 0
        chunks = 0
        while offset + 9 <= source_size:
            source.seek(offset)
            header = source.read(9)
            if header[: len(MCAP_MAGIC)] == MCAP_MAGIC:
                break
            record_size = struct.unpack_from("<Q", header, 1)[0]
            record_end = offset + 9 + record_size
            if record_end > source_size:
                break
            records += 1
            chunks += header[0] == 0x06
            offset = record_end
    return offset, records, chunks, normally_closed


def _copy_prefix(source_path: Path, destination: Path, size: int) -> None:
    """Copy exactly ``size`` bytes for a recovered MCAP prefix."""
    remaining = size
    with source_path.open("rb") as source, destination.open("wb") as target:
        while remaining:
            block = source.read(min(8 * 1024 * 1024, remaining))
            if not block:
                raise OSError(f"Unexpected EOF while recovering {source_path}")
            target.write(block)
            remaining -= len(block)
        target.write(MCAP_DATA_END + MCAP_EMPTY_FOOTER + MCAP_MAGIC)


@contextmanager
def _readable_mcap_path(
    source_path: Path, recover_truncated: bool
) -> Generator[tuple[Path, _RecoveryInfo], None, None]:
    """Yield a readable MCAP path without modifying the source file.

    A normally closed MCAP is yielded directly. An unclosed or truncated MCAP
    requires ``recover_truncated=True``; only complete top-level records are
    copied, followed by a minimal DataEnd/Footer/trailing-magic sequence. The
    temporary copy is deleted when the context exits, including on errors.
    """
    source_size = source_path.stat().st_size
    recovery_offset, complete_records, complete_chunks, normally_closed = (
        _scan_complete_mcap_file(source_path)
    )
    if normally_closed:
        yield (
            source_path,
            _RecoveryInfo(
                recovered=False,
                source_size=source_size,
                recovery_offset=None,
                discarded_bytes=0,
                complete_records=complete_records,
                complete_chunks=complete_chunks,
            ),
        )
        return

    if not recover_truncated:
        raise ValueError(
            "Input MCAP is missing a valid footer or contains a truncated "
            "record; pass --recover-truncated to keep complete records"
        )
    if recovery_offset <= len(MCAP_MAGIC):
        raise ValueError("Input MCAP contains no complete records to recover")

    with tempfile.TemporaryDirectory(prefix="hc_tj_mcap_recovery_") as tmp:
        recovered_path = Path(tmp) / source_path.name
        _copy_prefix(source_path, recovered_path, recovery_offset)
        yield (
            recovered_path,
            _RecoveryInfo(
                recovered=True,
                source_size=source_size,
                recovery_offset=recovery_offset,
                discarded_bytes=source_size - recovery_offset,
                complete_records=complete_records,
                complete_chunks=complete_chunks,
            ),
        )


def _deserialize_message(
    typestore: Any,
    raw: bytes | memoryview,
    msgtype: str,
    *,
    allow_zero_tail: bool,
    allow_eight_byte_tail: bool = False,
) -> tuple[Any, bool]:
    """Deserialize CDR with topic-specific eight-byte tail exceptions."""
    raw_bytes = bytes(raw)
    try:
        return typestore.deserialize_cdr(raw_bytes, msgtype), False
    except Exception as original_error:
        tail = raw_bytes[-8:]
        tail_allowed = len(tail) == 8 and (
            allow_eight_byte_tail or (allow_zero_tail and tail == bytes(8))
        )
        if not tail_allowed:
            raise ValueError(
                f"Failed to deserialize {msgtype}; unsupported trailing data "
                "or malformed CDR payload"
            ) from original_error
        try:
            return typestore.deserialize_cdr(raw_bytes[:-8], msgtype), True
        except Exception as trimmed_error:
            raise ValueError(
                f"Failed to deserialize {msgtype} after removing its allowed "
                "eight-byte zero tail"
            ) from trimmed_error


def _header_timestamp_ns(message: Any, log_time_ns: int) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return int(log_time_ns)
    timestamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    return timestamp_ns if timestamp_ns > 0 else int(log_time_ns)


def _joint_indices(
    message: Any,
    topic: str,
    selected: tuple[str, ...],
    exact_order: tuple[str, ...] | None,
) -> list[int]:
    names = tuple(message.name)
    if exact_order is not None and names != exact_order:
        raise ValueError(
            f"{topic} joint order mismatch: expected {exact_order}, "
            f"got {names}"
        )
    indices = {name: index for index, name in enumerate(names)}
    if len(indices) != len(names) or not indices.keys() >= set(selected):
        raise ValueError(
            f"{topic} duplicate or missing joint names: "
            f"required {selected}, got {names}"
        )
    for field in ("position", "velocity", "effort"):
        size = len(getattr(message, field))
        if size != len(names) and (size or field == "position"):
            raise ValueError(
                f"{topic} {field} has {size} values for {len(names)} names"
            )
    return [indices[name] for name in selected]


def _parse_joint_sample(
    message: Any,
    timestamp_ns: int,
    topic: str,
    profile: profiles.RobotProfile,
) -> _JointSample:
    """Project arm (and configured waist) states and retain waist for X1 FK."""
    measured = topic == profile.joint_state
    exact_order = profile.state_order if measured else profile.command_order
    waist_joints = (
        profile.waist_joints
        if measured and profile.waist_parent is not None
        else ()
    )
    selected_joints = (
        *profiles.ARM_JOINT_NAMES,
        *profile.recorded_waist_joints,
    )
    indices = _joint_indices(message, topic, selected_joints, exact_order)

    def select(values: Sequence[float]) -> np.ndarray:
        if not len(values):
            return np.zeros(len(indices), dtype=np.float32)
        result = np.asarray(values, dtype=np.float32)[indices]
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{topic} contains non-finite joint values")
        return result

    waist = tuple(
        float(message.position[message.name.index(name)])
        for name in waist_joints
    )
    if not all(math.isfinite(v) for v in waist):
        raise ValueError(f"{topic} contains non-finite waist positions")
    return _JointSample(
        timestamp_ns,
        select(message.position),
        select(message.velocity),
        select(message.effort),
        waist,
    )


def _parse_finger_sample(
    message: Any,
    timestamp_ns: int,
    topic: str,
    profile: profiles.RobotProfile,
) -> _FingerSample:
    """Validate the hand arrays and select the binary command by name."""
    name = (
        profile.right_hand_joint
        if topic == profile.right_hand
        else profile.left_hand_joint
    )
    selected = (name,)
    if name not in message.name and profile.binary_hand_joint:
        selected = (profile.binary_hand_joint,)
        continuous = profile.continuous_hand_joint
        if continuous and continuous in message.name:
            selected += (continuous,)
    index, *extra = _joint_indices(
        message, topic, selected, (name,) if profile.singleton_hands else None
    )
    if extra and not 0 <= float(message.position[extra[0]]) <= 1:
        raise ValueError(
            f"{topic} gripper continuous value must be finite in [0, 1]"
        )
    position = float(message.position[index])
    if position not in (0.0, 1.0):
        raise ValueError(
            f"{topic} position must be the binary end-effector state 0 or 1"
        )
    return _FingerSample(timestamp_ns, position)


def _json_object(message: Any, topic: str) -> dict[str, Any]:
    try:
        value = json.loads(message.data)
    except (AttributeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"{topic} does not contain valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{topic} JSON root must be an object")
    return value


def _finite_vector(value: Any, length: int, field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain {length} finite numbers")
    return array


def _parse_calibration(
    message: Any, timestamp_ns: int, camera: profiles.CameraProfile
) -> _Calibration:
    if camera.calibration_type == profiles.CAMERA_INFO:
        intrinsic = parse_camera_info_msg(message)[:3, :3].astype(np.float32)
        distortion = np.zeros(5, dtype=np.float32)
        coefficients = message.d[:5]
        distortion[: len(coefficients)] = coefficients
        return _Calibration(
            timestamp_ns,
            intrinsic,
            distortion,
            (message.height, message.width),
        )
    value = _json_object(message, camera.calibration)
    if value["schema"] != "hc_camera_calibration/v1":
        raise ValueError("unsupported schema")
    if value["camera"] != camera.frame_id:
        raise ValueError(f"camera must be {camera.frame_id!r}")
    color_resolution = value["resolution"]["color"]
    depth_resolution = value["resolution"]["depth"]
    color_wh = (
        int(color_resolution["width"]),
        int(color_resolution["height"]),
    )
    depth_wh = (
        int(depth_resolution["width"]),
        int(depth_resolution["height"]),
    )
    if color_wh != depth_wh or min(color_wh) <= 0:
        raise ValueError("RGB and depth resolutions must match")
    # Depth PNGs are already registered to RGB on the recording side.
    rgb = value["rgb"]
    intrinsic = np.array(
        [
            [rgb["fx"], 0.0, rgb["cx"]],
            [0.0, rgb["fy"], rgb["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    if (
        not np.all(np.isfinite(intrinsic))
        or min(float(rgb["fx"]), float(rgb["fy"])) <= 0
    ):
        raise ValueError("RGB intrinsic is invalid")
    expected_order = ["k1", "k2", "p1", "p2", "k3"]
    if rgb["distortion_order"] != expected_order:
        raise ValueError("unsupported RGB distortion order")
    distortion = _finite_vector(
        rgb["distortion_coefficients"], 5, "RGB distortion"
    ).astype(np.float32)
    return _Calibration(
        timestamp_ns, intrinsic, distortion, (color_wh[1], color_wh[0])
    )


def _parse_pose(
    value: dict[str, Any],
    timestamp_ns: int,
    camera: profiles.CameraProfile,
    reference_frame: str,
) -> _CameraPose:
    if value["schema"] != "hc_robot_camera_extrinsics/v1":
        raise ValueError("unsupported schema")
    if value["common_frame"] != reference_frame:
        raise ValueError(f"common_frame must be {reference_frame!r}")
    camera_transforms = [
        item
        for item in value["transforms"]
        if item.get("parent_frame") == reference_frame
        and item.get("child_frame") == camera.pose_child
    ]
    if len(camera_transforms) != 1:
        raise ValueError(
            f"expected one transform with parent {reference_frame} "
            f"and child {camera.pose_child}"
        )
    camera_tf = camera_transforms[0]
    xyz = _finite_vector(
        camera_tf["translation_m"], 3, "camera translation"
    ).astype(np.float32)
    quat_xyzw = _finite_vector(
        camera_tf["rotation_xyzw"], 4, "camera quaternion"
    )
    quat_norm = float(np.linalg.norm(quat_xyzw))
    if not math.isclose(quat_norm, 1.0, rel_tol=0, abs_tol=1e-5):
        raise ValueError("camera quaternion must be normalized")
    quat_xyzw /= quat_norm
    quat_wxyz = quat_xyzw[[3, 0, 1, 2]].astype(np.float32)
    return _CameraPose(timestamp_ns, xyz, quat_wxyz)


def _parse_image(
    message: Any, timestamp_ns: int, topic: str, *, depth: bool
) -> _CompressedSample:
    data = bytes(message.data)
    format_lower = str(message.format).lower()
    if depth:
        if "png" not in format_lower:
            raise ValueError(f"{topic} image is not PNG")
        read_flag = cv2.IMREAD_UNCHANGED
    else:
        if "jpeg" not in format_lower and "jpg" not in format_lower:
            raise ValueError(f"{topic} image is not JPEG")
        read_flag = cv2.IMREAD_COLOR
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), read_flag)
    if decoded is None:
        raise ValueError(f"{topic} image cannot be decoded")
    if depth and (decoded.ndim != 2 or decoded.dtype != np.uint16):
        raise ValueError(f"{topic} must decode as single-channel uint16")
    return _CompressedSample(timestamp_ns, data, decoded.shape[:2])


def _resolve_stamped_poses(
    samples: list[tuple[int, Any]],
    states: list[_JointSample],
    profile: profiles.RobotProfile,
    camera: profiles.CameraProfile,
) -> tuple[list[_CameraPose], float]:
    """Express recorded camera poses in the robot reference frame.

    States must be sorted by sensor time. Base-relative measurements use
    the nearest measured waist configuration before checking pose constancy.
    The recording topic identifies the camera across firmware frame aliases.
    """
    if camera.stamped_pose is None:
        raise ValueError(f"{camera.extrinsics} has no stamped pose decoder")
    state_times = [state.timestamp_ns for state in states]
    poses = []
    atol = 1e-6
    for stamp, message in sorted(samples, key=lambda item: item[0]):
        try:
            waist = None
            if message.header.frame_id.strip() == profile.waist_parent:
                state, _ = _nearest_sample(
                    states, state_times, stamp, prefer_later=True
                )
                waist = state.waist
                atol = 1e-4
            camera_to_robot = camera.stamped_pose(message, waist)
            rotation = Rotation.from_matrix(camera_to_robot[:3, :3])
            poses.append(
                _CameraPose(
                    stamp,
                    camera_to_robot[:3, 3].astype(np.float32),
                    rotation.as_quat()[[3, 0, 1, 2]].astype(np.float32),
                )
            )
        except ValueError as error:
            raise ValueError(
                f"{camera.extrinsics} at {stamp}: {error}"
            ) from error
    return poses, atol


def _check_static_calibration(
    streams: dict[str, list[Any]], camera: profiles.CameraProfile
) -> None:
    """Require a constant intrinsic calibration and matching image shapes."""
    calibrations = streams[camera.calibration]
    first = calibrations[0]
    intrinsic_atol = (
        1e-6 if camera.calibration_type == profiles.CAMERA_INFO else 1e-7
    )
    for current in calibrations[1:]:
        if (
            current.image_hw != first.image_hw
            or not np.allclose(
                current.intrinsic_mat,
                first.intrinsic_mat,
                rtol=0,
                atol=intrinsic_atol,
            )
            or not np.allclose(
                current.distortion,
                first.distortion,
                rtol=0,
                atol=intrinsic_atol,
            )
        ):
            raise ValueError(
                f"{camera.calibration} changes within the episode"
            )
    for topic in (camera.color, camera.depth):
        if any(image.image_hw != first.image_hw for image in streams[topic]):
            raise ValueError(
                f"{topic} image shape differs from {camera.calibration}"
            )


def _check_static_extrinsics(
    streams: dict[str, list[Any]],
    camera: profiles.CameraProfile,
    *,
    pose_atol: float = 1e-7,
) -> None:
    """Require a constant camera pose in the robot reference frame."""
    poses = streams[camera.extrinsics]
    pose = poses[0]
    for current in poses[1:]:
        if not np.allclose(
            pose.xyz, current.xyz, rtol=0, atol=pose_atol
        ) or not (
            np.allclose(
                pose.quat_wxyz, current.quat_wxyz, rtol=0, atol=pose_atol
            )
            or np.allclose(
                pose.quat_wxyz, -current.quat_wxyz, rtol=0, atol=pose_atol
            )
        ):
            raise ValueError(f"{camera.extrinsics} changes within the episode")


def _validate_connections(
    connections: Sequence[Any], profile: profiles.RobotProfile
) -> None:
    expected = profile.topic_types
    found = set()
    for connection in connections:
        if connection.topic in expected:
            actual = _normalize_msgtype(connection.msgtype)
            if expected[connection.topic] != actual:
                raise ValueError(
                    f"{connection.topic} type mismatch: "
                    f"expected {expected[connection.topic]}, got {actual}"
                )
            found.add(connection.topic)
    if missing := expected.keys() - found:
        raise ValueError(f"Required MCAP topics missing: {sorted(missing)}")


def _load_source(
    read_path: Path, profile: profiles.RobotProfile
) -> _ParsedSource:
    """Decode required streams once. Keep original topics and sensor times."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    topic_types = profile.topic_types
    streams: dict[str, list[Any]] = {topic: [] for topic in topic_types}
    camera_by_topic = {
        topic: camera
        for camera in profile.cameras
        for topic in (
            camera.color,
            camera.depth,
            camera.calibration,
            camera.extrinsics,
        )
    }
    transforms: dict[str, list[tuple[int, Any]]] = {}
    command_tails = hand_tails = 0
    with AnyReader([read_path]) as reader:
        _validate_connections(reader.connections, profile)
        selected = [c for c in reader.connections if c.topic in streams]
        for connection, log_time_ns, raw in reader.messages(
            connections=selected
        ):
            topic = connection.topic
            hand = topic in (profile.right_hand, profile.left_hand)
            try:
                message, trimmed = _deserialize_message(
                    typestore,
                    raw,
                    topic_types[topic],
                    allow_zero_tail=profile.legacy_io_cdr
                    and topic == profile.joint_command,
                    allow_eight_byte_tail=profile.legacy_io_cdr and hand,
                )
                timestamp_ns = _header_timestamp_ns(message, log_time_ns)
                if hand:
                    sample = _parse_finger_sample(
                        message, timestamp_ns, topic, profile
                    )
                    hand_tails += trimmed
                elif topic in (profile.joint_state, profile.joint_command):
                    sample = _parse_joint_sample(
                        message, timestamp_ns, topic, profile
                    )
                    command_tails += trimmed
                else:
                    camera = camera_by_topic[topic]
                    if topic == camera.calibration:
                        sample = _parse_calibration(
                            message, timestamp_ns, camera
                        )
                    elif (
                        topic == camera.extrinsics
                        and camera.stamped_pose is not None
                    ):
                        # Resolve poses once all waist states are available.
                        transforms.setdefault(topic, []).append(
                            (timestamp_ns, message)
                        )
                        continue
                    elif topic == camera.extrinsics:
                        sample = _parse_pose(
                            _json_object(message, topic),
                            timestamp_ns,
                            camera,
                            profile.reference_frame,
                        )
                    else:
                        sample = _parse_image(
                            message,
                            timestamp_ns,
                            topic,
                            depth=topic == camera.depth,
                        )
                streams[topic].append(sample)
            except (
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
                cv2.error,
            ) as error:
                raise ValueError(
                    f"{topic} at {log_time_ns}: {error}"
                ) from error
    for topic, series in streams.items():
        if topic not in transforms:
            if not series:
                raise ValueError(f"Required topic {topic} has no messages")
            series.sort(key=lambda sample: sample.timestamp_ns)
    for camera in profile.cameras:
        pose_atol = 1e-7
        if samples := transforms.get(camera.extrinsics):
            streams[camera.extrinsics], pose_atol = _resolve_stamped_poses(
                samples, streams[profile.joint_state], profile, camera
            )
        elif not streams[camera.extrinsics]:
            raise ValueError(
                f"Required topic {camera.extrinsics} has no messages"
            )
        if camera.calibration_tolerance_ns is None:
            _check_static_calibration(streams, camera)
        if camera.effective_extrinsics_tolerance_ns is None:
            _check_static_extrinsics(streams, camera, pose_atol=pose_atol)
    return _ParsedSource(
        profile,
        streams,
        {k: len(v) for k, v in streams.items()},
        command_tails,
        hand_tails,
    )


def _nearest_sample(
    samples: Sequence[Any],
    timestamps: Sequence[int],
    target_ns: int,
    *,
    prefer_later: bool = False,
) -> tuple[Any, int]:
    """Match sensor time. Equidistant waist FK selects the later state."""
    index = bisect.bisect_left(timestamps, target_ns)
    candidates = []
    if index < len(samples):
        candidates.append(index)
    if index > 0:
        candidates.append(index - 1)
    if not candidates:
        raise ValueError("Cannot synchronize against an empty source stream")
    selected = min(
        candidates,
        key=lambda candidate: (
            abs(timestamps[candidate] - target_ns),
            -timestamps[candidate] if prefer_later else timestamps[candidate],
        ),
    )
    return samples[selected], abs(timestamps[selected] - target_ns)


def _synchronize_source(
    source: _ParsedSource,
) -> tuple[list[_SynchronizedFrame], dict[str, Any]]:
    """Match each stream to its own anchor, dropping incomplete RGB rows."""
    profile = source.profile
    head = profile.cameras[0]
    # Each rule matches its topic against an already selected anchor.
    rules = {}
    for index, camera in enumerate(profile.cameras):
        rgb = camera.column
        depth = f"{rgb}_depth"
        if index:
            rules[rgb] = camera.color, head.column, DEFAULT_DEPTH_TOLERANCE_NS
        rules[depth] = camera.depth, rgb, DEFAULT_DEPTH_TOLERANCE_NS
        cal_tolerance = camera.calibration_tolerance_ns
        ext_tolerance = camera.effective_extrinsics_tolerance_ns
        for key in (rgb, depth):
            if cal_tolerance is not None:
                rules[f"{key}_calibration"] = (
                    camera.calibration,
                    key,
                    cal_tolerance,
                )
            if ext_tolerance is not None:
                rules[f"{key}_extrinsics"] = (
                    camera.extrinsics,
                    key,
                    ext_tolerance,
                )
    rules.update(
        {
            "joint_state": (
                profile.joint_state,
                head.column,
                DEFAULT_JOINT_TOLERANCE_NS,
            ),
            "joint_command": (
                profile.joint_command,
                head.column,
                DEFAULT_JOINT_TOLERANCE_NS,
            ),
            "right_finger_command": (
                profile.right_hand,
                head.column,
                DEFAULT_FINGER_TOLERANCE_NS,
            ),
            "left_finger_command": (
                profile.left_hand,
                head.column,
                DEFAULT_FINGER_TOLERANCE_NS,
            ),
        }
    )
    timestamps = {
        topic: [s.timestamp_ns for s in samples]
        for topic, samples in source.streams.items()
    }
    errors: dict[str, list[int]] = {key: [] for key in rules}
    drops: Counter[str] = Counter()
    frames = []
    for color in source.streams[head.color]:
        selected = {head.column: color}
        for key, (topic, anchor, tolerance_ns) in rules.items():
            sample, error_ns = _nearest_sample(
                source.streams[topic],
                timestamps[topic],
                selected[anchor].timestamp_ns,
            )
            if error_ns > tolerance_ns:
                reason = "depth" if key == f"{head.column}_depth" else key
                drops[f"{reason}_outside_tolerance"] += 1
                break
            selected[key] = sample
            errors[key].append(error_ns)
        else:
            images = {}
            for camera in profile.cameras:
                for key, topic in zip(
                    camera.columns, (camera.color, camera.depth), strict=True
                ):
                    image = selected[key]
                    calibration = selected.get(
                        f"{key}_calibration",
                        source.streams[camera.calibration][0],
                    )
                    pose = selected.get(
                        f"{key}_extrinsics",
                        source.streams[camera.extrinsics][0],
                    )
                    if image.image_hw != calibration.image_hw:
                        raise ValueError(
                            f"{topic} at {image.timestamp_ns}: "
                            f"shape differs from {camera.calibration}"
                        )
                    images[key] = _CameraImage(image, calibration, pose)
            frames.append(
                _SynchronizedFrame(
                    color.timestamp_ns,
                    images,
                    selected["joint_state"],
                    selected["joint_command"],
                    selected["right_finger_command"],
                    selected["left_finger_command"],
                )
            )
    if not frames:
        raise ValueError(
            f"No RGB frames satisfy all tolerances: {dict(drops)}"
        )

    sync_error_ms = {}
    for name, values in errors.items():
        array = np.asarray(values, dtype=np.float64) / 1_000_000
        report_key = "depth" if name == f"{head.column}_depth" else name
        sync_error_ms[report_key] = {
            "max": float(array.max()) if len(array) else None,
            "mean": float(array.mean()) if len(array) else None,
            "p95": float(np.percentile(array, 95)) if len(array) else None,
            "tolerance": rules[name][2] / 1_000_000,
        }
    return frames, {
        "candidate_rgb_frames": len(source.streams[head.color]),
        "output_frames": len(frames),
        "dropped_frames": len(source.streams[head.color]) - len(frames),
        "dropped_by_reason": dict(sorted(drops.items())),
        "nearest_neighbor_error_ms": sync_error_ms,
    }


class _HcTjEpisodePackaging(EpisodePackaging):
    """Adapt one validated, synchronized hc_tj episode for RODataset."""

    def __init__(
        self,
        frames: list[_SynchronizedFrame],
        profile: profiles.RobotProfile,
        urdf_content: str,
        task_name: str,
        instruction: str,
        source_sha256: str,
    ) -> None:
        self.frames = frames
        self.profile = profile
        self.urdf_content = urdf_content
        self.task_name = task_name
        self.instruction = instruction
        self.source_sha256 = source_sha256

    def generate_episode_meta(self) -> EpisodeMeta:
        """Return the single episode's robot, task, and truncation metadata."""
        return EpisodeMeta(
            episode=EpisodeData(
                truncated=True,
                info={"uuid": self.source_sha256},
            ),
            robot=RobotData(
                name=self.profile.robot_name,
                content=self.urdf_content,
                content_format=RobotDescriptionFormat.URDF,
            ),
            task=TaskData(
                name=self.task_name,
                description=self.instruction,
            ),
        )

    def _joint_state(
        self,
        sample: _JointSample,
        right_finger: _FingerSample,
        left_finger: _FingerSample,
    ) -> BatchJointsState:
        """Insert each binary gripper state after its seven arm joints.

        The finger topics carry position only, so their velocity and effort
        entries are always zero. Any ``profile.recorded_waist_joints`` follow
        ``L_ban`` at the end of the vector.
        """
        total_arms = len(profiles.ARM_JOINT_NAMES)
        right_arm = total_arms // 2

        def with_fingers(
            values: np.ndarray, right_value: float, left_value: float
        ) -> np.ndarray:
            return np.concatenate(
                (
                    values[:right_arm],
                    np.asarray([right_value], dtype=np.float32),
                    values[right_arm:total_arms],
                    np.asarray([left_value], dtype=np.float32),
                    values[total_arms:],
                )
            )

        position = with_fingers(
            sample.position, right_finger.position, left_finger.position
        )
        velocity = with_fingers(sample.velocity, 0.0, 0.0)
        effort = with_fingers(sample.effort, 0.0, 0.0)
        return BatchJointsState(
            position=torch.from_numpy(position[None]),
            velocity=torch.from_numpy(velocity[None]),
            effort=torch.from_numpy(effort[None]),
            names=list(self.profile.dataset_joint_names),
            timestamps=[sample.timestamp_ns],
        )

    def _camera(
        self,
        image: _CameraImage,
        camera: profiles.CameraProfile,
        *,
        depth: bool,
    ) -> BatchCameraDataEncoded:
        calibration = image.calibration
        sample = image.sample
        # The recorded transform maps camera coordinates into the robot frame.
        camera_to_robot = BatchFrameTransform(
            parent_frame_id=self.profile.reference_frame,
            child_frame_id=camera.frame_id,
            xyz=torch.from_numpy(image.pose.xyz[None]),
            quat=torch.from_numpy(image.pose.quat_wxyz[None]),
            timestamps=[sample.timestamp_ns],
        )
        return BatchCameraDataEncoded(
            topic=camera.output_topics[depth],
            frame_id=camera.frame_id,
            image_shape=calibration.image_hw,
            intrinsic_matrices=torch.from_numpy(
                calibration.intrinsic_mat[None]
            ),
            distortion=Distortion(
                model="plumb_bob",
                coefficients=torch.from_numpy(calibration.distortion),
            ),
            pose=camera_to_robot,
            sensor_data=[sample.data],
            format="png" if depth else "jpeg",
            timestamps=[sample.timestamp_ns],
        )

    def generate_frames(self) -> Generator[DataFrame, None, None]:
        """Yield RGB-keyed frames with 16-axis arm and gripper states."""
        instruction = InstructionData(
            name=self.task_name,
            json_content={"description": self.instruction},
        )
        try:
            for frame in self.frames:
                timestamp_ns = frame.timestamp_ns
                hands = (frame.right_finger_command, frame.left_finger_command)
                features = {
                    "joints": self._joint_state(frame.joint_state, *hands),
                    "actions": self._joint_state(frame.joint_command, *hands),
                }
                for camera in self.profile.cameras:
                    for column, depth in zip(
                        camera.columns, (False, True), strict=True
                    ):
                        features[column] = self._camera(
                            frame.images[column], camera, depth=depth
                        )
                yield DataFrame(
                    features=features,
                    instruction=instruction,
                    timestamp_ns_min=timestamp_ns,
                    timestamp_ns_max=timestamp_ns,
                )
        finally:
            # Packaging consumes one episode before requesting the next.
            # Release compressed buffers so directory conversion is bounded
            # by one MCAP rather than all source episodes.
            self.frames.clear()


def _dataset_features(profile: profiles.RobotProfile) -> hg_datasets.Features:
    fields = {
        "joints": BatchJointsStateFeature(dtype="float32"),
        "actions": BatchJointsStateFeature(dtype="float32"),
    }
    for camera in profile.cameras:
        for column in camera.columns:
            fields[column] = BatchCameraDataEncodedFeature(dtype="float32")
    return hg_datasets.Features(fields)


def _resolve_input_paths(
    input_path: str | Path | Sequence[str | Path],
) -> list[Path]:
    """Resolve files and directories into unique, ordered MCAP paths."""
    raw_inputs = (
        [input_path]
        if isinstance(input_path, (str, Path))
        else list(input_path)
    )
    if not raw_inputs:
        raise ValueError("At least one input MCAP or directory is required")

    resolved: set[Path] = set()
    for raw_input in raw_inputs:
        path = Path(raw_input).expanduser().resolve()
        if path.is_dir():
            resolved.update(item.resolve() for item in path.rglob("*.mcap"))
        elif path.is_file():
            if path.suffix != ".mcap":
                raise ValueError(
                    f"Input file must use the .mcap suffix: {path}"
                )
            resolved.add(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    if not resolved:
        raise FileNotFoundError(
            "No .mcap files were found in the provided input paths"
        )
    return sorted(resolved, key=str)


def _sha256_file(source_path: Path) -> str:
    """Hash a source MCAP without retaining its contents in memory."""
    digest = hashlib.sha256()
    with source_path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _episode_report(
    source_path: Path,
    source_sha256: str,
    recovery: _RecoveryInfo,
    parsed: _ParsedSource,
    frame_report: dict[str, Any],
) -> dict[str, Any]:
    """Build the audit report for one converted source episode."""
    return {
        "source": {
            "path": str(source_path),
            "size_bytes": recovery.source_size,
            "sha256": source_sha256,
        },
        "recovery": {
            "recovered": recovery.recovered,
            "complete_records": recovery.complete_records,
            "complete_chunks": recovery.complete_chunks,
            "recovery_offset": recovery.recovery_offset,
            "discarded_bytes": recovery.discarded_bytes,
        },
        "robot_type": parsed.profile.name,
        "messages": parsed.message_counts,
        "joint_command_zero_tail_messages": (
            parsed.command_zero_tail_messages
        ),
        "finger_command_trimmed_tail_messages": (
            parsed.finger_trimmed_tail_messages
        ),
        "frames": frame_report,
    }


class _HcTjEpisodeCollection:
    """Lazily parse ordered MCAP paths into pickleable episode sources."""

    def __init__(
        self,
        *,
        sources: dict[Path, profiles.RobotProfile],
        urdf_contents: dict[profiles.RobotProfile, str],
        task_name: str,
        instruction: str,
        recover_truncated: bool,
    ) -> None:
        self.sources = sources
        self.urdf_contents = urdf_contents
        self.task_name = task_name
        self.instruction = instruction
        self.recover_truncated = recover_truncated
        self.reports: list[dict[str, Any]] = []

    def __iter__(self) -> Iterator[_HcTjEpisodePackaging]:
        self.reports.clear()
        for source_path, profile in self.sources.items():
            source_sha256 = _sha256_file(source_path)
            with _readable_mcap_path(source_path, self.recover_truncated) as (
                read_path,
                recovery,
            ):
                try:
                    parsed = _load_source(read_path, profile)
                    frames, frame_report = _synchronize_source(parsed)
                except ValueError as error:
                    raise ValueError(
                        f"{source_path} ({profile.name}): {error}"
                    ) from error
            self.reports.append(
                _episode_report(
                    source_path,
                    source_sha256,
                    recovery,
                    parsed,
                    frame_report,
                )
            )
            del parsed  # Retain only samples referenced by accepted frames.
            yield _HcTjEpisodePackaging(
                frames=frames,
                profile=profile,
                urdf_content=self.urdf_contents[profile],
                task_name=self.task_name,
                instruction=self.instruction,
                source_sha256=source_sha256,
            )


def _preflight_sources(
    source_paths: list[Path], robot_type: str, recover_truncated: bool
) -> dict[Path, profiles.RobotProfile]:
    """Resolve and validate every recording before creating the dataset."""
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as error:
        raise RuntimeError(
            "rosbags is required; install the holobrain_0 optional extra"
        ) from error

    sources = {}
    for path in source_paths:
        profile_name = robot_type
        try:
            with (
                _readable_mcap_path(path, recover_truncated) as (read_path, _),
                AnyReader([read_path]) as reader,
            ):
                topic_types: dict[str, set[str]] = {}
                for connection in reader.connections:
                    topic_types.setdefault(connection.topic, set()).add(
                        _normalize_msgtype(connection.msgtype)
                    )
                profile = profiles.resolve_profile(topic_types, robot_type)
                profile_name = profile.name
                _validate_connections(reader.connections, profile)
        except ValueError as error:
            raise ValueError(f"{path} ({profile_name}): {error}") from error
        sources[path] = profile
    first = sources[source_paths[0]]
    if any(
        (
            tuple(c.column for c in profile.cameras),
            profile.reference_frame,
            profile.dataset_joint_names,
        )
        != (
            tuple(c.column for c in first.cameras),
            first.reference_frame,
            first.dataset_joint_names,
        )
        for profile in sources.values()
    ):
        files = ", ".join(
            f"{path} ({profile.name})" for path, profile in sources.items()
        )
        raise ValueError(
            f"Incompatible camera columns or robot profiles; "
            f"convert separately: {files}"
        )
    return sources


def convert_hc_tj_mcap(
    *,
    input_path: str | Path | Sequence[str | Path],
    output_path: str | Path,
    urdf_path: str | Path | None = None,
    robot_type: str = "auto",
    task_name: str,
    instruction: str,
    recover_truncated: bool = False,
    force_overwrite: bool = False,
) -> dict[str, Any]:
    """Convert hc_tj MCAP files into one multi-episode HoloBrain RODataset.

    The ``joints`` and ``actions`` columns store ``Joint1_R..Joint7_R, R_ban,
    Joint1_L..Joint7_L, L_ban`` (16 axes on X1, plus ``JGJ_Joint, QGJ_Joint,
    YGJ_Joint, QG_Joint`` for 20 axes on X1L). The two ``*_ban`` positions are
    synchronized binary end-effector states.
    X1_io, X1_old, and X1 share a head-camera schema and may be combined.
    Convert X1L separately to store head and both wrist RGB-D cameras with
    static CameraInfo intrinsics and dynamic extrinsics relative to base_link.

    Args:
        input_path: A source MCAP, a recursively searched directory, or a
            sequence of either. Inputs are read-only and never rewritten.
        output_path: Local destination directory for the RODataset.
        urdf_path: Optional override for the URDF stored with each episode.
        robot_type: Auto-detect per file ("auto"), or require one of the
            registered robot profiles.
        task_name: Stable task identifier.
        instruction: Natural-language instruction used for training.
        recover_truncated: Keep complete top-level MCAP records and ignore the
            damaged suffix when the file is not normally closed.
        force_overwrite: Allow ``DatasetPackaging`` to replace the destination.

    Returns:
        The JSON-compatible conversion report also written to the output.

    Raises:
        ValueError: If source topics, payloads, images, joints, calibration,
            extrinsics, recovery, or synchronization violate the hc_tj
            contract.
        FileExistsError: If the destination exists without force overwrite.
    """
    source_paths = _resolve_input_paths(input_path)
    destination = Path(output_path).expanduser().resolve()
    if robot_type != "auto" and robot_type not in profiles.ROBOT_PROFILES:
        raise ValueError(
            f"Unknown robot_type {robot_type!r}; expected auto or "
            f"{tuple(profiles.ROBOT_PROFILES)}"
        )
    robot_path = (
        Path(urdf_path).expanduser().resolve()
        if urdf_path is not None
        else None
    )
    if not task_name.strip():
        raise ValueError("task_name must not be blank")
    if not instruction.strip():
        raise ValueError("instruction must not be blank")

    if destination.exists() and not force_overwrite:
        raise FileExistsError(
            f"The dataset path '{destination}' already exists. "
            "Use force_overwrite=True to replace it."
        )
    # 文件扫描、截断恢复与 Profile 预检
    sources = _preflight_sources(source_paths, robot_type, recover_truncated)
    first = sources[source_paths[0]]
    urdf_contents = {
        profile: (robot_path or profile.urdf).read_text(encoding="utf-8")
        for profile in set(sources.values())
    }
    episodes = _HcTjEpisodeCollection(
        sources=sources,
        urdf_contents=urdf_contents,
        task_name=task_name.strip(),
        instruction=instruction.strip(),
        recover_truncated=recover_truncated,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.staging-", dir=destination.parent
    ) as temporary_parent:
        staging = Path(temporary_parent) / "dataset"
        DatasetPackaging(features=_dataset_features(first)).packaging(
            episodes=episodes,
            dataset_path=staging,
            fail_fast=True,
        )

        episode_reports = episodes.reports
        report: dict[str, Any] = {
            "episode_count": len(episode_reports),
            "total_frames": sum(
                episode_report["frames"]["output_frames"]
                for episode_report in episode_reports
            ),
            "episodes": episode_reports,
        }
        if len(episode_reports) == 1:
            # Preserve the original single-file report contract.
            report.update(episode_reports[0])

        report_path = staging / "conversion_report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        backup = Path(temporary_parent) / "previous_dataset"
        if destination.exists():
            destination.rename(backup)
        try:
            staging.rename(destination)
        except Exception:
            if backup.exists():
                backup.rename(destination)
            raise
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert profiled ROS 2 MCAPs to a HoloBrain RODataset."
    )
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        dest="input_path",
        help=(
            "One or more MCAP files or directories "
            "(directories are recursive)."
        ),
    )
    parser.add_argument("--output", required=True, dest="output_path")
    parser.add_argument(
        "--urdf", dest="urdf_path", help="Override the profile URDF."
    )
    parser.add_argument(
        "--robot-type",
        choices=("auto", *profiles.ROBOT_PROFILES),
        default="auto",
    )
    parser.add_argument("--task-name", default="hc_tj")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--recover-truncated", action="store_true")
    parser.add_argument("--force-overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hc_tj conversion command-line interface."""
    args = _build_parser().parse_args(argv)
    report = convert_hc_tj_mcap(**vars(args))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
