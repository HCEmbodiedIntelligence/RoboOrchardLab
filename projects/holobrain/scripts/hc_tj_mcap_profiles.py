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

"""Robot and camera topic profiles for HoloBrain recording and control."""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .hc_tj_async_core import (  # noqa: TID252
        HAND_BINARY_JOINT_NAME,
        parse_transform_stamped_extrinsics,
    )
else:
    from hc_tj_async_core import (
        HAND_BINARY_JOINT_NAME,
        parse_transform_stamped_extrinsics,
    )

__all__ = [
    "CameraProfile",
    "LIVE_ROBOT_PROFILES",
    "RobotProfile",
    "ROBOT_PROFILES",
    "X1_REAL",
    "resolve_profile",
]

CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
TRANSFORM_STAMPED = "geometry_msgs/msg/TransformStamped"

ARM_JOINT_NAMES = tuple(
    f"Joint{i}_{side}" for side in ("R", "L") for i in range(1, 8)
)
HOLOBRAIN_JOINT_NAMES = (
    *ARM_JOINT_NAMES[:7],
    "R_ban",
    *ARM_JOINT_NAMES[7:],
    "L_ban",
)
_X1_WAIST_JOINTS = ("leg_1", "leg_2", "zhi")
_X1_SOURCE_ORDER = ARM_JOINT_NAMES + _X1_WAIST_JOINTS
_HEAD_CAMERA_INFO = "/observation/cameras/head/camera_info"
_ASSETS = Path(__file__).resolve().parents[3] / "hc_assets"


@dataclass(frozen=True, slots=True)
class CameraProfile:
    """Map one aligned RGB-D camera to its columns and recorded TF edge.

    The calibration JSON identifies the sensor by frame_id. The extrinsics
    JSON identifies its mechanical frame by pose_child. A finite calibration
    tolerance selects per-image samples. None requires episode-wide constants.
    json_fallback describes independently upgraded intrinsic and pose streams.
    When both intrinsic topics exist the primary one takes precedence.
    stamped_pose maps a ROS transform and optional measured waist positions
    to a 4x4 matrix from camera coordinates to the robot reference frame.
    """

    column: str
    frame_id: str
    pose_child: str
    color: str
    depth: str
    calibration: str
    extrinsics: str
    calibration_tolerance_ns: int | None = None
    stored_topics: tuple[str, str] | None = None
    calibration_type: str = "std_msgs/msg/String"
    stamped_pose: (
        Callable[[Any, tuple[float, ...] | None], np.ndarray] | None
    ) = None
    json_fallback: CameraProfile | None = None

    @property
    def extrinsics_type(self) -> str:
        """Return the recorded ROS type for the configured pose decoder."""
        return (
            TRANSFORM_STAMPED if self.stamped_pose else "std_msgs/msg/String"
        )

    @property
    def columns(self) -> tuple[str, str]:
        """RGB and aligned depth columns in dataset order."""
        return self.column, f"{self.column}_depth"

    @property
    def output_topics(self) -> tuple[str, str]:
        """Preserve historical camera metadata for datasets made from X1."""
        return self.stored_topics or (self.color, self.depth)


@dataclass(frozen=True, slots=True)
class RobotProfile:
    """Declare a robot topic layout. The first camera anchors frame time.

    State/action orders enforce exact legacy layouts when given. Otherwise
    select the fourteen arm joints by name. Hand topic names are ordered
    right, left to match the two binary channels of the output. A binary hand
    joint can supply the output when the side-specific joint is absent.
    waist_joints are the measured FK inputs for poses recorded in waist_parent.
    auxiliary_topics may coexist with the required streams and are not read.
    Hand feedback and robot info are live-only subscriptions.
    """

    name: str
    robot_name: str
    urdf: Path
    reference_frame: str
    cameras: tuple[CameraProfile, ...]
    joint_state: str
    joint_command: str
    right_hand: str
    left_hand: str
    state_order: tuple[str, ...] | None
    command_order: tuple[str, ...] | None = None
    legacy_io_cdr: bool = False
    singleton_hands: bool = False
    right_hand_joint: str = "R_ban"
    left_hand_joint: str = "L_ban"
    binary_hand_joint: str | None = None
    continuous_hand_joint: str | None = None
    waist_joints: tuple[str, ...] = ()
    waist_parent: str | None = None
    auxiliary_topics: tuple[str, ...] = ()
    hand_state: str = "/observation/hands/joint_states"
    robot_info: str = "/status/robot/info"

    @property
    def command_topics(self) -> tuple[str, str, str]:
        """Return command topics in body, right hand, left hand order."""
        return self.joint_command, self.right_hand, self.left_hand

    @property
    def topic_types(self) -> dict[str, str]:
        """Return required source topics and ROS types for preflight."""
        topics = dict.fromkeys(
            (self.joint_state, *self.command_topics),
            "sensor_msgs/msg/JointState",
        )
        for camera in self.cameras:
            topics.update(
                dict.fromkeys(
                    (camera.color, camera.depth),
                    "sensor_msgs/msg/CompressedImage",
                )
            )
            topics[camera.calibration] = camera.calibration_type
            topics[camera.extrinsics] = camera.extrinsics_type
        return topics


def _observation_camera(column: str, *, dynamic: bool) -> CameraProfile:
    prefix = f"/observation/cameras/{column}"
    return CameraProfile(
        column=column,
        frame_id="eye" if column == "head" else column,
        pose_child=f"camera_{column}",
        color=f"{prefix}/color/compressed",
        depth=f"{prefix}/depth/compressed",
        calibration=f"{prefix}/calibration",
        extrinsics=f"{prefix}/extrinsics",
        calibration_tolerance_ns=20_000_000 if dynamic else None,
    )


_IO_HEAD = CameraProfile(
    column="head",
    frame_id="eye",
    pose_child="camera_head",
    color="/io_teleop/camera_head/color",
    depth="/io_teleop/camera_head/depth",
    calibration="/io_teleop/camera_head/calibration",
    extrinsics="/io_teleop/camera_head/extrinsics",
)

X1_OLD = RobotProfile(
    name="X1_old",
    robot_name="hc_tj",
    urdf=_ASSETS / "hc_tj_description/urdf/hc_tj_robot.urdf",
    reference_frame="zhi_Link",
    cameras=(
        replace(
            _observation_camera("head", dynamic=False),
            stored_topics=_IO_HEAD.output_topics,
        ),
    ),
    joint_state="/observation/joint_states",
    joint_command="/action/joint_states",
    right_hand="/action/right_hand/joint_states",
    left_hand="/action/left_hand/joint_states",
    state_order=_X1_SOURCE_ORDER,
    binary_hand_joint=HAND_BINARY_JOINT_NAME,
    # Earlier recordings can include a continuous gripper field.
    continuous_hand_joint="gripper",
)
X1_IO = replace(
    X1_OLD,
    name="X1_io",
    cameras=(_IO_HEAD,),
    joint_state="io_teleop/joint_states",
    joint_command="io_teleop/joint_cmd",
    right_hand="/io_teleop/joint_cmd_finger_right",
    left_hand="/io_teleop/joint_cmd_finger_left",
    command_order=_X1_SOURCE_ORDER,
    singleton_hands=True,
    binary_hand_joint=None,
    continuous_hand_joint=None,
    legacy_io_cdr=True,
)
X1L = replace(
    X1_OLD,
    name="X1L",
    robot_name="X1L",
    urdf=_ASSETS / "X1L.SLDASM/urdf/X1L.SLDASM.urdf",
    reference_frame="QG_Link",
    auxiliary_topics=(_HEAD_CAMERA_INFO,),
    cameras=tuple(
        _observation_camera(column, dynamic=True)
        for column in ("head", "left_wrist", "right_wrist")
    ),
    state_order=None,
    binary_hand_joint=None,
    continuous_hand_joint=None,
)


def _x1_camera_to_robot(
    message: Any, waist_positions: tuple[float, ...] | None
) -> np.ndarray:
    """Map head camera coordinates into zhi_Link using the measured waist."""
    return np.linalg.inv(
        parse_transform_stamped_extrinsics(
            message, waist_positions=waist_positions
        )
    )


_OLD_HEAD = X1_OLD.cameras[0]
_X1_HEAD = replace(
    _OLD_HEAD,
    calibration=_HEAD_CAMERA_INFO,
    calibration_type=CAMERA_INFO,
    stamped_pose=_x1_camera_to_robot,
    json_fallback=_OLD_HEAD,
)
X1 = replace(
    X1_OLD,
    name="X1",
    cameras=(_X1_HEAD,),
    waist_joints=_X1_WAIST_JOINTS,
    waist_parent="base_link",
)
ROBOT_PROFILES = {p.name: p for p in (X1_IO, X1_OLD, X1, X1L)}

X1_REAL = replace(
    X1,
    name="X1_REAL",
    joint_command="/hc_teleop/joint_cmd",
    right_hand="/hc_teleop/joint_cmd_finger_right",
    left_hand="/hc_teleop/joint_cmd_finger_left",
)
LIVE_ROBOT_PROFILES = {X1_REAL.name: X1_REAL}


def resolve_profile(
    topic_types: dict[str, set[str]], robot_type: str
) -> RobotProfile:
    """Select a recording layout by topic names and normalized ROS types.

    Auto prefers the smallest compatible layout and the native camera format
    over a fallback. An explicit profile still requires compatible channels.
    Missing streams and invalid types are diagnosed by converter preflight.
    """
    known = set().union(*(p.topic_types for p in ROBOT_PROFILES.values()))
    recognized = known.intersection(topic_types)
    for profile in ROBOT_PROFILES.values():
        # An incomplete wrist namespace must trigger multi-camera validation.
        for camera in profile.cameras[1:]:
            prefix = camera.calibration.rsplit("/", 1)[0] + "/"
            if any(topic.startswith(prefix) for topic in topic_types):
                recognized.add(camera.calibration)
    if not recognized:
        raise ValueError(
            "No recognized robot topics; required MCAP topics are missing"
        )

    candidates = []
    for profile in ROBOT_PROFILES.values():
        if robot_type not in ("auto", profile.name):
            continue
        cameras = []
        ignored = set(profile.auxiliary_topics)
        fallbacks = 0
        for camera in profile.cameras:
            if old := camera.json_fallback:
                if camera.calibration in topic_types:
                    ignored.add(old.calibration)
                elif old.calibration in topic_types:
                    camera = replace(
                        camera,
                        calibration=old.calibration,
                        calibration_type=old.calibration_type,
                    )
                    fallbacks += 1
                if topic_types.get(camera.extrinsics) == {old.extrinsics_type}:
                    camera = replace(camera, stamped_pose=old.stamped_pose)
                    fallbacks += 1
            cameras.append(camera)
        bound = replace(profile, cameras=tuple(cameras))
        expected = bound.topic_types
        if recognized - ignored <= expected.keys():
            wrong_types = sum(
                topic_types[t] != {kind}
                for t, kind in expected.items()
                if t in topic_types
            )
            candidates.append(((wrong_types, len(expected), fallbacks), bound))
    if not candidates:
        if robot_type != "auto":
            raise ValueError(
                f"Topics conflict with requested {robot_type}: "
                f"{sorted(recognized)}"
            )
        raise ValueError(f"Mixed MCAP topic layouts: {sorted(recognized)}")
    return min(candidates, key=lambda item: item[0])[1]
