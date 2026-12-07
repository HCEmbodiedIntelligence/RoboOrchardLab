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

"""Recording and camera contracts for the HoloBrain MCAP converter."""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ["CameraProfile", "RobotProfile", "ROBOT_PROFILES"]

ARM_JOINT_NAMES = tuple(
    f"Joint{i}_{side}" for side in ("R", "L") for i in range(1, 8)
)
HOLOBRAIN_JOINT_NAMES = (
    *ARM_JOINT_NAMES[:7],
    "R_ban",
    *ARM_JOINT_NAMES[7:],
    "L_ban",
)
_X1_SOURCE_ORDER = ARM_JOINT_NAMES + ("leg_1", "leg_2", "zhi")
_ASSETS = Path(__file__).resolve().parents[3] / "hc_assets"


@dataclass(frozen=True, slots=True)
class CameraProfile:
    """Map one aligned RGB-D camera to its columns and recorded TF edge.

    The calibration JSON identifies the sensor by frame_id. The extrinsics
    JSON identifies its mechanical frame by pose_child. A finite calibration
    tolerance selects per-image samples. None requires episode-wide constants.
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
    """Declare one recording layout. The first camera anchors frame time.

    State/action orders enforce exact legacy layouts when given. Otherwise
    select the fourteen arm joints by name. Hand topic names are ordered
    right, left to match the two binary channels of the output.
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

    @property
    def topic_types(self) -> dict[str, str]:
        """Return required source topics and ROS types for preflight."""
        topics = dict.fromkeys(
            (
                self.joint_state,
                self.joint_command,
                self.right_hand,
                self.left_hand,
            ),
            "sensor_msgs/msg/JointState",
        )
        for camera in self.cameras:
            topics.update(
                dict.fromkeys(
                    (camera.color, camera.depth),
                    "sensor_msgs/msg/CompressedImage",
                )
            )
            topics.update(
                dict.fromkeys(
                    (camera.calibration, camera.extrinsics),
                    "std_msgs/msg/String",
                )
            )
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

X1 = RobotProfile(
    name="X1",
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
)
X1_IO = replace(
    X1,
    name="X1_io",
    cameras=(_IO_HEAD,),
    joint_state="io_teleop/joint_states",
    joint_command="io_teleop/joint_cmd",
    right_hand="/io_teleop/joint_cmd_finger_right",
    left_hand="/io_teleop/joint_cmd_finger_left",
    command_order=_X1_SOURCE_ORDER,
    singleton_hands=True,
    legacy_io_cdr=True,
)
X1L = replace(
    X1,
    name="X1L",
    robot_name="X1L",
    urdf=_ASSETS / "X1L.SLDASM/urdf/X1L.SLDASM.urdf",
    reference_frame="QG_Link",
    cameras=tuple(
        _observation_camera(column, dynamic=True)
        for column in ("head", "left_wrist", "right_wrist")
    ),
    state_order=None,
)
ROBOT_PROFILES = {profile.name: profile for profile in (X1_IO, X1, X1L)}
