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

"""Check the ROS client with one Arrow sample and a local fake server."""

from __future__ import annotations
import argparse
import json
import math
import sys
import threading
import time
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from projects.holobrain.configs.hc_tj_mcap_profiles import (  # noqa: E402
    X1_OLD,
    RobotProfile,
)
from projects.holobrain.scripts.hc_tj_async_client import (  # noqa: E402
    DEFAULT_JOINT_POSITIONS,
    HcTjAsyncClientConfig,
    _ros_node_class,
)
from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    ACTION_HZ,
    CONTROL_JOINT_NAMES,
    HAND_BINARY_JOINT_NAME,
    HC_TJ_JOINT_NAMES,
    LEFT_HAND_JOINT_NAMES,
    RIGHT_HAND_JOINT_NAMES,
)

__all__ = ["main", "run_replay"]

DEFAULT_DATASET_PATH = (
    REPOSITORY_ROOT
    / "projects/holobrain/data/arrow_dataset/261118_grasp_chipsnack_newpos"
)
TOPIC_PREFIX = "/holobrain_hc_tj_replay"


def _replay_robot_profile(prefix: str) -> RobotProfile:
    """Bind replay's JSON camera streams and commands to isolated topics."""
    camera = replace(
        X1_OLD.cameras[0],
        color=f"{prefix}/color",
        depth=f"{prefix}/depth",
        calibration=f"{prefix}/calibration",
        extrinsics=f"{prefix}/extrinsics",
    )
    return replace(
        X1_OLD,
        cameras=(camera,),
        joint_state=f"{prefix}/joint_states",
        joint_command=f"{prefix}/joint_cmd",
        right_hand=f"{prefix}/right_hand",
        left_hand=f"{prefix}/left_hand",
    )


def _replay_topic_summary(profile: RobotProfile) -> dict[str, str]:
    """Serialize resolved endpoints in the replay tools' JSON log format."""
    camera = profile.cameras[0]
    return {
        "color_topic": camera.color,
        "depth_topic": camera.depth,
        "calibration_topic": camera.calibration,
        "extrinsics_topic": camera.extrinsics,
        "joint_state_topic": profile.joint_state,
        "joint_command_topic": profile.joint_command,
        "right_hand_topic": profile.right_hand,
        "left_hand_topic": profile.left_hand,
    }


def _fake_server(port: int):
    from flask import Flask, jsonify, request
    from werkzeug.serving import make_server

    app = Flask(__name__)

    @app.post("/holobrain/hc_tj_async/v1")
    def infer():
        state = np.load(BytesIO(request.files["current_state"].read()))
        actions = np.repeat(state[None].astype(np.float32), 64, axis=0)
        # Small arm motion proves 30 -> 100 Hz interpolation and rate limiting.
        actions[:, 0] += np.linspace(0, 0.05, 64, dtype=np.float32)
        actions[:, 7] = 1.0
        actions[:, 15] = 0.0
        return jsonify(
            actions=actions.tolist(),
            joint_names=list(HC_TJ_JOINT_NAMES),
            action_hz=ACTION_HZ,
            action_horizon=64,
            inference_ms=1.0,
        )

    server = make_server("127.0.0.1", port, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _extrinsics_json(zhi_to_eye_mat: np.ndarray) -> str:
    eye_to_zhi_mat = np.linalg.inv(zhi_to_eye_mat)
    rotation = eye_to_zhi_mat[:3, :3]
    trace = float(np.trace(rotation))
    w = np.sqrt(max(0.0, 1.0 + trace)) / 2
    if w < 1e-8:
        raise ValueError("replay transform needs a non-degenerate quaternion")
    xyz = np.asarray(
        [
            (rotation[2, 1] - rotation[1, 2]) / (4 * w),
            (rotation[0, 2] - rotation[2, 0]) / (4 * w),
            (rotation[1, 0] - rotation[0, 1]) / (4 * w),
        ]
    )
    return json.dumps(
        {
            "schema": "hc_robot_camera_extrinsics/v1",
            "common_frame": "zhi_Link",
            "transforms": [
                {
                    "parent_frame": "zhi_Link",
                    "child_frame": "camera_head",
                    "translation_m": eye_to_zhi_mat[:3, 3].tolist(),
                    "rotation_xyzw": [*xyz.tolist(), w],
                }
            ],
        }
    )


def run_replay(dataset_path: Path, port: int) -> None:
    """Verify legacy ROS control on isolated topics with a fake HTTP server.

    Args:
        dataset_path (Path): Arrow dataset providing RGB-D and instruction.
        port (int): Loopback port on which to start the fake server.
    """
    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, JointState
    from std_msgs.msg import String

    from robo_orchard_lab.dataset.hc_tj import HcTjRODataset

    dataset = HcTjRODataset(
        paths=[str(dataset_path)], hist_steps=1, pred_steps=64, transforms=None
    )
    sample = dataset[0]
    server, server_thread = _fake_server(port)
    rclpy.init()
    observer = Node("holobrain_hc_tj_replay_driver")
    reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    hand_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    latched = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    profile = _replay_robot_profile(TOPIC_PREFIX)
    camera = profile.cameras[0]
    config = HcTjAsyncClientConfig(
        server_url=f"http://127.0.0.1:{port}/holobrain/hc_tj_async/v1",
        instruction=sample["text"],
        urdf_path=profile.urdf,
        depth_units_per_meter=1000,
        enable_control=True,
        robot_profile=profile,
    )
    client = _ros_node_class()(config)
    color_pub = observer.create_publisher(
        CompressedImage, camera.color, reliable
    )
    depth_pub = observer.create_publisher(
        CompressedImage, camera.depth, reliable
    )
    joints_pub = observer.create_publisher(
        JointState, profile.joint_state, reliable
    )
    calibration_pub = observer.create_publisher(
        String, camera.calibration, latched
    )
    extrinsics_pub = observer.create_publisher(
        String, camera.extrinsics, latched
    )
    received: dict[str, list] = {"joint": [], "right": [], "left": []}
    observer.create_subscription(
        JointState,
        profile.joint_command,
        lambda message: received["joint"].append((time.monotonic(), message)),
        reliable,
    )
    observer.create_subscription(
        JointState,
        profile.right_hand,
        lambda message: received["right"].append(message),
        hand_qos,
    )
    observer.create_subscription(
        JointState,
        profile.left_hand,
        lambda message: received["left"].append(message),
        hand_qos,
    )
    # Inference already uses a worker. Serial ROS callbacks avoid adding
    # thread scheduling overhead to the control-rate measurement.
    executor = SingleThreadedExecutor()
    executor.add_node(observer)
    executor.add_node(client)
    executor_thread = threading.Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    try:
        color_ok, color_data = cv2.imencode(".jpg", sample["imgs"][0])
        depth_ok, depth_data = cv2.imencode(
            ".png", np.rint(sample["depths"][0] * 1000).astype(np.uint16)
        )
        if not color_ok or not depth_ok:
            raise RuntimeError("failed to encode replay images")
        color = CompressedImage()
        color.format = "jpeg"
        color.data = color_data.tobytes()
        depth = CompressedImage()
        depth.format = "16UC1; png"
        depth.data = depth_data.tobytes()
        intrinsic = sample["intrinsic"][0]
        height, width = sample["imgs"][0].shape[:2]
        calibration = String()
        calibration.data = json.dumps(
            {
                "schema": "hc_camera_calibration/v1",
                "camera": "eye",
                "resolution": {
                    "color": {"width": width, "height": height},
                    "depth": {"width": width, "height": height},
                },
                "rgb": {
                    "fx": float(intrinsic[0, 0]),
                    "fy": float(intrinsic[1, 1]),
                    "cx": float(intrinsic[0, 2]),
                    "cy": float(intrinsic[1, 2]),
                },
            }
        )
        extrinsics = String()
        extrinsics.data = _extrinsics_json(sample["T_world2cam"][0])
        calibration_pub.publish(calibration)
        extrinsics_pub.publish(extrinsics)

        waist_feedback = [0.1, 0.2, 0.3]
        waist_start = len(CONTROL_JOINT_NAMES) - len(waist_feedback)
        joint_commands = received["joint"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and client.fault is None:
            if (
                len(joint_commands) >= 81
                and received["right"]
                and received["left"]
            ):
                break
            now = observer.get_clock().now().to_msg()
            state = JointState()
            state.header.stamp = now
            state.name = list(CONTROL_JOINT_NAMES)
            state.position = list(DEFAULT_JOINT_POSITIONS)
            # Start at home so the legacy reset completes with its first
            # command. Give inference a distinct measured waist to hold.
            if joint_commands:
                state.position = [
                    *DEFAULT_JOINT_POSITIONS[:waist_start],
                    *waist_feedback,
                ]
                color.header.stamp = now
                depth.header.stamp = now
                color_pub.publish(color)
                depth_pub.publish(depth)
            joints_pub.publish(state)
            time.sleep(1 / 30)

        if client.fault is not None:
            raise AssertionError(f"client fault during replay: {client.fault}")
        action_commands = joint_commands[1:]  # Skip the startup reset.
        if len(action_commands) < 50:
            raise AssertionError(
                "expected >=50 joint commands after reset, "
                f"got {len(action_commands)}"
            )
        expected_names = (*CONTROL_JOINT_NAMES, "R_ban", "L_ban")
        for _, command in action_commands:
            if tuple(command.name) != expected_names or len(
                command.position
            ) != len(expected_names):
                raise AssertionError(
                    "unexpected joint command order or length: "
                    f"{list(command.name)}, "
                    f"{len(command.position)} positions"
                )
            actual_waist = command.position[
                waist_start : len(CONTROL_JOINT_NAMES)
            ]
            if not np.allclose(actual_waist, waist_feedback):
                raise AssertionError(
                    f"waist hold expected {waist_feedback}, "
                    f"got {list(actual_waist)}"
                )
        for side, names, gripper, closed in (
            ("right", RIGHT_HAND_JOINT_NAMES, "R_ban", 1.0),
            ("left", LEFT_HAND_JOINT_NAMES, "L_ban", 0.0),
        ):
            raise AssertionError("17-axis command order or waist hold failed")
        for side, finger_names in (
            ("right", RIGHT_HAND_JOINT_NAMES),
            ("left", LEFT_HAND_JOINT_NAMES),
        ):
            hand = received[side][-1]
            if (
                tuple(hand.name) != (*finger_names, HAND_BINARY_JOINT_NAME)
                or len(hand.position) != len(hand.name)
                or hand.position[-1] not in (0.0, 1.0)
            ):
                raise AssertionError(
                    f"invalid {side} finger targets or gripper_bin"
                )
        times = np.asarray([item[0] for item in received["joint"][-50:]])
        measured_hz = 49 / (times[-1] - times[0])
        if not 85 <= measured_hz <= 115:
            raise AssertionError(
                f"control rate is {measured_hz:.1f} Hz, expected 100 Hz"
            )

        bad_state = JointState()
        bad_state.header.stamp = observer.get_clock().now().to_msg()
        bad_state.name = list(CONTROL_JOINT_NAMES)
        bad_state.position = [math.nan] * len(CONTROL_JOINT_NAMES)
        joints_pub.publish(bad_state)
        time.sleep(0.2)
        if client.fault != "joint feedback must be finite with shape [17]":
            raise AssertionError(
                "invalid feedback did not latch the expected fault: "
                f"{client.fault}"
            )
        count_after_fault = len(received["joint"])
        time.sleep(0.2)
        if len(received["joint"]) != count_after_fault:
            raise AssertionError(
                "latched fault did not stop command publication"
            )
        print(
            json.dumps(
                {
                    "joint_commands": len(received["joint"]),
                    "measured_control_hz": measured_hz,
                    "waist_hold": True,
                    "complete_hand_maps": True,
                    "fault_stop": True,
                    "topics": _replay_topic_summary(profile),
                },
                indent=2,
            )
        )
    finally:
        executor.shutdown()
        executor_thread.join(timeout=2)
        client.destroy_node()
        observer.destroy_node()
        rclpy.shutdown()
        server.shutdown()
        server_thread.join(timeout=2)


def main() -> None:
    """Run the replay command-line tool."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path", type=Path, default=DEFAULT_DATASET_PATH
    )
    parser.add_argument(
        "--port", type=int, default=28765, help="local fake server port"
    )
    args = parser.parse_args()
    run_replay(args.dataset_path, args.port)


if __name__ == "__main__":
    main()
