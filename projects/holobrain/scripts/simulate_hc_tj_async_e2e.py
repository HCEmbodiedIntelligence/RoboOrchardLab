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

"""Run the real HC-TJ async client against a dataset-driven simulated robot.

The dataset is a name registered in ``config_hc_tj_ro_dataset`` /
``config_hc_tj_task_progress_dataset``. Robot data (URDF, control joints,
default posture, hand command format, camera frames) comes from the dataset's
``hc_tj_mcap_profiles`` profile.

Dataset RGB-D, calibration, and the simulated joint feedback are published on
isolated ROS topics to the real ``hc_tj_async_client`` node, which queries an
externally started ``inference_server.py``. Its commands are applied
instantly to an in-memory robot and fed back in the next observation. Each
executed action advances the published image ``--frames-per-action`` dataset
frames; after every ten executed actions the next request waits until the
matching frame is published. The GUI shows the commanded URDF next to the
published RGB-D (or the latest Grad-CAM overlay).

Example:

.. code-block:: bash

   # Inference server
   python projects/holobrain/scripts/inference_server.py \\
     --model_dir /path/to/export/model \\
     --inference_prefix hc_tj

   # Simulated robot + real client (needs a sourced ROS 2 environment)
   python projects/holobrain/scripts/simulate_hc_tj_async_e2e.py hc_tj \\
     --server-host 127.0.0.1 --port 2000 --state-timeout-s 5.0

   # Grad-CAM of joint 0, step 0 on each request's image
   python projects/holobrain/scripts/simulate_hc_tj_async_e2e.py hc_tj \\
     --grad-cam --grad-cam-joint 0 --grad-cam-step 0
"""

from __future__ import annotations
import argparse
import json
import math
import socket
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

# Importing hc_tj_mcap_profiles puts the repository root on sys.path.
from hc_tj_mcap_profiles import (  # noqa: E402
    ROBOT_PROFILES,
    RobotProfile,
)

from projects.holobrain.scripts.hc_tj_async_client import (  # noqa: E402
    OFFLINE_MOTION_LIMITS,
    HcTjAsyncClientConfig,
    _post_inference,
    _ros_node_class,
)
from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    hand_command,
)

__all__ = ["main"]

DEFAULT_DATASET = "hc_tj"
TOPIC_PREFIX = "/holobrain_hc_tj_e2e"
ACTIONS_PER_INFERENCE = 10
CONTROL_HZ = 20.0
PUBLISH_HZ = 30.0
DEPTH_UNITS_PER_METER = 1000
WINDOW_NAME = "HC-TJ async RGB-D"
SIMULATION_MOTION_LIMITS = replace(
    OFFLINE_MOTION_LIMITS, first_point_jump_rad=1.0
)


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Dataset paths plus the robot profile and joints from the config."""

    name: str
    paths: list[str]
    profile: RobotProfile
    joint_names: tuple[str, ...]


def main() -> None:
    """Resolve the dataset name and run the end-to-end simulation."""
    args = _parse_args()
    Simulation(_resolve_dataset(args.dataset), args).run()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=DEFAULT_DATASET,
        help=f"Registered hc_tj dataset name (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="First dataset sample across all paths (default: 0).",
    )
    parser.add_argument(
        "--instruction", help="Override the dataset instruction text."
    )
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-name", default="holobrain")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--server-wait-timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--state-timeout-s",
        type=float,
        default=2.0,
        help="Simulated ROS feedback staleness limit (default: 2.0 s).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run headless for --duration-s seconds.",
    )
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument(
        "--frames-per-action",
        type=float,
        default=1.0,
        help="Dataset frames the image advances per executed action; "
        "fractions accumulate, 0 freezes the image (default: 1.0).",
    )
    parser.add_argument(
        "--grad-cam",
        action="store_true",
        help="Overlay Grad-CAM on the RGB of the latest completed request.",
    )
    parser.add_argument("--grad-cam-joint", type=int, choices=range(16))
    parser.add_argument("--grad-cam-step", type=int, choices=range(64))
    args = parser.parse_args()
    if not args.grad_cam and (
        args.grad_cam_joint is not None or args.grad_cam_step is not None
    ):
        parser.error("--grad-cam-joint/step require --grad-cam")
    if args.sample_index < 0:
        parser.error("--sample-index must be non-negative")
    if not 0 <= args.frames_per_action < math.inf:
        parser.error("--frames-per-action must be finite and non-negative")
    if (
        min(args.server_wait_timeout_s, args.state_timeout_s, args.duration_s)
        <= 0
    ):
        parser.error("timeouts and duration must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    return args


def _resolve_dataset(name: str) -> DatasetSpec:
    """Resolve a registered config name into paths, profile, and joints.

    The simulator drives one head camera from a default posture, so only
    X1-family entries are supported.
    """
    # Config modules need torch/pytorch_kinematics, so import them lazily.
    import config_hc_tj_ro_dataset as ro_config

    registry = ro_config.hc_tj_dataset_registry()
    if name not in registry:
        raise ValueError(
            f"Unknown dataset {name!r}; available: {sorted(registry)}"
        )
    entry = registry[name]
    profile = ROBOT_PROFILES[entry["robot_type"]]
    if profile.default_joint_positions is None or len(profile.cameras) != 1:
        raise ValueError(
            f"profile {profile.name} is not simulated: the simulator needs "
            "one head camera and default_joint_positions (X1 family)"
        )
    paths = ro_config._expand_ro_data_paths(entry["data_paths"])
    if not paths:
        raise FileNotFoundError(f"No RODataset under {entry['data_paths']}")
    return DatasetSpec(name, paths, profile, tuple(entry["joint_names"]))


def _simulation_profile(profile: RobotProfile) -> RobotProfile:
    """Move the profile's topics under TOPIC_PREFIX with JSON calibration.

    The simulator publishes ``hc_camera_calibration/v1`` and
    ``hc_robot_camera_extrinsics/v1`` strings, so a camera with a JSON
    fallback uses that fallback layout.
    """
    camera = profile.cameras[0]
    camera = replace(
        camera.json_fallback or camera,
        color=f"{TOPIC_PREFIX}/color",
        depth=f"{TOPIC_PREFIX}/depth",
        calibration=f"{TOPIC_PREFIX}/calibration",
        extrinsics=f"{TOPIC_PREFIX}/extrinsics",
    )
    return replace(
        profile,
        cameras=(camera,),
        joint_state=f"{TOPIC_PREFIX}/joint_states",
        joint_command=f"{TOPIC_PREFIX}/joint_cmd",
        right_hand=f"{TOPIC_PREFIX}/right_hand",
        left_hand=f"{TOPIC_PREFIX}/left_hand",
    )


class SimulatedRobot:
    """Instantly apply client commands and report them as joint feedback."""

    def __init__(self, profile: RobotProfile) -> None:
        self.profile = profile
        self._positions = np.asarray(
            profile.default_joint_positions, dtype=np.float64
        )
        self._closures = {"right": 0.0, "left": 0.0}
        self._counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    def apply_joint_command(self, message: Any) -> None:
        """Take a body command in the profile's ``control_joints`` order."""
        positions = np.asarray(message.position, dtype=np.float64)
        if tuple(message.name) != self.profile.control_joints:
            raise ValueError("joint command does not use profile joint order")
        if positions.shape != self._positions.shape or not np.all(
            np.isfinite(positions)
        ):
            raise ValueError("joint command has a bad shape or values")
        with self._lock:
            self._positions = positions
            self._counts["joint"] += 1

    def apply_hand_command(self, side: str, message: Any) -> None:
        """Recover the closure from a profile-encoded hand command.

        The payload (fingers or gripper, then ``gripper_bin``) is projected
        onto the segment between the profile's open and closed commands.
        """
        names, opened = self.profile.build_hand_command(side, 0.0)
        _, closed = self.profile.build_hand_command(side, 1.0)
        positions = np.asarray(message.position, dtype=np.float64)
        if (
            tuple(message.name) != names
            or positions.shape != opened.shape
            or not np.all(np.isfinite(positions))
            or positions[-1] not in (0.0, 1.0)
        ):
            raise ValueError(f"invalid {side} hand command")
        delta = (closed - opened)[:-1]
        offset = (positions - opened)[:-1]
        closure = float(np.clip(offset @ delta / (delta @ delta), 0, 1))
        with self._lock:
            self._closures[side] = closure
            self._counts[side] += 1

    def feedback(self) -> np.ndarray:
        with self._lock:
            return self._positions.copy()

    def snapshot(self) -> tuple[np.ndarray, dict[str, float]]:
        """Return body positions and hand closures."""
        with self._lock:
            return self._positions.copy(), dict(self._closures)

    def executed_actions(self) -> int:
        """Count actions whose right and left hand commands both arrived."""
        with self._lock:
            return min(self._counts["right"], self._counts["left"])

    def summary(self) -> dict[str, int]:
        with self._lock:
            return {
                "joint_commands": self._counts["joint"],
                "right_hand_commands": self._counts["right"],
                "left_hand_commands": self._counts["left"],
            }


def _urdf_config(
    robot: Any,
    profile: RobotProfile,
    positions: np.ndarray,
    closures: dict[str, float],
) -> dict[str, float]:
    """Map body positions and closures to a URDF joint configuration.

    A ``*_ban`` URDF joint moves from its upper (open) to lower (closed)
    limit; OmniHand URDFs use ``hand_command`` finger poses.
    """
    actuated = set(robot.actuated_joint_names)
    config = dict(zip(profile.control_joints, positions.tolist(), strict=True))
    for side, joint in (
        ("right", profile.right_hand_joint),
        ("left", profile.left_hand_joint),
    ):
        closure = closures[side]
        if joint in actuated:
            limit = robot.joint_map[joint].limit
            config[joint] = limit.upper - closure * (limit.upper - limit.lower)
        else:
            names, values = hand_command(side, closure)
            pairs = zip(names, values.tolist(), strict=True)
            config.update({n: v for n, v in pairs if n in actuated})
    return config


def _rgb_depth_preview(
    color: np.ndarray | None, depth: np.ndarray, label: str
) -> np.ndarray:
    """Place a labeled BGR frame next to a colorized metric depth image."""
    depth = np.asarray(depth, dtype=np.float32)
    if color is None:
        color = np.zeros((*depth.shape, 3), dtype=np.uint8)
    color = np.asarray(color, dtype=np.uint8).copy()
    positive = depth[np.isfinite(depth) & (depth > 0)]
    depth_max = float(np.percentile(positive, 99)) if positive.size else 1.0
    normalized = np.nan_to_num(np.clip(depth / max(depth_max, 1e-6), 0, 1))
    depth_color = cv2.applyColorMap(
        np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    if depth_color.shape[:2] != color.shape[:2]:
        depth_color = cv2.resize(depth_color, (color.shape[1], color.shape[0]))
    for image, text, rgb in (
        (color, label, (0, 255, 0)),
        (depth_color, f"depth 0..{depth_max:.2f} m", (255, 255, 255)),
    ):
        cv2.putText(
            image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, rgb, 2
        )
    return np.concatenate((color, depth_color), axis=1)


def _grad_cam_preview(
    files: dict[str, tuple[str, bytes, str]],
    payload: dict[str, Any],
    label: str,
) -> np.ndarray:
    """Overlay a response's positive CAM on its exact submitted BGR frame."""
    explanation = payload.get("grad_cam")
    if not isinstance(explanation, dict) or "head" not in explanation:
        raise ValueError("server did not return Grad-CAM; update the server")
    heatmap = np.asarray(explanation["head"], dtype=np.float32)
    if (
        heatmap.ndim != 2
        or not heatmap.size
        or not np.isfinite(heatmap).all()
        or heatmap.min() < 0
        or heatmap.max() > 1
    ):
        raise ValueError("server returned an invalid Grad-CAM heatmap")
    color = np.load(BytesIO(files["head_color"][1]), allow_pickle=False)
    depth = np.load(BytesIO(files["head_depth"][1]), allow_pickle=False)
    resized = cv2.resize(heatmap, (color.shape[1], color.shape[0]))
    # OpenCV uses BGR. Zero attribution leaves the original pixel untouched.
    tint = np.zeros_like(color, dtype=np.float32)
    tint[..., 2] = 255
    tint[..., 1] = 255 * (1 - resized)
    alpha = 0.6 * resized[..., None]
    overlay = np.clip(color * (1 - alpha) + tint * alpha, 0, 255)
    if not heatmap.any():
        label += " (no positive response)"
    return _rgb_depth_preview(overlay.astype(np.uint8), depth, label)


def _wait_for_server(host: str, port: int, timeout_s: float) -> None:
    """Wait until the externally managed inference server accepts TCP."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(
        f"inference server {host}:{port} was unavailable for {timeout_s}s"
    )


class Simulation:
    """Feed dataset frames to the real client and simulate the robot."""

    def __init__(self, spec: DatasetSpec, args: argparse.Namespace) -> None:
        from robo_orchard_lab.dataset.hc_tj import HcTjRODataset

        self.spec = spec
        self.args = args
        self.profile = _simulation_profile(spec.profile)
        self.robot = SimulatedRobot(self.profile)
        self.dataset = HcTjRODataset(
            paths=spec.paths,
            hist_steps=1,
            pred_steps=64,
            joint_names=spec.joint_names,
        )
        if args.sample_index >= len(self.dataset):
            raise IndexError(
                f"sample index {args.sample_index} is outside "
                f"[0, {len(self.dataset)})"
            )
        self.sample = self.dataset[args.sample_index]
        self.sample_index = args.sample_index
        self.actions = 0  # executed actions reflected by the active frame
        self.published_actions = 0  # actions of the last published frame
        self.stop = threading.Event()
        self.errors: list[Exception] = []
        self.client: Any = None
        self._driver: Any = None
        self._lock = threading.Lock()
        self._preview = _rgb_depth_preview(
            None, self.sample["depths"][0], "waiting for RGB"
        )
        self._frame_count = 0
        self._grad_cam_image: np.ndarray | None = None
        self.grad_cam_count = 0

    # ----- dataset frames -> ROS messages ---------------------------------

    def _camera_messages(self) -> tuple[Any, Any]:
        """Encode the active RGB-D sample as reusable compressed images."""
        color_ok, color_data = cv2.imencode(".jpg", self.sample["imgs"][0])
        depth_raw = np.rint(self.sample["depths"][0] * DEPTH_UNITS_PER_METER)
        depth_ok, depth_data = cv2.imencode(
            ".png", depth_raw.astype(np.uint16)
        )
        if not color_ok or not depth_ok:
            raise RuntimeError("failed to encode the dataset RGB-D sample")
        color, depth = self._image_type(), self._image_type()
        color.format, color.data = "jpeg", color_data.tobytes()
        depth.format, depth.data = "16UC1; png", depth_data.tobytes()
        return color, depth

    def _publish_calibration(self) -> None:
        """Publish latched intrinsic and camera pose JSON of the sample."""
        from scipy.spatial.transform import Rotation

        camera = self.profile.cameras[0]
        reference = self.profile.reference_frame
        intrinsic = self.sample["intrinsic"][0]
        height, width = self.sample["imgs"][0].shape[:2]
        size = {"width": width, "height": height}
        calibration = {
            "schema": "hc_camera_calibration/v1",
            "camera": camera.frame_id,
            "resolution": {"color": size, "depth": size},
            "rgb": {
                "fx": float(intrinsic[0, 0]),
                "fy": float(intrinsic[1, 1]),
                "cx": float(intrinsic[0, 2]),
                "cy": float(intrinsic[1, 2]),
            },
        }
        # T_world2cam maps reference -> camera; the JSON stores its inverse.
        cam_to_ref = np.linalg.inv(self.sample["T_world2cam"][0])
        extrinsics = {
            "schema": "hc_robot_camera_extrinsics/v1",
            "common_frame": reference,
            "transforms": [
                {
                    "parent_frame": reference,
                    "child_frame": camera.pose_child,
                    "translation_m": cam_to_ref[:3, 3].tolist(),
                    "rotation_xyzw": Rotation.from_matrix(cam_to_ref[:3, :3])
                    .as_quat()
                    .tolist(),
                }
            ],
        }
        for publisher, payload in (
            (self._calibration_pub, calibration),
            (self._extrinsics_pub, extrinsics),
        ):
            message = self._string_type()
            message.data = json.dumps(payload)
            publisher.publish(message)

    def _advance_frame(self) -> None:
        """Move to ``sample_index + actions * frames_per_action``."""
        actions = self.robot.executed_actions()
        if actions <= self.actions:
            return
        offset = int(actions * self.args.frames_per_action)
        index = self.args.sample_index + offset
        if index >= len(self.dataset):
            raise IndexError(f"dataset ended before frame {index}")
        if index != self.sample_index:
            self.sample, self.sample_index = self.dataset[index], index
            self._messages = self._camera_messages()
            self._publish_calibration()
        if actions // ACTIONS_PER_INFERENCE > (
            self.actions // ACTIONS_PER_INFERENCE
        ):
            print(f"executed {actions} actions; frame {index}")
        self.actions = actions

    def _publish_loop(self) -> None:
        """Publish RGB-D and simulated joint feedback at PUBLISH_HZ."""
        try:
            while not self.stop.is_set():
                started = time.monotonic()
                self._advance_frame()
                color, depth = self._messages
                stamp = self._driver.get_clock().now().to_msg()
                joints = self._joint_state_type()
                joints.header.stamp = color.header.stamp = stamp
                depth.header.stamp = stamp
                joints.name = list(self.profile.control_joints)
                joints.position = self.robot.feedback().tolist()
                self._color_pub.publish(color)
                self._depth_pub.publish(depth)
                self._joints_pub.publish(joints)
                self.published_actions = self.actions
                self._update_preview(color.data, stamp)
                elapsed = time.monotonic() - started
                self.stop.wait(max(0.0, 1.0 / PUBLISH_HZ - elapsed))
        except Exception as error:
            if self._driver.context.ok():
                self._fail(error)
            else:  # ROS was shut down (Ctrl+C / SIGTERM); stop quietly.
                self.stop.set()

    def _fail(self, error: Exception) -> None:
        self.errors.append(error)
        self.stop.set()

    def fault(self) -> str | None:
        """Return the first simulator or client failure, if any."""
        if self.errors:
            return f"simulator failed: {self.errors[0]!r}"
        if self.client is not None and self.client.fault is not None:
            return f"HC-TJ client fault: {self.client.fault}"
        return None

    # ----- preview images --------------------------------------------------

    def _update_preview(self, jpeg: bytes, stamp: Any) -> None:
        """Show the exact RGB payload most recently published over ROS."""
        color = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self._frame_count += 1
        label = (
            f"published RGB #{self._frame_count} frame {self.sample_index} "
            f"t={stamp.sec + stamp.nanosec * 1e-9:.3f}s"
            + (" | waiting for Grad-CAM" if self.args.grad_cam else "")
        )
        preview = _rgb_depth_preview(color, self.sample["depths"][0], label)
        with self._lock:
            self._preview = preview

    def preview(self) -> np.ndarray:
        """Return the last Grad-CAM overlay, or the live RGB-D preview."""
        with self._lock:
            return (
                self._preview
                if self._grad_cam_image is None
                else self._grad_cam_image
            )

    def grad_cam_form(self) -> dict[str, str]:
        form = {"grad_cam": "true"}
        for name in ("joint", "step"):
            value = getattr(self.args, f"grad_cam_{name}")
            if value is not None:
                form[f"grad_cam_{name}"] = str(value)
        return form

    def show_grad_cam(
        self, files: dict[str, tuple[str, bytes, str]], payload: dict
    ) -> None:
        """Render a response's Grad-CAM on the image that request sent."""
        joint, step = self.args.grad_cam_joint, self.args.grad_cam_step
        label = (
            f"Grad-CAM request #{self.grad_cam_count + 1} "
            f"joint={'all' if joint is None else joint} "
            f"step={'all' if step is None else step}"
        )
        image = _grad_cam_preview(files, payload, label)
        with self._lock:
            self._grad_cam_image = image
            self.grad_cam_count += 1

    # ----- run -------------------------------------------------------------

    def run(self) -> None:
        """Start ROS, the client, and the publisher; then show or wait."""
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage, JointState
        from std_msgs.msg import String

        self._image_type = CompressedImage
        self._joint_state_type = JointState
        self._string_type = String
        args = self.args
        config = HcTjAsyncClientConfig(
            server_url=(
                f"http://{args.server_host}:{args.port}/"
                f"{args.server_name}/hc_tj_async/v1"
            ),
            instruction=args.instruction or self.sample["text"],
            urdf_path=self.profile.urdf,
            depth_units_per_meter=DEPTH_UNITS_PER_METER,
            enable_control=True,
            inference_hz=2.0,
            control_hz=CONTROL_HZ,
            state_timeout_s=args.state_timeout_s,
            robot_profile=self.profile,
        )
        self._print_summary(config)
        _wait_for_server(
            args.server_host, args.port, args.server_wait_timeout_s
        )

        executor = publisher = None
        rclpy.init()
        try:
            self._driver = Node("holobrain_hc_tj_e2e_simulator")
            self.client = _gated_client_class(self)(config)
            reliable = QoSProfile(
                depth=10, reliability=ReliabilityPolicy.RELIABLE
            )
            best_effort = QoSProfile(
                depth=10, reliability=ReliabilityPolicy.BEST_EFFORT
            )
            latched = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            camera, node = self.profile.cameras[0], self._driver
            self._color_pub = node.create_publisher(
                CompressedImage, camera.color, reliable
            )
            self._depth_pub = node.create_publisher(
                CompressedImage, camera.depth, reliable
            )
            self._joints_pub = node.create_publisher(
                JointState, self.profile.joint_state, reliable
            )
            self._calibration_pub = node.create_publisher(
                String, camera.calibration, latched
            )
            self._extrinsics_pub = node.create_publisher(
                String, camera.extrinsics, latched
            )
            # The client publishes hands BEST_EFFORT and the body RELIABLE.
            for topic, apply, qos in (
                (
                    self.profile.joint_command,
                    self.robot.apply_joint_command,
                    reliable,
                ),
                (
                    self.profile.right_hand,
                    lambda m: self.robot.apply_hand_command("right", m),
                    best_effort,
                ),
                (
                    self.profile.left_hand,
                    lambda m: self.robot.apply_hand_command("left", m),
                    best_effort,
                ),
            ):
                node.create_subscription(
                    JointState, topic, self._guarded(apply), qos
                )
            self._messages = self._camera_messages()
            self._publish_calibration()

            executor = MultiThreadedExecutor(num_threads=4)
            executor.add_node(node)
            executor.add_node(self.client)
            threading.Thread(target=executor.spin, daemon=True).start()
            publisher = threading.Thread(
                target=self._publish_loop, daemon=True
            )
            publisher.start()
            if args.no_gui:
                deadline = time.monotonic() + args.duration_s
                while time.monotonic() < deadline and not self.fault():
                    time.sleep(0.05)
            else:
                self._show_gui()
            self.stop.set()
            publisher.join(timeout=2)
            self._check_result()
        finally:
            self.stop.set()
            if publisher is not None:
                publisher.join(timeout=2)
            if executor is not None:
                executor.shutdown()
            if self.client is not None:
                self.client.destroy_node()
            if self._driver is not None:
                self._driver.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    def _guarded(self, apply: Any) -> Any:
        """Record callback errors instead of losing them in the executor."""

        def callback(message: Any) -> None:
            try:
                apply(message)
            except Exception as error:
                self._fail(error)

        return callback

    def _print_summary(self, config: HcTjAsyncClientConfig) -> None:
        camera = self.profile.cameras[0]
        topics = {
            "color": camera.color,
            "depth": camera.depth,
            "calibration": camera.calibration,
            "extrinsics": camera.extrinsics,
            "joint_state": self.profile.joint_state,
            "joint_command": self.profile.joint_command,
            "right_hand": self.profile.right_hand,
            "left_hand": self.profile.left_hand,
        }
        summary = {
            "dataset": self.spec.name,
            "paths": self.spec.paths,
            "samples": len(self.dataset),
            "sample_index": self.args.sample_index,
            "frames_per_action": self.args.frames_per_action,
            "robot_profile": self.profile.name,
            "urdf": str(self.profile.urdf),
            "instruction": config.instruction,
            "server_url": config.server_url,
            "topics": topics,
            "grad_cam": self.args.grad_cam,
            "grad_cam_joint": self.args.grad_cam_joint,
            "grad_cam_step": self.args.grad_cam_step,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    def _show_gui(self) -> None:
        """Show the commanded URDF and RGB-D until the URDF viewer closes."""
        from yourdfpy import URDF

        robot = URDF.load(str(self.profile.urdf), build_scene_graph=True)
        missing = set(self.profile.control_joints) - set(
            robot.actuated_joint_names
        )
        if missing:
            raise ValueError(
                f"URDF is missing control joints: {sorted(missing)}"
            )
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.imshow(WINDOW_NAME, self.preview())
        print(
            "URDF and RGB-D viewers opened; close the URDF viewer to finish."
        )

        def update_scene(_: Any) -> None:
            if fault := self.fault():
                raise RuntimeError(fault)
            positions, closures = self.robot.snapshot()
            robot.update_cfg(
                _urdf_config(robot, self.profile, positions, closures)
            )
            cv2.imshow(WINDOW_NAME, self.preview())
            cv2.waitKey(1)

        try:
            robot.show(callback=update_scene)
        except ModuleNotFoundError as error:
            if error.name == "pyglet":
                raise RuntimeError(
                    "yourdfpy rendering needs pyglet: pip install 'pyglet<2'"
                ) from error
            raise
        finally:
            cv2.destroyAllWindows()

    def _check_result(self) -> None:
        """Raise on any failure or when no hand command was executed."""
        if fault := self.fault():
            raise RuntimeError(fault)
        summary = self.robot.summary()
        if not (
            summary["right_hand_commands"] and summary["left_hand_commands"]
        ):
            raise RuntimeError(
                "no hand commands were received; inference/control did not "
                "complete"
            )
        result = {
            "result": "passed",
            **summary,
            "last_frame": self.sample_index,
            "grad_cam_responses": self.grad_cam_count,
        }
        print(json.dumps(result, indent=2))


def _gated_client_class(sim: Simulation) -> type:
    """Bind the real client so requests follow executed action batches.

    After the first chunk, a new request is sent only after another
    ACTIONS_PER_INFERENCE actions ran and the matching dataset frame was
    published. Grad-CAM requests also render their attribution.
    """

    class GatedClient(_ros_node_class()):
        def __init__(self, config: HcTjAsyncClientConfig) -> None:
            super().__init__(config)
            # No downstream HC control service runs here; tighten the
            # offline handoff jump bound for dataset-driven playback.
            self.apply_motion_limits(SIMULATION_MOTION_LIMITS, "simulation")
            self._next_batch = 1

        def _request_inference(
            self, files: dict[str, tuple[str, bytes, str]], form: dict
        ) -> tuple[np.ndarray | None, float]:
            if not sim.args.grad_cam:
                return super()._request_inference(files, form)
            return _post_inference(
                self.config,
                files,
                {**form, **sim.grad_cam_form()},
                response_callback=lambda payload: sim.show_grad_cam(
                    files, payload
                ),
            )

        def _inference_tick(self) -> None:
            if self._future is not None:
                if self._future.done():
                    # Consume the response without chaining a new request.
                    self._last_request = time.monotonic()
                super()._inference_tick()
                return
            with self._lock:
                has_trajectory = self._native_actions is not None
            if has_trajectory:
                required = self._next_batch * ACTIONS_PER_INFERENCE
                if sim.published_actions < required:
                    return
                self._last_request = -math.inf
            super()._inference_tick()
            if has_trajectory and self._future is not None:
                self._next_batch += 1

    return GatedClient


if __name__ == "__main__":
    main()
