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

"""Exercise actual direct-client contracts with fake ROS and no hardware."""

import json
import sys
import threading
import time
from concurrent.futures import Future
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from projects.holobrain.configs.hc_tj_mcap_profiles import (
    DEFAULT_X1_JOINT_POSITIONS as DEFAULT_JOINT_POSITIONS,
)
from projects.holobrain.scripts import hc_tj_async_client as client
from projects.holobrain.scripts.hc_tj_async_core import (
    CONTROL_JOINT_NAMES,
    TimedValue,
    hand_command,
)


class TestContinuousExecution:
    def test_post_stall_acceleration_uses_realized_command_velocity(
        self, config, ros, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
            )
        )
        use_limits(
            node,
            max_arm_velocity_rad_s=0.25,
            max_arm_acceleration_rad_s2=1.0,
        )
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node._reset_complete = True
        node.limiter.reset(q[:14])
        actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        actions[:, 0] += 1
        node._native_actions, node._native_started = actions, clock[0]
        for _ in range(40):
            clock[0] += 0.01
            feedback(node, ros)
            node._control_tick()
        output = node.publishers[
            node.config.robot_profile.joint_command
        ].messages
        before = output[-1].position[0]
        clock[0] += 0.02
        feedback(node, ros)
        node._control_tick()
        stalled = output[-1].position[0]
        stalled_velocity = (stalled - before) / 0.02
        assert stalled - before == pytest.approx(0.0025)
        assert node.limiter.previous_command_velocity[0] == pytest.approx(
            stalled_velocity
        )
        clock[0] += 0.01
        feedback(node, ros)
        node._control_tick()
        next_velocity = (output[-1].position[0] - stalled) / 0.01
        assert next_velocity == pytest.approx(stalled_velocity + 0.01)

    @pytest.mark.parametrize("inference_hz", [2, 6, 8, 15])
    def test_chunks_preserve_command_with_lagging_feedback(
        self, config, ros, monkeypatch, inference_hz
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                inference_hz=inference_hz,
            )
        )
        use_limits(
            node,
            max_arm_velocity_rad_s=0.25,
            max_arm_acceleration_rad_s2=1.0,
        )
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        feedback(node, ros)
        node._reset_complete = True
        node.limiter.reset(q[:14])
        node._native_started = clock[0]
        actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        actions[:, 0] += 0.15
        node._native_actions = actions
        node._last_request = clock[0]
        output = node.publishers[
            node.config.robot_profile.joint_command
        ].messages
        for tick in range(101):
            clock[0] = 100 + tick * 0.01
            # Deliberately keep measured feedback behind the commands.
            feedback(node, ros)
            if tick and tick % max(1, round(100 / inference_hz)) == 0:
                node._future = Future()
                node._future_started = clock[0] - 0.025
                node._future.set_result((actions, 0.01))
                node._inference_tick()
            node._control_tick()
        positions = np.asarray([msg.position[0] for msg in output])
        velocities = np.diff(positions) / 0.01
        assert node.fault is None
        assert len(output) == 101
        assert np.min(velocities) >= -1e-8
        assert np.max(velocities) <= 0.25 + 1e-8
        assert np.max(np.abs(np.diff(velocities))) <= 0.01 + 1e-8
        assert node._diagnostic_counts["limiter_resets"] == 0
        assert positions[-1] > q[0] + 0.05

    def test_rtc_and_control_share_fractional_clock_after_stall(
        self, config, ros, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
            )
        )
        use_limits(
            node,
            max_arm_velocity_rad_s=0.25,
            max_arm_acceleration_rad_s2=1.0,
        )
        feedback(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node._reset_complete = True
        node.limiter.reset(q[:14])
        actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        actions[:, 0] += np.arange(64) / 30 * 0.1
        node._native_actions, node._native_started = actions, clock[0]
        node._control_tick()
        clock[0] += 0.125
        remaining = node._remaining_actions(clock[0])
        captured = []
        original = client.ArmCommandLimiter.step

        def record(limiter, target, period, **kwargs):
            captured.append((target.copy(), period))
            return original(limiter, target, period, **kwargs)

        monkeypatch.setattr(client.ArmCommandLimiter, "step", record)
        feedback(node, ros)
        node._control_tick()
        assert captured[0][0][0] == pytest.approx(q[0] + 0.0125)
        assert captured[0][0][0] == pytest.approx(remaining[0, 0])
        assert captured[0][1] == pytest.approx(0.125)
        # A delayed tick advances trajectory time, not just one array index.
        output = node.publishers[
            node.config.robot_profile.joint_command
        ].messages
        assert output[-1].position[0] - output[-2].position[0] <= 0.0025

    def test_full_response_age_preserves_phase(self, config, ros, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(config())
        feedback(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        actions[:, 0] += np.arange(64) / 30 * 0.1
        node._future = Future()
        node._future_started = 99.875
        node._future.set_result((actions, 0.05))
        node._inference_tick()
        assert node._request_elapsed_ms == pytest.approx(125)
        assert node._remaining_actions(clock[0])[0, 0] == pytest.approx(
            q[0] + 0.0125
        )
        assert node._native_started == pytest.approx(99.875)

    def test_background_preparation_does_not_block_control_and_is_bounded(
        self, config, ros, monkeypatch
    ):
        node = ros.create(config(enable_control=True, inference_hz=30))
        feedback(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node._reset_complete = True
        node.limiter.reset(q[:14])
        node._native_actions = np.r_[q[:7], 0, q[7:14], 0][None, :]
        node._native_started = time.monotonic()
        snapshot = tuple(
            TimedValue(node.now_ns, None, time.monotonic()) for _ in range(3)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        entered, release = threading.Event(), threading.Event()
        workers = []

        def prepare(*args):
            workers.append(threading.get_ident())
            entered.set()
            if not release.wait(2):
                raise RuntimeError("test did not release preprocessing")
            return {}, {}

        monkeypatch.setattr(client, "_build_request", prepare)
        monkeypatch.setattr(
            node, "_request_inference", lambda *args: (None, 0.1)
        )
        try:
            node._inference_tick()
            pending = node._future
            assert entered.wait(1)
            node._control_tick()
            node._inference_tick()
            assert node._future is pending
            assert (
                len(
                    node.publishers[
                        node.config.robot_profile.joint_command
                    ].messages
                )
                == 1
            )
            assert len(workers) == 1
            assert workers[0] != threading.get_ident()
        finally:
            release.set()
            node._future.result(timeout=1)

    def test_new_authority_reseeds_position_and_velocity(
        self, config, ros, monkeypatch
    ):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        feedback(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node.limiter.reset(q[:14] + 0.1)
        node.limiter.step(q[:14] + 1, 0.01)
        node._native_actions = np.zeros((1, 16))
        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        node.now_ns += 1
        send_state(node, ros, "AUTO", 3)
        feedback(node, ros)
        node._future = Future()
        node._future_window = node._control_window
        node._future_observed_s = time.monotonic()
        actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        node._future.set_result((actions, 0.01))
        node._inference_tick()
        assert node.fault is None
        np.testing.assert_allclose(node.limiter.previous_command, q[:14])
        np.testing.assert_array_equal(
            node.limiter.previous_command_velocity, 0
        )
        assert node._diagnostic_counts["limiter_resets"] == 1

    def test_authority_revoked_during_preparation_discards_completion(
        self, config, ros, monkeypatch
    ):
        node = ros.create(
            config(
                enable_control=True, enable_dagger=True, control_token="x" * 16
            )
        )
        send_state(node, ros)
        node._gate.resume_started -= 0.001
        feedback(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        snapshot = tuple(
            TimedValue(node.now_ns + 1, None, time.monotonic())
            for _ in range(3)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        entered, release = threading.Event(), threading.Event()

        def prepare(*args):
            entered.set()
            if not release.wait(2):
                raise RuntimeError("test did not release preprocessing")
            return {}, {}

        actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        monkeypatch.setattr(client, "_build_request", prepare)
        monkeypatch.setattr(
            node, "_request_inference", lambda *args: (actions, 0.01)
        )
        try:
            node._inference_tick()
            assert entered.wait(1)
            node.now_ns += 1
            send_state(node, ros, "HOLD", 2)
        finally:
            release.set()
            node._future.result(timeout=1)
        node._inference_tick()
        node._control_tick()
        assert node.fault is None
        assert node._native_actions is None
        assert node.limiter.previous_command is None
        assert all(not pub.messages for pub in node.publishers.values())


@pytest.fixture
def config(tmp_path):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        "<robot>"
        + "".join(
            f'<joint name="{name}"><limit lower="-4" upper="4"/></joint>'
            for name in CONTROL_JOINT_NAMES[:14]
        )
        + "</robot>"
    )

    def build(**kwargs):
        dagger = kwargs.get("enable_dagger", False)
        urdf_path = kwargs.pop("urdf_path", urdf)
        return client.HcTjAsyncClientConfig(
            server_url="http://localhost/holobrain/hc_tj_async/"
            + ("v2" if dagger else "v1"),
            instruction="pick",
            urdf_path=urdf_path,
            depth_units_per_meter=1000,
            **kwargs,
        )

    return build


@pytest.fixture
def ros(monkeypatch):
    class Message:
        def __init__(self):
            self.header = SimpleNamespace(
                stamp=SimpleNamespace(sec=1, nanosec=0)
            )
            self.name, self.position, self.data = [], [], ""

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(message)

    class Node:
        def __init__(self, name):
            self.name = name
            self.subscriptions, self.publishers, self.competitors = {}, {}, {}
            self.subscription_groups = {}
            self.timers = []
            self.now_ns = 1_000_000_000

        def create_subscription(
            self, kind, topic, callback, qos, callback_group=None
        ):
            self.subscriptions[topic] = (kind, callback, qos)
            self.subscription_groups[topic] = callback_group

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

        def get_logger(self):
            return SimpleNamespace(
                warning=lambda _: None,
                error=lambda _: None,
                info=lambda _: None,
            )

        def get_publishers_info_by_topic(self, topic):
            return self.competitors.get(topic, [])

        def get_name(self):
            return self.name

        def get_namespace(self):
            return "/"

        def destroy_node(self):
            return True

    class Relay:
        def __init__(self, *args):
            self.server_instance = "server"
            self.connected = True

        def start(self):
            pass

        def close(self):
            pass

        def ready(self, window):
            return self.connected

    for name, module in {
        "rclpy.callback_groups": SimpleNamespace(
            MutuallyExclusiveCallbackGroup=lambda: object()
        ),
        "rclpy.node": SimpleNamespace(Node=Node),
        "rclpy.qos": SimpleNamespace(
            QoSProfile=lambda **kwargs: SimpleNamespace(**kwargs),
            DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL="latched"),
            HistoryPolicy=SimpleNamespace(KEEP_LAST="latest"),
            ReliabilityPolicy=SimpleNamespace(
                RELIABLE="reliable", BEST_EFFORT="best_effort"
            ),
        ),
        "sensor_msgs.msg": SimpleNamespace(
            JointState=Message,
            CompressedImage=Message,
            CameraInfo=Message,
        ),
        "geometry_msgs.msg": SimpleNamespace(TransformStamped=Message),
        "std_msgs.msg": SimpleNamespace(String=Message),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(client, "ControlRelay", Relay)
    nodes = []

    def create(cfg):
        node = client._ros_node_class()(cfg)
        nodes.append(node)
        return node

    yield SimpleNamespace(create=create, Message=Message)
    for node in nodes:
        node.destroy_node()


# Mirrors the pre-merge DAgger defaults (profile velocity cap 3 rad/s,
# 3 rad/s^2, 4 rad handoff jump, 0.30 rad tracking) now broadcast by HC.
DEFAULT_TEST_MOTION_LIMITS = {
    "first_point_jump_rad": 4.0,
    "max_target_error_rad": 0.30,
    "max_arm_velocity_rad_s": 3.0,
    "max_arm_acceleration_rad_s2": 3.0,
}


def use_limits(node, **overrides):
    """Install limits as the downstream HC service would broadcast them.

    Later send_state calls re-broadcast the node's active limits.
    """
    limits = {**DEFAULT_TEST_MOTION_LIMITS, **overrides}
    node.apply_motion_limits(client.MotionLimits(**limits), "test")
    return limits


def send_state(
    node,
    ros,
    state="AUTO",
    epoch=1,
    dagger_enabled=True,
    motion_limits=None,
):
    """Publish one HC ownership snapshot.

    motion_limits=None re-broadcasts the node's active limits (or the
    defaults before any were installed); False omits the field.
    """
    payload = dict(
        controller_instance_id="hc",
        session_id="session",
        epoch=epoch,
        sequence=epoch,
        state=state,
        phase="grant" if state == "AUTO" else "revoke",
        source="motion",
        dagger_enabled=dagger_enabled,
        published_stamp_ns=node.now_ns,
    )
    if motion_limits is None:
        active = node.motion_limits
        motion_limits = (
            active.as_dict()
            if active is not None
            else dict(DEFAULT_TEST_MOTION_LIMITS)
        )
    if motion_limits is not False:
        payload["motion_limits"] = motion_limits
    msg = ros.Message()
    msg.data = json.dumps(payload)
    node._on_ownership(msg)


def feedback(node, ros, names=CONTROL_JOINT_NAMES):
    msg = ros.Message()
    msg.name, msg.position = list(names), list(DEFAULT_JOINT_POSITIONS)
    msg.header.stamp = node.get_clock().now().to_msg()
    node._on_joints(msg)


class TestFeedbackRecovery:
    def test_dagger_tracks_at_the_middleware_speed(
        self, config, ros, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(
            node,
            max_arm_velocity_rad_s=1.0,
            max_arm_acceleration_rad_s2=1.0,
            first_point_jump_rad=1.0,
        )
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        measured = q.copy()
        output = node.publishers[
            node.config.robot_profile.joint_command
        ].messages
        action = np.r_[q[:7], 0, q[7:14], 0]
        for tick in range(180):
            clock[0] = 100.0 + tick * 0.01
            node.now_ns += 10_000_000
            send_state(node, ros)
            if tick >= 14:
                desired = output[tick - 14].position[3]
                measured[3] += np.clip(desired - measured[3], -0.01, 0.01)
            state = ros.Message()
            state.name = list(CONTROL_JOINT_NAMES)
            state.position = measured.tolist()
            state.header.stamp = node.get_clock().now().to_msg()
            node._on_joints(state)
            if tick % 20 == 0:
                action[3] = measured[3] + 0.85
                chunk = np.tile(action, (64, 1))
                node._future = Future()
                node._future_window = node._control_window
                node._future_started = clock[0] - 0.01
                node._future_observed_s = clock[0] - 0.02
                node._future.set_result((chunk, 0.01))
                node._inference_tick()
            node._control_tick()

        positions = np.asarray([message.position[3] for message in output])
        velocities = np.diff(positions) / 0.01
        assert len(output) == 180
        assert node._diagnostic_counts["limiter_resets"] == 1
        assert node._diagnostic_counts["chunks_accepted"] == 9
        assert node._feedback_pause is None
        assert np.min(velocities) >= 0.0
        assert np.max(velocities) == pytest.approx(1.0)
        assert np.max(np.abs(np.diff(velocities))) <= 0.010001
        assert node._tracking_error_max_rad < 0.15

    def test_tracking_limit_discards_old_trajectory_until_manual_rearm(
        self, config, ros, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(node, max_arm_acceleration_rad_s2=1.0)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        safe = np.tile(np.r_[q[:7], 0, q[7:14], 0], (64, 1))
        far = safe.copy()
        far[:, 3] += 0.60
        old = Future()
        send_state(node, ros)
        node._native_actions = far
        node._native_started = clock[0]
        node._future, node._future_window = old, node._control_window
        node.limiter.reset(q[:14])
        node.limiter.previous_command[3] += 0.2999
        node.limiter.previous_command_velocity[3] = 0.25
        feedback(node, ros)
        node._control_tick()

        assert "joint=Joint4_R" in node._feedback_pause
        assert "limit_rad=0.300000" in node._feedback_pause
        assert node._gate.snapshot()["reason"] == "target_tracking_error"
        assert node._native_actions is None
        assert node._future_window == ""
        assert not node._gate.snapshot()["allowed"]
        assert all(not pub.messages for pub in node.publishers.values())
        old.set_result((far, 0.01))

        for _ in range(60):
            clock[0] += 0.02
            node.now_ns += 20_000_000
            feedback(node, ros)
            send_state(node, ros)
            node._control_tick()
        assert node._feedback_pause is not None
        assert all(not pub.messages for pub in node.publishers.values())
        for state, epoch in (("MANUAL", 2), ("AUTO", 3), ("AUTO", 3)):
            node.now_ns += 1_000_000
            send_state(node, ros, state, epoch)
        assert node._feedback_pause is None
        node._inference_tick()
        assert node._native_actions is None
        assert all(not pub.messages for pub in node.publishers.values())

        clock[0] += 0.01
        node.now_ns += 10_000_000
        feedback(node, ros)
        node._future = Future()
        node._future_window = node._control_window
        node._future_started = clock[0]
        node._future_observed_s = clock[0]
        safe[:, 3] += 0.05
        node._future.set_result((safe, 0.01))
        node._inference_tick()
        node._control_tick()
        messages = node.publishers[
            node.config.robot_profile.joint_command
        ].messages
        assert len(messages) == 1
        assert messages[0].position[3] == pytest.approx(q[3] + 0.0001)

    @pytest.mark.parametrize("age_ns", [-80_000_000, 600_000_000])
    def test_ownership_timing_violation_requires_manual_recovery(
        self, config, ros, age_ns
    ):
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(node, max_arm_acceleration_rad_s2=1.0)
        send_state(node, ros)
        feedback(node, ros)
        node._native_actions = np.zeros((12, 16))
        node.now_ns += 1_000_000
        msg = ros.Message()
        owner = node._gate.snapshot()["ownership"]
        msg.data = json.dumps(
            {
                **owner,
                "published_stamp_ns": node.now_ns - age_ns,
            }
        )
        node._on_ownership(msg)
        assert node.fault is None
        assert "ownership timestamp" in node._feedback_pause
        assert node._native_actions is None
        node.now_ns += 1_000_000
        send_state(node, ros)
        node._control_tick()
        node._inference_tick()
        assert not node._gate.snapshot()["allowed"]
        assert all(not pub.messages for pub in node.publishers.values())

    def test_delivery_stall_stops_both_paths(self, config, ros, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(node, max_arm_acceleration_rad_s2=1.0)
        send_state(node, ros)
        feedback(node, ros)
        node._native_actions = np.zeros((12, 16))
        clock[0] += 0.65
        node._control_tick()
        node._inference_tick()
        assert node.fault is None
        assert "joint feedback is stale:" in node._feedback_pause
        assert node._feedback_timing["source_age_ms"] == 0
        assert node._feedback_timing["receive_age_ms"] == 650
        assert node._native_actions is None
        assert node._inference_wait == "feedback_recovery_requires_manual"
        assert all(not pub.messages for pub in node.publishers.values())

    @pytest.mark.parametrize("source_age", [0.7, -0.06])
    def test_timing_pause_requires_stable_then_manual_auto(
        self, config, ros, monkeypatch, source_age
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
                state_timeout_s=0.6,
            )
        )
        send_state(node, ros)
        feedback(node, ros)
        q = np.array(DEFAULT_JOINT_POSITIONS)
        chunk = np.tile(np.r_[q[:7], 0, q[7:14], 0], (12, 1))
        node._native_actions = chunk
        node._native_started = clock[0]
        old = Future()
        node._future = old
        node._future_window = node._control_window
        node.now_ns += int(source_age * 1e9)
        node._control_tick()
        assert node.fault is None
        assert node._feedback_pause is not None
        assert node._feedback_timing["source_age_ms"] == pytest.approx(
            source_age * 1000
        )
        assert node._feedback_timing["receive_age_ms"] == 0
        assert node._native_actions is None
        assert node._latency_ewma is None
        old.set_result((chunk, 0.01))

        # An early manual/new AUTO grant cannot be banked for later recovery.
        node.now_ns += 1_000_000
        send_state(node, ros, "MANUAL", 2)
        node.now_ns += 1_000_000
        send_state(node, ros, "AUTO", 3)
        for _ in range(60):
            clock[0] += 0.02
            node.now_ns += 20_000_000
            feedback(node, ros)
            send_state(node, ros, "AUTO", 3)
            node._control_tick()
            node._inference_tick()
        assert node._feedback_pause is not None
        assert not node._diagnostic_counts["chunks_accepted"]
        assert all(not pub.messages for pub in node.publishers.values())

        node.now_ns += 1_000_000
        send_state(node, ros, "MANUAL", 4)
        node.now_ns += 1_000_000
        send_state(node, ros, "AUTO", 5)
        assert node._feedback_pause is None
        # Rearm rotates the execution window and requires a new heartbeat.
        assert not node._gate.snapshot()["allowed"]
        node.now_ns += 1_000_000
        send_state(node, ros, "AUTO", 5)
        node._inference_tick()
        # Completed pre-fault future is discarded.
        assert node._native_actions is None
        assert not node._diagnostic_counts["chunks_accepted"]
        node.now_ns += 1_000_000
        feedback(node, ros)
        node._future = Future()
        node._future_window = node._control_window
        node._future_observed_s = clock[0]
        node._future.set_result((chunk, 0.01))
        node._inference_tick()
        node._control_tick()
        assert node._diagnostic_counts["chunks_accepted"] == 1
        assert node._diagnostic_counts["limiter_resets"] == 1
        assert node.publishers[
            node.config.robot_profile.joint_command
        ].messages

    def test_stalled_or_recurrent_feedback_clears_manual_ack(
        self, config, ros, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(node, max_arm_acceleration_rad_s2=1.0)
        node._pause_feedback(client._FeedbackTimingError("test timing"))
        for _ in range(60):
            clock[0] += 0.02
            node.now_ns += 20_000_000
            feedback(node, ros)
            node._control_tick()
        node.now_ns += 1_000_000
        send_state(node, ros, "MANUAL", 2)
        assert node._feedback_manual_grant is not None
        # Re-reading one within-timeout sample is not a stable stream.
        clock[0] += 0.11
        node._control_tick()
        assert node._feedback_stable_since is None
        assert node._feedback_manual_grant is None
        node.now_ns += 1_000_000
        send_state(node, ros, "AUTO", 3)
        assert node._feedback_pause is not None
        clock[0] += 1
        node._control_tick()
        assert node._feedback_timing["receive_age_ms"] > 1000
        assert all(not pub.messages for pub in node.publishers.values())

    def test_inference_completion_timing_fault_is_recoverable(
        self, config, ros
    ):
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(node, max_arm_acceleration_rad_s2=1.0)
        send_state(node, ros)
        feedback(node, ros)
        node.now_ns += 700_000_000
        node._future = Future()
        node._future_window = node._control_window
        node._future_observed_s = time.monotonic()
        node._future.set_result((np.zeros((8, 16)), 0.01))
        node._inference_tick()
        assert node.fault is None
        assert node._feedback_pause is not None
        assert node._native_actions is None

    def test_manual_heartbeats_during_pause_and_repeated_faults_do_not_spam(
        self, config, ros, monkeypatch
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        node = ros.create(
            config(
                enable_control=True,
                enable_dagger=True,
                control_token="x" * 16,
            )
        )
        use_limits(node, max_arm_acceleration_rad_s2=1.0)
        send_state(node, ros)
        node._pause_feedback(client._FeedbackTimingError("timing"))
        node.now_ns += 1_000_000
        send_state(node, ros, "MANUAL", 2)
        baseline_changes = node._diagnostic_counts["authority_changes"]
        baseline_revision = node._gate._revision
        for _ in range(10):
            clock[0] += 0.02
            node.now_ns += 20_000_000
            feedback(node, ros)
            send_state(node, ros, "MANUAL", 2)
            node._control_tick()
            node._inference_tick()
            node._log_diagnostics()
        assert node._diagnostic_counts["authority_changes"] == baseline_changes
        assert node._gate._revision == baseline_revision

        node._latch_fault("first fault")
        after_first_fault = node._diagnostic_counts["authority_changes"]
        fault_window = node._control_window
        node._latch_fault("second fault")
        assert node._diagnostic_counts["repeated_faults"] == 1
        assert (
            node._diagnostic_counts["authority_changes"] == after_first_fault
        )
        assert node._control_window == fault_window


class TestInferenceRequest:
    @pytest.mark.parametrize("remaining_steps", [None, 0, 2])
    def test_encodes_observation_and_optional_rtc(
        self, config, remaining_steps
    ):
        cv2 = pytest.importorskip("cv2")
        color = np.zeros((4, 6, 3), dtype=np.uint8)
        depth = np.full((4, 6), 1500, dtype=np.uint16)
        color_ok, color_bytes = cv2.imencode(".jpg", color)
        depth_ok, depth_bytes = cv2.imencode(".png", depth)
        assert color_ok and depth_ok
        joints = np.arange(17, dtype=np.float64)
        snapshot = (
            TimedValue(1, color_bytes.tobytes()),
            TimedValue(1, depth_bytes.tobytes()),
            TimedValue(1, joints),
            np.eye(4),
            np.eye(4),
        )
        remaining = (
            None
            if remaining_steps is None
            else np.arange(remaining_steps * 16, dtype=np.float64).reshape(
                -1, 16
            )
        )
        files, form = client._build_request(
            snapshot, config(), 0.4, 0.6, remaining, 1
        )
        arrays = {
            name: np.load(BytesIO(payload), allow_pickle=False)
            for name, (_, payload, _) in files.items()
        }
        np.testing.assert_array_equal(arrays["head_color"], color)
        np.testing.assert_array_equal(arrays["head_depth"], depth / 1000)
        assert arrays["head_depth"].dtype == np.float32
        np.testing.assert_allclose(
            arrays["current_state"], np.r_[joints[:7], 0.4, joints[7:14], 0.6]
        )
        np.testing.assert_array_equal(arrays["head_intrinsic"], np.eye(4))
        np.testing.assert_array_equal(arrays["zhi_to_eye"], np.eye(4))
        assert json.loads(form["joint_names"]) == list(
            client.HC_TJ_JOINT_NAMES
        )
        assert form["instruction"] == "pick"
        if remaining_steps:
            np.testing.assert_array_equal(
                arrays["remaining_actions"], remaining
            )
            assert arrays["remaining_actions"].dtype == np.float32
            assert form["delay_horizon"] == "1"
        else:
            assert "remaining_actions" not in arrays
            assert "delay_horizon" not in form


class TestInterfaceConfig:
    def test_joint_history_does_not_queue_commands(self, ros, config):
        cfg = config(enable_control=True)
        node = ros.create(cfg)
        joint_qos = node.subscriptions[cfg.robot_profile.joint_state][2]
        assert joint_qos.reliability == "reliable"
        assert joint_qos.depth == 100
        assert node.publishers[cfg.robot_profile.joint_command].qos.depth == 1
        assert (
            node.subscriptions[cfg.robot_profile.cameras[0].color][2].depth
            == 1
        )

    def test_observations_use_standard_robot_api_topics(self, config):
        cfg = config()
        assert (
            cfg.robot_profile.cameras[0].color
            == "/observation/cameras/head/color/compressed"
        )
        assert (
            cfg.robot_profile.cameras[0].depth
            == "/observation/cameras/head/depth/compressed"
        )
        assert (
            cfg.robot_profile.cameras[0].calibration
            == "/observation/cameras/head/camera_info"
        )
        assert (
            cfg.robot_profile.cameras[0].extrinsics
            == "/observation/cameras/head/extrinsics"
        )
        assert cfg.robot_profile.joint_state == "/observation/joint_states"
        assert cfg.robot_profile.joint_command == "/hc_teleop/joint_cmd"
        assert (
            cfg.robot_profile.right_hand == "/hc_teleop/joint_cmd_finger_right"
        )
        assert cfg.control_hz == 100

    def test_transform_stamped_extrinsics_uses_volatile_reliable_qos(
        self, config, ros
    ):
        from dataclasses import replace

        node = ros.create(config())
        ext_qos = node.subscriptions["/observation/cameras/head/extrinsics"][2]
        info_qos = node.subscriptions["/observation/cameras/head/camera_info"][
            2
        ]
        assert ext_qos.reliability == "reliable"
        assert ext_qos.depth == 1
        assert getattr(ext_qos, "durability", None) != "latched"
        assert info_qos.durability == "latched"

        cfg_dyn = config()
        dyn_cam = replace(
            cfg_dyn.robot_profile.cameras[0],
            extrinsics_tolerance_ns=50_000_000,
        )
        cfg_dyn = replace(
            cfg_dyn,
            robot_profile=replace(cfg_dyn.robot_profile, cameras=(dyn_cam,)),
        )
        dyn_node = ros.create(cfg_dyn)
        dyn_qos = dyn_node.subscriptions[
            "/observation/cameras/head/extrinsics"
        ][2]
        assert dyn_qos.reliability == "reliable"
        assert dyn_qos.depth == 100
        assert getattr(dyn_qos, "durability", None) != "latched"

        cfg_str = config()
        str_cam = replace(
            cfg_str.robot_profile.cameras[0],
            stamped_pose=None,
        )
        cfg_str = replace(
            cfg_str,
            robot_profile=replace(cfg_str.robot_profile, cameras=(str_cam,)),
        )
        str_node = ros.create(cfg_str)
        str_ext_qos = str_node.subscriptions[
            "/observation/cameras/head/extrinsics"
        ][2]
        assert str_ext_qos.durability == "latched"

    def test_dagger_requires_token_and_v2(self, config):
        with pytest.raises(ValueError, match="control_token"):
            config(enable_dagger=True)

    def test_dry_run_has_no_publishers(self, config, ros):
        node = ros.create(config())
        assert not node.publishers

    def test_competing_publisher_blocks_output(self, config, ros):
        cfg = config(enable_control=True)
        node = ros.create(cfg)
        node._reset_complete = True
        node._native_actions = np.zeros((1, 16))
        node.competitors[cfg.robot_profile.command_topics[0]] = [
            SimpleNamespace(node_name="other", node_namespace="/")
        ]
        node._control_tick()
        assert "competing publishers" in node.fault
        assert all(not pub.messages for pub in node.publishers.values())


def test_legacy_reset_and_hand_output_are_preserved(config, ros):
    cfg = config(enable_control=True)
    node = ros.create(cfg)
    feedback(node, ros)
    node._control_tick()
    assert node._reset_complete
    assert len(node.publishers[cfg.robot_profile.joint_command].messages) == 1
    initial = node.publishers[cfg.robot_profile.joint_command].messages[0]
    assert initial.name == list(CONTROL_JOINT_NAMES)
    assert initial.position == list(DEFAULT_JOINT_POSITIONS)
    assert not node.publishers[cfg.robot_profile.right_hand].messages
    q = np.asarray(DEFAULT_JOINT_POSITIONS)
    node._native_actions = np.r_[q[:7], 0.49, q[7:14], 0.5][None, :]
    node._control_tick()
    assert node.fault is None
    assert (
        len(node.publishers[cfg.robot_profile.right_hand].messages[0].position)
        == 11
    )
    assert (
        node.publishers[cfg.robot_profile.right_hand].messages[0].position[-1]
        == 0
    )
    assert (
        node.publishers[cfg.robot_profile.left_hand].messages[0].position[-1]
        == 1
    )
    assert node._right_hand_observation == 0.49


class TestFingerCommands:
    @pytest.mark.parametrize("dagger", [False, True])
    @pytest.mark.parametrize("closure", [0.0, 0.1, 0.49, 0.5, 1.0, 1.1])
    def test_model_fields_preserve_arm_and_waist_targets(
        self, config, ros, monkeypatch, dagger, closure
    ):
        clock = [100.0]
        monkeypatch.setattr(client.time, "monotonic", lambda: clock[0])
        cfg = config(
            enable_control=True,
            enable_dagger=dagger,
            control_token="x" * 16 if dagger else "",
        )
        node = ros.create(cfg)
        if dagger:
            send_state(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        q[14:] = [0.13, 0.27, 0.39]
        node._reset_complete = True
        node.limiter.reset(q[:14])
        action = np.r_[q[:7], closure, q[7:14], 0.6]
        node._native_actions = action[None, :].copy()
        node._native_started = clock[0]
        for _ in range(10):
            clock[0] += 0.01
            node.now_ns += 10_000_000
            state = ros.Message()
            state.name, state.position = list(CONTROL_JOINT_NAMES), q.tolist()
            state.header.stamp = node.get_clock().now().to_msg()
            node._on_joints(state)
            node._control_tick()
            assert node.fault is None
            combined = node.publishers[
                cfg.robot_profile.joint_command
            ].messages[-1]
            assert combined.name == list(CONTROL_JOINT_NAMES)
            np.testing.assert_array_equal(combined.position, q)
        np.testing.assert_array_equal(node._native_actions[0], action)

    @pytest.mark.parametrize("dagger", [True, False])
    def test_hand_commands_append_their_own_binary_label(
        self, config, ros, dagger
    ):
        cfg = config(
            enable_control=True,
            enable_dagger=dagger,
            control_token="x" * 16 if dagger else "",
        )
        node = ros.create(cfg)
        if dagger:
            send_state(node, ros)
        node._reset_complete = True
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node.limiter.reset(q[:14])
        for tick, (right, left) in enumerate([(0, 1), (1, 0), (0.49, 0.5)], 1):
            node.now_ns += 10_000_000
            feedback(node, ros)
            node._native_actions = np.r_[q[:7], right, q[7:14], left][None, :]
            node._native_started = time.monotonic()
            node._control_tick()
            assert node.fault is None
            for side, value, topic in (
                ("right", right, cfg.robot_profile.right_hand),
                ("left", left, cfg.robot_profile.left_hand),
            ):
                names, positions = hand_command(side, value)
                messages = node.publishers[topic].messages
                assert len(messages) == tick
                hand = messages[-1]
                assert hand.name == [*names, "gripper_bin"]
                expected = [*positions, float(value >= 0.5)]
                np.testing.assert_array_equal(hand.position, expected)
                assert hand.header.stamp == node.get_clock().now().to_msg()
        assert node._diagnostic_counts["right_hand_close_ticks"] == 1
        assert node._diagnostic_counts["left_hand_close_ticks"] == 2

    def test_missing_model_action_does_not_invent_gripper_fields(
        self, config, ros
    ):
        node = ros.create(config(enable_control=True))
        node._reset_complete = True
        feedback(node, ros)
        node._control_tick()
        assert all(not pub.messages for pub in node.publishers.values())


@pytest.mark.parametrize("reset_complete", [False, True])
def test_queued_feedback_cannot_authorize_legacy_output(
    config, ros, reset_complete
):
    node = ros.create(config(enable_control=True, state_timeout_s=0.2))
    # The callback just ran, but the source sample sat in DDS for 500 ms.
    feedback(node, ros)
    node.now_ns += 500_000_000
    node._reset_complete = reset_complete
    if reset_complete:
        node._native_actions = np.zeros((1, 16))
    node._control_tick()
    assert "joint feedback source stamp is stale" in node.fault
    assert all(not pub.messages for pub in node.publishers.values())


def test_queued_feedback_cannot_reseed_limiter(config, ros):
    node = ros.create(config(enable_control=True, state_timeout_s=0.2))
    feedback(node, ros)
    node.now_ns += 500_000_000
    node._reset_complete = True
    node._future = Future()
    node._future.set_result((np.zeros((8, 16)), 0.01))
    node._inference_tick()
    assert "joint feedback source stamp is stale" in node.fault
    assert node.limiter.previous_command is None
    assert node._native_actions is None


def test_trimmed_jump_reports_joint_and_raw_prediction(config, ros):
    node = ros.create(config(enable_control=True))
    use_limits(node, first_point_jump_rad=0.3)
    feedback(node, ros)
    q = np.asarray(DEFAULT_JOINT_POSITIONS)
    actions = np.tile(np.r_[q[:7], 0, q[7:14], 0], (12, 1))
    actions[7:, 12] += 0.324  # Fifth left arm joint, after right gripper.
    node._reset_complete = True
    node._future = Future()
    node._future.set_result((actions, 0.235))
    node._inference_tick()
    assert "first action jumps 0.324000" in node.fault
    assert "joint=Joint5_L" in node.fault
    assert f"target_rad={q[11] + 0.324:.6f}" in node.fault
    assert f"feedback_rad={q[11]:.6f}" in node.fault
    assert "response_index=7 raw_first_max_delta_rad=0.000000" in node.fault
    assert node._native_actions is None
    assert all(not pub.messages for pub in node.publishers.values())


class TestDaggerBoundary:
    @pytest.mark.parametrize(
        ("latency", "camera_timeout", "accepted"),
        [(0.24498, 1.0, True), (0.45, 1.0, False), (0.24498, 0.2, False)],
    )
    def test_first_dagger_chunk_starts_from_feedback(
        self, config, ros, monkeypatch, latency, camera_timeout, accepted
    ):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
                camera_timeout_s=camera_timeout,
            )
        )
        use_limits(node, first_point_jump_rad=0.6)
        send_state(node, ros)
        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        node.now_ns += 1
        send_state(node, ros, "AUTO", 3)
        clock = time.monotonic() + 0.001
        monkeypatch.setattr(client.time, "monotonic", lambda: clock)
        node.now_ns += 1
        joints = np.array(DEFAULT_JOINT_POSITIONS)
        joints[3] = -0.717218
        msg = ros.Message()
        msg.name, msg.position = list(CONTROL_JOINT_NAMES), joints.tolist()
        msg.header.stamp = node.get_clock().now().to_msg()
        node._on_joints(msg)
        snapshot = tuple(
            TimedValue(node.now_ns, None, clock) for _ in range(3)
        )
        monkeypatch.setattr(
            node.observations,
            "synchronized",
            lambda: (snapshot + (np.eye(4), np.eye(4)), {}),
        )
        monkeypatch.setattr(client, "_build_request", lambda *args: ({}, {}))
        actions = np.tile(np.r_[joints[:7], 0, joints[7:14], 0], (12, 1))
        actions[:7, 3] -= 0.440730
        actions[7:, 3] = -1.337241
        monkeypatch.setattr(
            node, "_request_inference", lambda *args: (actions, latency)
        )
        node._inference_tick()
        node._future.result(timeout=1)
        node._control_tick()
        assert all(not pub.messages for pub in node.publishers.values())
        clock += latency
        node.now_ns += round(latency * 1e9)
        msg.header.stamp = node.get_clock().now().to_msg()
        node._on_joints(msg)
        node._inference_tick()
        node._control_tick()
        assert node.fault is None
        if accepted:
            # Seven elapsed intervals shorten the tail. Point zero is first.
            np.testing.assert_array_equal(node._native_actions, actions[:5])
            output = node.publishers[
                node.config.robot_profile.joint_command
            ].messages
            step = (
                node.motion_limits.max_arm_acceleration_rad_s2
                / node.config.control_hz**2
            )
            assert output[0].position[3] == pytest.approx(joints[3] - step)
        else:
            assert node._native_actions is None
            assert all(not pub.messages for pub in node.publishers.values())

    def test_resume_jump_replans_from_fresh_frame_before_publishing(
        self, config, ros, monkeypatch
    ):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        use_limits(node, first_point_jump_rad=0.6)
        send_state(node, ros, "HOLD")
        node.now_ns += 1
        send_state(node, ros, "AUTO", 2)
        joints = np.array(DEFAULT_JOINT_POSITIONS)
        joints[3] = -0.717218
        msg = ros.Message()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name, msg.position = list(CONTROL_JOINT_NAMES), joints.tolist()
        node._on_joints(msg)
        safe = np.tile(np.r_[joints[:7], 0, joints[7:14], 0], (12, 1))
        rejected = safe.copy()
        rejected[:7, 3] -= 0.440730
        rejected[7:, 3] = -1.337241
        # A replan may fail even after earlier chunks in this grant executed.
        node._native_actions = safe.copy()
        node._latency_ewma = 0.245
        node._future_window = node._control_window
        node._future = Future()
        node._future.set_result((rejected, 0.24498))
        clock = time.monotonic()
        monkeypatch.setattr(client.time, "monotonic", lambda: clock)
        before_rejection = clock
        node._inference_tick()
        node._control_tick()
        assert node.fault is None and node._jump_rejections == 1
        assert node._native_actions is None
        assert all(not pub.messages for pub in node.publishers.values())

        built = []
        monkeypatch.setattr(
            client,
            "_build_request",
            lambda *args: built.append(args) or ({}, {}),
        )
        monkeypatch.setattr(
            node, "_request_inference", lambda *args: (safe, 0.01)
        )
        # A sensor may stamp a queued image slightly ahead of the ROS clock.
        stamp = node.now_ns + 1
        received = before_rejection
        monkeypatch.setattr(
            node.observations,
            "synchronized",
            lambda: (
                tuple(TimedValue(stamp, None, received) for _ in range(3))
                + (np.eye(4), np.eye(4)),
                {},
            ),
        )
        node._inference_tick()
        assert not built
        clock += 0.01
        received = clock
        stamp = node.now_ns
        node._inference_tick()
        assert not built
        stamp += 1
        node._inference_tick()
        node._future.result(timeout=1)
        assert built[0][4:6] == (None, 0)
        node._inference_tick()
        node._control_tick()
        assert node.fault is None and node._jump_rejections == 0
        assert node.publishers[
            node.config.robot_profile.joint_command
        ].messages

    def test_repeated_jumps_wait_for_a_new_hc_grant(self, config, ros):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        use_limits(node, first_point_jump_rad=2.0)
        send_state(node, ros)
        feedback(node, ros)
        q = np.array(DEFAULT_JOINT_POSITIONS)
        safe = np.tile(np.r_[q[:7], 0, q[7:14], 0], (12, 1))
        rejected = safe.copy()
        rejected[:, 3] += 2.5
        for _ in range(3):
            node._future_window = node._control_window
            node._future_observed_s = time.monotonic()
            node._future = Future()
            node._future.set_result((rejected, 0.01))
            node._inference_tick()
        node._gate.invalidate("inference_unavailable")
        node.now_ns += 1
        send_state(node, ros)  # New transport window, same HC grant.
        node._inference_tick()
        node._control_tick()
        assert node._inference_wait == "awaiting_new_auto_grant_after_jump"
        assert node.fault is None and node._future is None
        assert all(not pub.messages for pub in node.publishers.values())

        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        node.now_ns += 1
        send_state(node, ros, "AUTO", 3)
        node._future_window = node._control_window
        node._future_observed_s = time.monotonic()
        node._future = Future()
        node._future.set_result((safe, 0.01))
        node._inference_tick()
        node._control_tick()
        assert node.fault is None and node._jump_rejections == 0
        assert node.publishers[
            node.config.robot_profile.joint_command
        ].messages

    @pytest.mark.parametrize(
        "dagger_enabled,target,reason",
        [
            (False, 2.5, "first action jumps"),
            (True, np.nan, "must be finite"),
        ],
    )
    def test_other_faults_still_latch(
        self, config, ros, dagger_enabled, target, reason
    ):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        use_limits(node, first_point_jump_rad=2.0)
        send_state(node, ros, dagger_enabled=dagger_enabled)
        feedback(node, ros)
        q = np.array(DEFAULT_JOINT_POSITIONS)
        chunk = np.tile(np.r_[q[:7], 0, q[7:14], 0], (12, 1))
        chunk[:, 3] += target
        node._future_window = node._control_window
        node._future_observed_s = time.monotonic()
        node._future = Future()
        node._future.set_result((chunk, 0.01))
        node._inference_tick()
        assert reason in node.fault
        assert node._native_actions is None
        assert all(not pub.messages for pub in node.publishers.values())

    def test_pause_clears_both_blocks_and_no_fault_or_reset(self, config, ros):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        use_limits(node, first_point_jump_rad=2.0)
        send_state(node, ros)
        node._native_actions = np.ones((4, 16))
        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        node._control_tick()
        assert node._native_actions is None
        assert node._reset_complete and node.fault is None
        assert all(not pub.messages for pub in node.publishers.values())

    def test_old_future_cannot_refill_after_resume(self, config, ros):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        old = node._control_window
        node._future = Future()
        node._future_window = old
        old_future = node._future
        old_future.set_running_or_notify_cancel()
        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        node.now_ns += 1
        send_state(node, ros, "AUTO", 3)
        old_future.set_result((np.zeros((64, 16)), 0.01))
        node._inference_tick()
        assert node._native_actions is None
        assert node.fault is None

    @pytest.mark.parametrize("outcome", ["result", "error", "inflight"])
    def test_takeover_runs_suppressed_preview_and_resume_starts_fresh(
        self, config, ros, monkeypatch, outcome
    ):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        old_future = Future()
        old_future.set_running_or_notify_cancel()
        node._future = old_future
        node._future_window = node._control_window
        node._native_actions = np.ones((64, 16))
        node._latency_ewma = 1.0
        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        assert node._future is old_future
        assert node._native_actions is None
        assert node._latency_ewma is None

        preview_snapshot = tuple(
            TimedValue(node.now_ns, b"preview", time.monotonic())
            for _ in range(3)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (preview_snapshot, {})
        )
        preview_built = []
        preview_forms = []
        monkeypatch.setattr(
            client,
            "_build_request",
            lambda *args: preview_built.append(args) or ({}, {}),
        )
        monkeypatch.setattr(
            node,
            "_request_inference",
            lambda files, form: preview_forms.append(form) or (None, 0.01),
        )
        node._inference_tick()
        node._discard_future.result(timeout=1)
        assert preview_built[0][4:6] == (None, 0)
        assert preview_forms[0]["control_window"] == node._control_window
        assert node._native_actions is None

        node.now_ns += 1
        send_state(node, ros, "AUTO", 3)
        if outcome == "inflight":
            node._inference_tick()
            assert node._inference_wait == "inference_inflight"
            old_future.set_result((np.ones((64, 16)), 0.01))
        elif outcome == "error":
            old_future.set_exception(RuntimeError("obsolete failure"))
        else:
            old_future.set_result((np.ones((64, 16)), 0.01))
        node._gate.resume_started -= 0.001
        snapshot = tuple(
            TimedValue(node.now_ns + 1, None, time.monotonic())
            for _ in range(3)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        built = []
        monkeypatch.setattr(
            client,
            "_build_request",
            lambda *args: built.append(args) or ({}, {}),
        )
        monkeypatch.setattr(
            node, "_request_inference", lambda *args: (None, 0.01)
        )
        node._inference_tick()
        node._future.result(timeout=1)
        assert built[0][4:6] == (None, 0)
        assert node._native_actions is None
        assert node.fault is None

    def test_old_joint_sample_cannot_form_resume_first_request(
        self, config, ros, monkeypatch
    ):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        recent = time.monotonic()
        snapshot = (
            TimedValue(node.now_ns + 1, b"rgb", recent),
            TimedValue(node.now_ns + 1, b"depth", recent),
            TimedValue(node.now_ns - 1, np.zeros(17), recent),
            np.eye(4),
            np.eye(4),
        )
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        monkeypatch.setattr(
            client,
            "_build_request",
            lambda *args: pytest.fail("old sample submitted"),
        )
        node._inference_tick()
        assert node._future is None

    def test_closed_gate_prevents_initial_reset(self, config, ros):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        use_limits(node, first_point_jump_rad=2.0)
        node._reset_complete = False
        feedback(node, ros)
        node._control_tick()
        assert all(not pub.messages for pub in node.publishers.values())

    def test_inference_disconnect_rotates_window_without_reset(
        self, config, ros
    ):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        old = node._control_window
        node._native_actions = np.zeros((64, 16))
        node._future_window = old
        node._future = Future()
        node._future.set_exception(client.requests.ConnectionError("offline"))
        node._inference_tick()
        assert node.fault is None
        assert node._control_window != old
        assert node._native_actions is None
        assert node._reset_complete
        node.now_ns += 1
        send_state(node, ros, "AUTO", 2)
        assert node._gate.snapshot()["allowed"]

    def test_resume_waits_for_new_camera_without_fault(
        self, config, ros, monkeypatch
    ):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        snapshot = tuple(
            TimedValue(node.now_ns - 1, b"image", time.monotonic() - 5)
            for _ in range(3)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        node._inference_tick()
        assert node.fault is None and node._future is None

    def test_first_resume_request_has_no_old_rtc_or_delay(
        self, config, ros, monkeypatch
    ):
        node = ros.create(config(enable_dagger=True, control_token="x" * 16))
        send_state(node, ros)
        node._native_actions = np.zeros((64, 16))
        node._latency_ewma = 1
        node.now_ns += 1
        send_state(node, ros, "HOLD", 2)
        node.now_ns += 1
        send_state(node, ros, "AUTO", 3)
        node._gate.resume_started -= 0.001
        snapshot = tuple(
            TimedValue(node.now_ns + 1, b"image", time.monotonic())
            for _ in range(3)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        built = []
        monkeypatch.setattr(
            client,
            "_build_request",
            lambda *args: built.append(args) or ({}, {}),
        )
        monkeypatch.setattr(
            node, "_request_inference", lambda *args: (None, 0.01)
        )
        node._inference_tick()
        node._future.result(timeout=1)
        assert built[0][4:6] == (None, 0)
        assert built[0][2:4] == (0.0, 0.0)

    def test_permission_is_rechecked_at_final_publication(
        self, config, ros, monkeypatch
    ):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        use_limits(node, first_point_jump_rad=2.0)
        send_state(node, ros)
        feedback(node, ros)
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node.limiter.reset(q[:14])
        node._native_actions = np.r_[q[:7], 0, q[7:14], 0][None, :]

        def revoke_while_preparing(*args, **kwargs):
            node._gate.invalidate("pause")
            return q[:14]

        monkeypatch.setattr(
            client.ArmCommandLimiter, "step", revoke_while_preparing
        )
        node._control_tick()
        assert node.fault is None
        assert node._native_actions is None
        assert all(not pub.messages for pub in node.publishers.values())

    @pytest.mark.parametrize("dagger", [False, True])
    def test_hands_publish_and_feed_inference_without_feedback(
        self, config, ros, monkeypatch, dagger
    ):
        cv2 = pytest.importorskip("cv2")
        cfg = config(
            enable_dagger=dagger,
            control_token="x" * 16 if dagger else "",
            enable_control=True,
        )
        node = ros.create(cfg)
        assert "/observation/hands/joint_states" not in node.subscriptions
        if dagger:
            send_state(node, ros)
        node.now_ns += 1
        feedback(node, ros)
        node._reset_complete = True
        q = np.asarray(DEFAULT_JOINT_POSITIONS)
        node.limiter.reset(q[:14])
        node._native_actions = np.r_[q[:7], 0.4, q[7:14], 0.6][None, :]
        window = node._control_window
        node._control_tick()
        assert all(len(pub.messages) == 1 for pub in node.publishers.values())
        if dagger:
            assert node._gate.allows(window)
            node._gate.resume_started -= 0.001
        assert node.fault is None

        color_ok, color = cv2.imencode(".jpg", np.zeros((4, 6, 3), np.uint8))
        depth_ok, depth = cv2.imencode(
            ".png", np.full((4, 6), 1500, np.uint16)
        )
        assert color_ok and depth_ok
        now = time.monotonic()
        stamp_ns = node.now_ns
        snapshot = tuple(
            TimedValue(stamp_ns, value, now)
            for value in (color.tobytes(), depth.tobytes(), q)
        ) + (np.eye(4), np.eye(4))
        monkeypatch.setattr(
            node.observations, "synchronized", lambda: (snapshot, {})
        )
        actions = np.tile(np.r_[q[:7], 0.8, q[7:14], 0.2], (64, 1))

        def infer(url, *, files, data, timeout, headers):
            endpoint = "/hc_tj_async/v2" if dagger else "/hc_tj_async/v1"
            assert url.endswith(endpoint)
            state = np.load(
                BytesIO(files["current_state"][1]), allow_pickle=False
            )
            np.testing.assert_allclose(state[[7, 15]], [0.4, 0.6])
            payload = dict(
                actions=actions.tolist(),
                joint_names=list(client.HC_TJ_JOINT_NAMES),
                action_hz=30,
                action_horizon=64,
                inference_ms=1.0,
            )
            if dagger:
                assert headers["Authorization"] == f"Bearer {'x' * 16}"
                assert data["control_window"] == window
                payload.update(
                    status="ok",
                    actions_allowed=True,
                    control_window=data["control_window"],
                    control_server=data["control_server"],
                )
            return SimpleNamespace(ok=True, json=lambda: payload)

        monkeypatch.setattr(client.requests, "post", infer)
        node._inference_tick()
        node._future.result(timeout=1)
        node._inference_tick()
        assert node.fault is None
        node._control_tick()
        for topic, label in (
            (cfg.robot_profile.right_hand, 1.0),
            (cfg.robot_profile.left_hand, 0.0),
        ):
            hand = node.publishers[topic].messages[-1]
            assert hand.name[-1] == "gripper_bin"
            assert hand.position[-1] == label

    def test_ownership_topic_override_binds_subscription(self, config, ros):
        ownership_topic = "/custom_test/ownership"
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                ownership_topic=ownership_topic,
            )
        )
        assert ownership_topic in node.subscriptions
        assert "/status/control/ownership" not in node.subscriptions


class TestCommandLine:
    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {
                "enable_control": True,
                "enable_dagger": True,
                "control_token": "x" * 16,
                "ownership_topic": "/custom/control/ownership",
                "allow_competing_publishers": True,
                "inference_hz": 6.0,
                "control_hz": 50.0,
                "request_timeout_s": 10.0,
                "camera_timeout_s": 2.0,
                "state_timeout_s": 0.5,
            },
        ],
    )
    def test_cli_matches_config(self, config, monkeypatch, overrides):
        expected = config(**overrides)
        for env_key in (
            "HC_TJ_CONTROL_TOKEN",
            "HC_TJ_GATEWAY_TOKEN",
            "HC_TJ_INFERENCE_HZ",
            "HC_TJ_CONTROL_HZ",
            "HC_TJ_STATE_TIMEOUT_S",
        ):
            monkeypatch.delenv(env_key, raising=False)
        argv = [
            "client",
            "--server-url",
            expected.server_url,
            "--instruction",
            expected.instruction,
            "--urdf-path",
            str(expected.urdf_path),
            "--depth-units-per-meter",
            str(expected.depth_units_per_meter),
        ]
        for name, value in overrides.items():
            argv.append("--" + name.replace("_", "-"))
            if value is not True:
                argv.append(str(value))
        monkeypatch.setattr(sys, "argv", argv)
        assert client._parse_args() == expected

    def test_environment_defaults_and_cli_precedence(
        self, config, monkeypatch
    ):
        expected = config(
            enable_dagger=True,
            control_token="e" * 16,
            inference_hz=12.0,
            state_timeout_s=0.45,
        )
        monkeypatch.setenv("HC_TJ_GATEWAY_TOKEN", "g" * 16)
        monkeypatch.setenv("HC_TJ_CONTROL_TOKEN", expected.control_token)
        monkeypatch.setenv("HC_TJ_INFERENCE_HZ", "12.0")
        monkeypatch.setenv("HC_TJ_STATE_TIMEOUT_S", "0.45")
        argv = [
            "client",
            "--server-url",
            expected.server_url,
            "--instruction",
            expected.instruction,
            "--urdf-path",
            str(expected.urdf_path),
            "--depth-units-per-meter",
            str(expected.depth_units_per_meter),
            "--enable-dagger",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        assert client._parse_args() == expected
        argv.extend(
            [
                "--control-token",
                "c" * 16,
                "--inference-hz",
                "10.0",
                "--state-timeout-s",
                "0.8",
            ]
        )
        assert client._parse_args() == config(
            enable_dagger=True,
            control_token="c" * 16,
            inference_hz=10.0,
            state_timeout_s=0.8,
        )
        # Protection limits belong to the downstream HC control service.
        for removed_flag in (
            "--first-point-jump-rad",
            "--max-target-error-rad",
            "--max-arm-velocity-rad-s",
            "--max-arm-acceleration-rad-s2",
        ):
            monkeypatch.setattr(sys, "argv", [*argv, removed_flag, "0.5"])
            with pytest.raises(SystemExit):
                client._parse_args()


class TestDownstreamMotionLimits:
    def test_dagger_blocks_output_until_complete_ownership_limits(
        self, config, ros
    ):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        assert node.motion_limits is None
        send_state(node, ros, "AUTO", 1, motion_limits=False)
        assert node.motion_limits is None
        assert not node._window_allowed(node._control_window)
        node._control_tick()
        assert node._control_wait == "awaiting_robot_motion_limits"
        assert all(not pub.messages for pub in node.publishers.values())

        node.now_ns += 1
        partial = dict(DEFAULT_TEST_MOTION_LIMITS)
        del partial["max_target_error_rad"]
        send_state(node, ros, "AUTO", 2, motion_limits=partial)
        assert node.motion_limits is None
        assert not node._window_allowed(node._control_window)

        node.now_ns += 1
        broadcast = {
            "first_point_jump_rad": 0.5,
            "max_target_error_rad": 0.2,
            "max_arm_velocity_rad_s": 2.0,
            "max_arm_acceleration_rad_s2": 1.5,
        }
        send_state(node, ros, "AUTO", 3, motion_limits=broadcast)
        assert node.motion_limits.as_dict() == broadcast
        assert node._motion_limits_source == "robot_ownership"
        assert node._window_allowed(node._control_window)
        assert node._tracking_limit_rad == pytest.approx(0.2)
        assert node.limiter.max_velocity_rad_s == pytest.approx(2.0)
        assert node.limiter.max_acceleration_rad_s2 == pytest.approx(1.5)

    def test_ownership_limit_updates_apply_mid_session(self, config, ros):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        send_state(node, ros)
        assert node.limiter.max_velocity_rad_s == pytest.approx(3.0)
        node.now_ns += 1
        send_state(
            node,
            ros,
            motion_limits={
                **DEFAULT_TEST_MOTION_LIMITS,
                "max_arm_velocity_rad_s": 0.5,
            },
        )
        assert node.limiter.max_velocity_rad_s == pytest.approx(0.5)
        # A later snapshot without the field keeps the last complete set.
        node.now_ns += 1
        send_state(node, ros, motion_limits=False)
        assert node.limiter.max_velocity_rad_s == pytest.approx(0.5)

    def test_invalid_ownership_limits_close_the_gate(self, config, ros):
        node = ros.create(
            config(
                enable_dagger=True,
                control_token="x" * 16,
                enable_control=True,
            )
        )
        send_state(node, ros)
        assert node._gate.state()["allowed"]
        node.now_ns += 1
        send_state(
            node,
            ros,
            motion_limits={
                **DEFAULT_TEST_MOTION_LIMITS,
                "max_arm_velocity_rad_s": -1.0,
            },
        )
        assert not node._gate.state()["allowed"]
        assert node.limiter.max_velocity_rad_s == pytest.approx(3.0)

    def test_without_downstream_service_offline_limits_apply(
        self, config, ros
    ):
        node = ros.create(config(enable_control=True))
        assert node.motion_limits == client.OFFLINE_MOTION_LIMITS
        assert node._window_allowed("")
        # Tracking protection is DAgger-only, as before the merge.
        assert node._tracking_limit_rad is None
        assert node.limiter.max_velocity_rad_s == pytest.approx(10.0)
        assert node.limiter.max_acceleration_rad_s2 == pytest.approx(3.0)
        use_limits(node, first_point_jump_rad=1.0)
        assert node.motion_limits.first_point_jump_rad == 1.0
        assert node._tracking_limit_rad is None

    def test_motion_limits_reject_invalid_values(self):
        with pytest.raises(ValueError, match="max_arm_velocity_rad_s"):
            client.MotionLimits(
                **{
                    **DEFAULT_TEST_MOTION_LIMITS,
                    "max_arm_velocity_rad_s": float("nan"),
                }
            )
        with pytest.raises(ValueError, match="first_point_jump_rad"):
            client.MotionLimits(
                **{**DEFAULT_TEST_MOTION_LIMITS, "first_point_jump_rad": True}
            )


class TestX1LRealMultiCameraAndWaist:
    def test_x1l_16dof_syncs_three_cameras_and_holds_measured_waist(
        self, config, ros, monkeypatch
    ):
        cv2 = pytest.importorskip("cv2")
        profile = client.LIVE_ROBOT_PROFILES["X1L_REAL"]
        cfg = config(
            enable_control=True,
            enable_dagger=True,
            control_token="x" * 16,
            robot_profile=profile,
            urdf_path=profile.urdf,
        )
        node = ros.create(cfg)
        send_state(node, ros)
        node._gate.resume_started -= 0.001
        node.now_ns += 1_000_000

        color_ok, color = cv2.imencode(".jpg", np.zeros((4, 6, 3), np.uint8))
        depth_ok, depth = cv2.imencode(
            ".png", np.full((4, 6), 1200, np.uint16)
        )
        assert color_ok and depth_ok

        measured_joints = np.zeros(18, dtype=np.float64)
        measured_joints[14:] = [0.05, -0.12, 0.21, -0.08]
        joint_msg = ros.Message()
        joint_msg.header.stamp = node.get_clock().now().to_msg()
        joint_msg.name = list(profile.control_joints)
        joint_msg.position = measured_joints.tolist()
        node._on_joints(joint_msg)
        node.limiter.reset(measured_joints[:14])

        for cam in profile.cameras:
            info_msg = ros.Message()
            info_msg.width = 6
            info_msg.height = 4
            info_msg.k = [500.0, 0.0, 3.0, 0.0, 500.0, 2.0, 0.0, 0.0, 1.0]
            info_msg.d = [0.0] * 5
            node.subscriptions[cam.calibration][1](info_msg)

            tf_msg = ros.Message()
            tf_msg.header = SimpleNamespace(
                stamp=node.get_clock().now().to_msg(),
                frame_id="base_link",
            )
            tf_msg.child_frame_id = f"{cam.column}_optical"
            tf_msg.transform = SimpleNamespace(
                translation=SimpleNamespace(x=0.1, y=0.2, z=0.9),
                rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
            node.subscriptions[cam.extrinsics][1](tf_msg)

            c_msg = ros.Message()
            c_msg.header.stamp = node.get_clock().now().to_msg()
            c_msg.data = color.tobytes()
            node.subscriptions[cam.color][1](c_msg)

            d_msg = ros.Message()
            d_msg.header.stamp = node.get_clock().now().to_msg()
            d_msg.data = depth.tobytes()
            node.subscriptions[cam.depth][1](d_msg)

        actions = np.zeros((64, 16), dtype=np.float64)
        actions[:, 7] = 0.9
        actions[:, 15] = 0.1
        captured = {}

        def infer(url, *, files, data, timeout, headers):
            captured["files"] = set(files)
            captured["data"] = dict(data)
            fk_state = np.load(
                BytesIO(files["fk_joint_state"][1]), allow_pickle=False
            )
            np.testing.assert_allclose(fk_state, [0.05, -0.12, 0.21, -0.08])
            return SimpleNamespace(
                ok=True,
                json=lambda: dict(
                    status="ok",
                    actions_allowed=True,
                    control_window=data["control_window"],
                    control_server=data["control_server"],
                    actions=actions.tolist(),
                    joint_names=list(cfg.model_joint_names),
                    action_hz=30,
                    action_horizon=64,
                    inference_ms=1.0,
                ),
            )

        monkeypatch.setattr(client.requests, "post", infer)
        node._inference_tick()
        node._future.result(timeout=1)
        node._inference_tick()
        assert node.fault is None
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
        }.issubset(captured["files"])
        assert json.loads(captured["data"]["camera_names"]) == [
            "head",
            "left_wrist",
            "right_wrist",
        ]

        node._control_tick()
        cmd = node.publishers["/hc_teleop/joint_cmd"].messages[-1]
        assert cmd.name == list(profile.control_joints)
        np.testing.assert_allclose(
            cmd.position[14:], [0.05, -0.12, 0.21, -0.08]
        )
        right_hand = node.publishers[
            "/hc_teleop/joint_cmd_finger_right"
        ].messages[-1]
        left_hand = node.publishers[
            "/hc_teleop/joint_cmd_finger_left"
        ].messages[-1]
        assert len(right_hand.name) == 11
        assert right_hand.name[-1] == "gripper_bin"
        assert right_hand.position[-1] == 1.0
        assert left_hand.position[-1] == 0.0

    def test_x1l_20dof_limits_predicted_waist_targets(self, config, ros):
        profile = client.LIVE_ROBOT_PROFILES["X1L_REAL"]
        cfg = config(
            enable_control=True,
            enable_dagger=True,
            control_token="x" * 16,
            robot_profile=profile,
            urdf_path=profile.urdf,
            predict_waist=True,
        )
        assert len(cfg.model_joint_names) == 20
        assert cfg.fk_joint_names == ()
        node = ros.create(cfg)
        send_state(node, ros)
        assert node.limiter.dim == 18

        measured_joints = np.zeros(18, dtype=np.float64)
        joint_msg = ros.Message()
        joint_msg.header.stamp = node.get_clock().now().to_msg()
        joint_msg.name = list(profile.control_joints)
        joint_msg.position = measured_joints.tolist()
        node._on_joints(joint_msg)
        node.limiter.reset(measured_joints)

        waist_target = np.asarray([0.11, -0.22, 0.33, -0.15])
        actions = np.zeros((64, 20), dtype=np.float64)
        actions[:, 16:] = waist_target
        node._native_actions = actions
        node._native_started = time.monotonic()
        node._control_tick()

        cmd = node.publishers["/hc_teleop/joint_cmd"].messages[-1]
        assert cmd.name == list(profile.control_joints)
        waist_cmd = np.asarray(cmd.position[14:])
        # Waist targets pass through the rate limiter like the arms.
        step = node.motion_limits.max_arm_velocity_rad_s / cfg.control_hz
        assert np.all(np.abs(waist_cmd) <= step + 1e-9)
        assert np.all(np.sign(waist_cmd) == np.sign(waist_target))

    def test_x1_profile_cannot_predict_waist(self, config):
        with pytest.raises(ValueError, match="cannot predict the waist"):
            config(predict_waist=True)
