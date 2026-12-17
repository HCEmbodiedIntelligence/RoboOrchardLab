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

"""Replay one converted HC-TJ RODataset episode through the robot URDF.

The dataset is a name registered in ``config_hc_tj_ro_dataset`` /
``config_hc_tj_task_progress_dataset``. Robot data (URDF, waist pose, hand
joints) comes from the configured ``hc_tj_mcap_profiles`` profile. Episode
indices count across all expanded dataset paths, like training/validation.

Hand values are closures: 0 opens and 1 closes. A ``*_ban`` URDF joint maps
open/closed to its upper/lower limit; OmniHand URDFs use ``hand_command``.

Example:

.. code-block:: bash

   conda run -n holobrain python \\
     projects/holobrain/scripts/replay_hc_tj_mcap_urdf.py hc_tj \\
     --episode-index 0 --source actions --loop
"""

from __future__ import annotations
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

# Importing hc_tj_mcap_profiles puts the repository root on sys.path.
from hc_tj_mcap_profiles import (  # noqa: E402
    ARM_JOINT_NAMES,
    CONFIG_ROBOT_PROFILES,
    RobotProfile,
)

from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    hand_command,
)

__all__ = ["main"]

DEFAULT_DATASET = "hc_tj"
COLUMNS = ("actions", "joints")


@dataclass(frozen=True, slots=True)
class JointStream:
    """Time-sorted joint positions of one column in one episode."""

    timestamps_ns: np.ndarray  # (N,) int64
    positions: np.ndarray  # (N, J) float64

    def nearest(self, timestamp_ns: int) -> np.ndarray:
        """Return the position closest in time; ties pick the earlier."""
        times = self.timestamps_ns
        index = int(np.searchsorted(times, timestamp_ns))
        if index == len(times) or (
            index > 0
            and timestamp_ns - times[index - 1] <= times[index] - timestamp_ns
        ):
            index -= 1
        return self.positions[index]

    @property
    def duration_ns(self) -> int:
        return int(self.timestamps_ns[-1] - self.timestamps_ns[0])


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Dataset paths plus the robot profile and joints used to replay."""

    paths: list[str]
    profile: RobotProfile
    joint_names: tuple[str, ...]


def main() -> None:
    """Load one episode, print its summary, and render the replay."""
    args = _parse_args()
    spec = _resolve_dataset(args.dataset)
    path, local_index, count, streams = _load_episode(spec, args.episode_index)
    _print_summary(spec, path, local_index, count, args, streams)
    if not args.no_gui:
        _replay(spec, streams[args.source], args)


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
        "--episode-index",
        type=int,
        default=0,
        help="Episode index across all dataset paths (default: 0).",
    )
    parser.add_argument(
        "--source",
        choices=COLUMNS,
        default="actions",
        help="Column that drives the robot (default: actions).",
    )
    parser.add_argument(
        "--playback-rate",
        type=float,
        default=1.0,
        help="Replay speed multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--loop", action="store_true", help="Replay until the viewer closes."
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Only load, validate, and summarize the episode.",
    )
    args = parser.parse_args()
    if args.episode_index < 0:
        parser.error("--episode-index must be non-negative")
    if args.playback_rate <= 0:
        parser.error("--playback-rate must be positive")
    return args


def _resolve_dataset(dataset: str) -> DatasetSpec:
    """Resolve a registered config name into paths, profile, and joints."""
    # Config modules need torch/pytorch_kinematics, so import them lazily.
    import config_hc_tj_ro_dataset as ro_config
    import config_hc_tj_task_progress_dataset as progress_config
    import config_x1l_dataset as x1l_config

    registry = {
        **ro_config.dataset_config,
        **progress_config.dataset_config,
        **x1l_config.dataset_config,
    }
    if dataset not in registry:
        raise ValueError(
            f"Unknown dataset {dataset!r}; available: {sorted(registry)}"
        )
    entry = registry[dataset]
    paths = ro_config._expand_ro_data_paths(entry["data_paths"])
    if not paths:
        raise FileNotFoundError(f"No RODataset under {entry['data_paths']}")
    profile = CONFIG_ROBOT_PROFILES[entry["robot_type"]]
    replay_joints = (
        *tuple(entry["joint_names"]),
        *tuple(entry.get("fk_joint_names", ())),
    )
    return DatasetSpec(paths, profile, replay_joints)


def _load_episode(
    spec: DatasetSpec, episode_index: int
) -> tuple[str, int, int, dict[str, JointStream]]:
    """Return path, local index, episode count, and streams of one episode.

    Episodes are numbered in path order and metadata order, matching
    ``HcTjRODataset`` and ``validation_episode_indices``.
    """
    from robo_orchard_lab.dataset.robot import RODataset
    from robo_orchard_lab.dataset.robot.db_orm import Episode

    episodes = []
    for path in spec.paths:
        dataset = RODataset(path)
        episodes += [
            (path, dataset, ep) for ep in dataset.iterate_meta(Episode)
        ]
    if episode_index >= len(episodes):
        raise ValueError(
            f"Episode index {episode_index} is outside [0, {len(episodes)})"
        )
    path, dataset, episode = episodes[episode_index]
    begin = episode.dataset_begin_index
    end = begin + episode.frame_num
    if begin < 0 or episode.frame_num <= 0 or end > len(dataset):
        raise ValueError(
            f"{path}: invalid episode frame range [{begin}, {end})"
        )
    rows = dataset.select_columns(list(COLUMNS))[begin:end]
    if set(rows["episode_index"]) != {episode.index}:
        raise ValueError(f"{path}: rows [{begin}, {end}) mix episodes")
    streams = {
        column: _to_stream(rows[column], spec.joint_names, column)
        for column in COLUMNS
    }
    return path, episode.index, len(episodes), streams


def _to_stream(
    states: list[Any], joint_names: tuple[str, ...], column: str
) -> JointStream:
    """Select ``joint_names`` by name from 1-row ``BatchJointsState`` rows."""
    names = list(states[0].names)
    missing = set(joint_names) - set(names)
    if missing or any(list(state.names) != names for state in states):
        raise ValueError(
            f"{column} joint names {names} are inconsistent or miss "
            f"{sorted(missing)}"
        )
    columns = [names.index(name) for name in joint_names]
    positions = np.stack(
        [np.asarray(state.position, dtype=np.float64)[0] for state in states]
    )[:, columns]
    timestamps = np.asarray(
        [int(state.timestamps[0]) for state in states], dtype=np.int64
    )
    if not np.all(np.isfinite(positions)) or np.any(timestamps <= 0):
        raise ValueError(f"{column} has non-finite values or bad timestamps")
    order = np.argsort(timestamps, kind="stable")
    return JointStream(timestamps[order], positions[order])


def _print_summary(
    spec: DatasetSpec,
    path: str,
    local_index: int,
    count: int,
    args: argparse.Namespace,
    streams: dict[str, JointStream],
) -> None:
    actions, joints = streams["actions"], streams["joints"]
    first_error = actions.positions[0] - joints.nearest(
        actions.timestamps_ns[0]
    )
    print(f"dataset: {args.dataset}")
    print(f"RODataset: {path} (local episode {local_index})")
    print(f"robot profile: {spec.profile.name}")
    print(f"URDF: {spec.profile.urdf}")
    print(f"episode: {args.episode_index} of {count}")
    print(f"actions samples: {len(actions.timestamps_ns)}")
    print(f"joints samples: {len(joints.timestamps_ns)}")
    print(f"actions duration: {actions.duration_ns / 1e9:.3f} s")
    print(f"initial max |actions - joints|: {np.abs(first_error).max():.4f}")
    print("joint order:", ", ".join(spec.joint_names))


def _urdf_config_fn(
    robot: Any, profile: RobotProfile, joint_names: tuple[str, ...]
) -> Callable[[np.ndarray], dict[str, float]]:
    """Build a mapper from one dataset row to a URDF joint configuration.

    Non-arm control joints (the waist) stay at the profile default pose;
    without defaults they keep the URDF zero configuration.
    """
    actuated = set(robot.actuated_joint_names)
    fixed = {}
    if profile.default_joint_positions is not None:
        fixed = {
            name: position
            for name, position in zip(
                profile.control_joints,
                profile.default_joint_positions,
                strict=True,
            )
            if name not in ARM_JOINT_NAMES
        }
    body_joints = [
        name
        for name in joint_names
        if name in ARM_JOINT_NAMES or name in profile.waist_joints
    ]
    missing = (set(body_joints) | fixed.keys()) - actuated
    if missing:
        raise ValueError(f"URDF is missing replay joints: {sorted(missing)}")
    hands = [
        (side, name)
        for side, name in (
            ("right", profile.right_hand_joint),
            ("left", profile.left_hand_joint),
        )
        if name in joint_names
    ]
    for side, name in hands:
        if name not in actuated and not (
            set(hand_command(side, 0.0)[0]) <= actuated
        ):
            print(f"warning: URDF has no {side} hand joints; not shown")

    def hand_config(side: str, name: str, closure: float) -> dict:
        if name in actuated:
            limit = robot.joint_map[name].limit
            return {name: limit.lower if closure >= 0.5 else limit.upper}
        names, positions = hand_command(side, closure)
        pairs = zip(names, positions, strict=True)
        return {n: float(p) for n, p in pairs if n in actuated}

    def to_config(position: np.ndarray) -> dict[str, float]:
        values = dict(zip(joint_names, position.tolist(), strict=True))
        config = {**fixed, **{name: values[name] for name in body_joints}}
        for side, name in hands:
            config.update(hand_config(side, name, values[name]))
        return config

    return to_config


def _replay(
    spec: DatasetSpec,
    stream: JointStream,
    args: argparse.Namespace,
) -> None:
    """Render ``stream`` in the yourdfpy viewer at the requested rate."""
    from yourdfpy import URDF

    robot = URDF.load(str(spec.profile.urdf), build_scene_graph=True)
    to_config = _urdf_config_fn(robot, spec.profile, spec.joint_names)
    start_ns = int(stream.timestamps_ns[0])
    duration_ns = max(stream.duration_ns, 1)
    wall_start = time.monotonic()
    print(f"Opening viewer driven by '{args.source}'; close it to exit.")

    def update_scene(_: Any) -> None:
        elapsed = int(
            (time.monotonic() - wall_start) * args.playback_rate * 1e9
        )
        elapsed = (
            elapsed % duration_ns if args.loop else min(elapsed, duration_ns)
        )
        robot.update_cfg(to_config(stream.nearest(start_ns + elapsed)))

    try:
        robot.show(callback=update_scene)
    except ModuleNotFoundError as error:
        if error.name == "pyglet":
            raise RuntimeError(
                "yourdfpy rendering needs pyglet: "
                "`conda run -n holobrain pip install 'pyglet<2'`."
            ) from error
        raise


if __name__ == "__main__":
    main()
