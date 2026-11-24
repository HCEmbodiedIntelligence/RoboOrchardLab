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

"""将配置的Holobrain RODatasets导出到兼容RECAP的LeRobot v2.1。.

在转换新数据集之前，编辑下面的DATASET_EPISODE_SUCCESS。在
从存储库根目录访问Holobrain环境，例如：

 python项目/holobrain/scripts/convert_arrow2recap.py \
 --config projects/holobrain/js/config_hc_tj_ro_dataset.py \
 --dataset-names hc_tj --output-dir /tmp/recap_data

配置必须使用`` data_paths``公开``dataset_config``条目，
``cam_names``; ``joint_names``可选，解析相对数据路径
针对工作目录，如在Holobrain数据集构建器中。每个选中的
条目将输出到 <output-dir>/<配置条目名>。缺少成功标记的条目会记录绿色
INFO 日志并跳过。现有目标永远不会被覆盖。

``state``是同帧测得的``关节.位置``; ``actions``是
同一帧命令的“actions.position "，以源联合顺序和单位表示。
训练转换、规范化、未来块和尾部填充不是
应用。第一个配置的RGB摄像头变为``图像``;其他摄像头
成为``<camera>_image``。原始编码的RGB字节嵌入在Parquet中，
因此，无需安装视频编码器或LeRobot进行转换。深度，
校准和运动学不在此导出的范围内。

保留所有帧，包括最后一帧。
frame_index/fps; source_timestamp_ns保留原始timestamp_min。
如果没有--fps，则使用第一次发作的四舍五入中位数频率。
图像统计遵循LeRobot的采样帧/通道约定。

转换后，切换到RLinf环境并从RLinf：：

 bash examples/offline_rl/advantage_labeling/recap/process/\
run_compute_returns.sh recap_compute_returns \
 'data.train_data_paths=[]' data.dataset_path=/tmp/recap_data/hc_tj \
 data.dataset_type=rollout

清除train_data_paths是必要的，因为RLinf的默认列表
优先于dataset_path。即使对于所有成功导出也使用rollout：sft
忽略is_success。脚本为所有输出打印等效命令。
"""

from __future__ import annotations
import argparse
import io
import json
import logging
import re
import shlex
import shutil
import sys
import tempfile
from contextlib import ExitStack
from glob import glob
from pathlib import Path
from typing import TYPE_CHECKING, Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image



if TYPE_CHECKING:
    from robo_orchard_lab.dataset.robot.dataset import RODataset
    from robo_orchard_lab.dataset.robot.db_orm import Episode

__all__ = ["main"]

# A config entry name takes precedence over a source directory basename.
# bool: label every episode in that entry/source explicitly.
# dict[int, bool]: label each episode; missing/extra IDs are errors.
# For config-name rules, IDs are zero-based ordinals across sorted source paths
# and ascending source Episode.index. For basename rules, IDs are the original
# source Episode.index (recorded in meta/conversion.json).
DATASET_EPISODE_SUCCESS: dict[str, bool | dict[int, bool]] = {
    "dev_test": True,
    # "hc_tj": True,                 # This entire config entry succeeded.
    # "mixed_dataset": {0: True, 1: False, 2: True},
}

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
_LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Convert selected config entries and print the RLinf return command.

    Skip entries without an entry-level rule or a full set of source rules.
    Print the return command only if at least one entry was converted.

    Outputs are published per config entry only after all its episodes and
    metadata have been written. On error, its temporary directory is removed;
    previously completed entries remain available. Source datasets are read
    through RODataset without training transforms or persistent upgrades.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dataset-names", nargs="+", help="Config entry names; default: all"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--fps",
        default=30,
        type=int,
        help="Positive integer FPS; default: infer per entry",
    )
    args = parser.parse_args()
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive")
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )
    sys.path.insert(0, str(_REPO_ROOT))
    from projects.holobrain.utils import load_config

    config = load_config(str(args.config.resolve()))
    entries = config.dataset_config
    if not isinstance(entries, dict) or not entries:
        raise ValueError(
            "config.dataset_config must be a non-empty dictionary"
        )
    names = args.dataset_names or list(entries)
    if len(set(names)) != len(names) or set(names) - entries.keys():
        raise ValueError(f"Duplicate or unknown dataset names: {names}")
    output_dir = args.output_dir.resolve()
    planned_outputs = []
    for name in names:
        entry = entries[name]
        paths, unmatched = _expand_paths(entry["data_paths"])
        if name not in DATASET_EPISODE_SUCCESS and (
            not paths
            or any(path.name not in DATASET_EPISODE_SUCCESS for path in paths)
        ):
            _LOGGER.info(
                "\033[32mSkipping dataset %s: missing rules in "
                "DATASET_EPISODE_SUCCESS\033[0m",
                name,
            )
            continue
        if unmatched:
            raise FileNotFoundError(f"No RODataset matched: {unmatched}")
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid output dataset name: {name!r}")
        destination = output_dir / name
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        planned_outputs.append((name, entry, paths, destination))

    if not planned_outputs:
        return
    outputs = []
    for name, entry, paths, destination in planned_outputs:
        _convert_dataset(name, entry, paths, destination, args.fps)
        outputs.append({"dataset_path": str(destination), "type": "rollout"})
    # Hydra requires bare dict keys. Preserve quoted path values through both
    # the caller's shell and the eval inside RLinf's wrapper.
    paths_override = (
        "["
        + ",".join(
            "{dataset_path:"
            + _hydra_quote(output["dataset_path"])
            + ",type:rollout}"
            for output in outputs
        )
        + "]"
    )
    override = "data.train_data_paths=" + shlex.quote(paths_override)
    print("\nIn the RLinf environment, from the RLinf repository, run:\n")
    print(
        "bash examples/offline_rl/advantage_labeling/recap/process/"
        "run_compute_returns.sh recap_compute_returns " + shlex.quote(override)
    )


def _expand_paths(patterns: list[str]) -> tuple[list[Path], list[str]]:
    """Return sorted, deduplicated RODataset roots and unmatched patterns."""
    if not isinstance(patterns, (list, tuple)) or not patterns:
        raise ValueError(
            "data_paths must be a non-empty list of local patterns"
        )
    roots = set()
    unmatched = []
    for pattern in patterns:
        matches = set()
        for match in glob(str(Path(pattern).expanduser()), recursive=True):
            path = Path(match)
            if (path / "state.json").is_file():
                matches.add(path.resolve())
            elif path.is_dir():
                matches.update(
                    p.parent.resolve() for p in path.rglob("state.json")
                )
        if not matches:
            unmatched.append(pattern)
        roots.update(matches)
    return sorted(roots), unmatched


def _labels(
    key: str, rule: bool | dict[int, bool], episode_ids: list[int]
) -> dict[int, bool]:
    """Require explicit boolean outcomes for the complete selected ID set."""
    if type(rule) is bool:
        return dict.fromkeys(episode_ids, rule)
    if not isinstance(rule, dict) or any(
        type(k) is not int or type(v) is not bool for k, v in rule.items()
    ):
        raise ValueError(f"{key}: expected bool or dict[int, bool] outcomes")
    if set(rule) != set(episode_ids):
        raise ValueError(
            f"{key}: missing labels {sorted(set(episode_ids) - rule.keys())}; "
            f"unknown episode labels {sorted(rule.keys() - set(episode_ids))}"
        )
    return rule


def _convert_dataset(
    name: str,
    entry: dict,
    paths: list[Path],
    destination: Path,
    fps: int | None,
) -> None:
    """Validate episodes and labels for selected roots and publish output."""
    from robo_orchard_lab.dataset.robot.dataset import RODataset
    from robo_orchard_lab.dataset.robot.db_orm import Episode

    cameras = entry["cam_names"]
    if (
        not isinstance(cameras, (list, tuple))
        or not cameras
        or any(not isinstance(c, str) or not c for c in cameras)
        or len(set(cameras)) != len(cameras)
    ):
        raise ValueError(f"{name}: cam_names must be non-empty unique strings")
    image_keys = ["image", *(f"{c}_image" for c in cameras[1:])]
    with ExitStack() as resources:
        sources = []
        for path in paths:
            source = RODataset(str(path))
            resources.callback(source.db_engine.dispose)
            episodes = list(source.iterate_meta(Episode))
            expected_start = 0
            for episode in episodes:
                if (
                    episode.dataset_begin_index != expected_start
                    or episode.frame_num <= 0
                ):
                    raise ValueError(
                        f"{path}: invalid episode bounds: {episode}"
                    )
                expected_start += episode.frame_num
            if not episodes or expected_start != len(source):
                raise ValueError(
                    f"{path}: episodes do not cover the source frames"
                )
            sources.append((path, source, episodes))
        total_episodes = sum(len(eps) for _, _, eps in sources)
        entry_labels = None
        if name in DATASET_EPISODE_SUCCESS:
            entry_labels = _labels(
                name,
                DATASET_EPISODE_SUCCESS[name],
                list(range(total_episodes)),
            )
        source_labels = {}
        if entry_labels is None:
            for path, _, episodes in sources:
                source_labels[path] = _labels(
                    path.name,
                    DATASET_EPISODE_SUCCESS[path.name],
                    [e.index for e in episodes],
                )

        first_source, first_episode = sources[0][1], sources[0][2][0]
        first = first_source[first_episode.dataset_begin_index]
        joint_names = list(entry.get("joint_names", first["joints"].names))
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError(
                f"{name}: joint_names must be non-empty and unique"
            )
        if fps is None:
            start = first_episode.dataset_begin_index
            timestamps = first_source.frame_dataset.select_columns(
                ["timestamp_min"]
            )[start : start + first_episode.frame_num]["timestamp_min"]
            deltas = np.diff(np.asarray(timestamps, dtype=np.int64))
            if len(deltas) == 0 or np.any(deltas <= 0):
                raise ValueError(f"{name}: cannot infer FPS; provide --fps")
            fps = round(1e9 / float(np.median(deltas)))
            if fps <= 0:
                raise ValueError(
                    f"{name}: invalid inferred FPS; provide --fps"
                )

        features = {
            "state": {
                "dtype": "float32",
                "shape": [len(joint_names)],
                "names": joint_names,
            },
            "actions": {
                "dtype": "float32",
                "shape": [len(joint_names)],
                "names": joint_names,
            },
        }
        for key, dtype in (
            ("timestamp", "float32"),
            ("frame_index", "int64"),
            ("episode_index", "int64"),
            ("index", "int64"),
            ("task_index", "int64"),
            ("source_timestamp_ns", "int64"),
            ("done", "bool"),
            ("is_success", "bool"),
        ):
            features[key] = {"dtype": dtype, "shape": [1], "names": None}
        for camera, key in zip(cameras, image_keys, strict=True):
            with Image.open(io.BytesIO(first[camera].sensor_data[0])) as image:
                features[key] = {
                    "dtype": "image",
                    "shape": [image.height, image.width, 3],
                    "names": ["height", "width", "channel"],
                }
        hf_features = datasets.Features(
            {
                key: datasets.Image()
                if ft["dtype"] == "image"
                else (
                    datasets.Sequence(
                        datasets.Value(ft["dtype"]), length=ft["shape"][0]
                    )
                    if key in ("state", "actions")
                    else datasets.Value(ft["dtype"])
                )
                for key, ft in features.items()
            }
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{name}-", dir=destination.parent)
        )
        try:
            meta = staging / "meta"
            meta.mkdir()
            tasks: dict[str, int] = {}
            all_stats = []
            provenance = []
            frame_offset = 0
            episode_index = 0
            for path, source, episodes in sources:
                columns = source.frame_dataset.select_columns(
                    [
                        "joints",
                        "actions",
                        *cameras,
                        "episode_index",
                        "frame_index",
                        "instruction_index",
                        "timestamp_min",
                    ]
                )
                for episode in episodes:
                    success = (
                        entry_labels[episode_index]
                        if entry_labels is not None
                        else source_labels[path][episode.index]
                    )
                    table, stats, episode_tasks = _convert_episode(
                        source,
                        columns,
                        episode,
                        episode_index,
                        frame_offset,
                        success,
                        cameras,
                        image_keys,
                        joint_names,
                        features,
                        hf_features,
                        tasks,
                        fps,
                    )
                    target = staging / _DATA_PATH.format(
                        episode_chunk=episode_index // 1000,
                        episode_index=episode_index,
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(table, target)
                    _append_jsonl(
                        meta / "episodes.jsonl",
                        {
                            "episode_index": episode_index,
                            "tasks": episode_tasks,
                            "length": episode.frame_num,
                            "is_success": success,
                        },
                    )
                    _append_jsonl(
                        meta / "episodes_stats.jsonl",
                        {
                            "episode_index": episode_index,
                            "stats": stats,
                        },
                    )
                    all_stats.append(stats)
                    provenance.append(
                        {
                            "episode_index": episode_index,
                            "source_path": str(path),
                            "source_episode_index": episode.index,
                            "source_begin_index": episode.dataset_begin_index,
                            "source_uuid": (episode.info or {}).get("uuid"),
                            "is_success": success,
                        }
                    )
                    frame_offset += episode.frame_num
                    episode_index += 1
                    _LOGGER.info(
                        "%s: episode %d/%d (%d frames, success=%s)",
                        name,
                        episode_index,
                        total_episodes,
                        episode.frame_num,
                        success,
                    )
            for task, task_index in tasks.items():
                _append_jsonl(
                    meta / "tasks.jsonl",
                    {"task_index": task_index, "task": task},
                )
            info = {
                "codebase_version": "v2.1",
                "robot_type": name,
                "fps": fps,
                "total_episodes": total_episodes,
                "total_frames": frame_offset,
                "total_tasks": len(tasks),
                "total_videos": 0,
                "total_chunks": (total_episodes + 999) // 1000,
                "chunks_size": 1000,
                "splits": {"train": f"0:{total_episodes}"},
                "data_path": _DATA_PATH,
                "video_path": None,
                "features": features,
            }
            for filename, content in (
                ("info.json", info),
                ("stats.json", _aggregate_stats(all_stats)),
                (
                    "conversion.json",
                    {"dataset_name": name, "episodes": provenance},
                ),
            ):
                (meta / filename).write_text(
                    json.dumps(content, indent=2, ensure_ascii=False)
                )
            if destination.exists():
                raise FileExistsError(f"Output already exists: {destination}")
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        _LOGGER.info(
            "Exported %s: %d episodes, %d frames, %d FPS",
            destination,
            total_episodes,
            frame_offset,
            fps,
        )


def _convert_episode(
    source: RODataset,
    columns: datasets.Dataset,
    episode: Episode,
    episode_index: int,
    frame_offset: int,
    success: bool,
    cameras: list[str],
    image_keys: list[str],
    joint_names: list[str],
    features: dict,
    hf_features: datasets.Features,
    tasks: dict[str, int],
    fps: int,
) -> tuple[pa.Table, dict, list[str]]:
    """Convert one complete episode, keeping at most one episode in memory.

    Source commands are aligned to their stored frame, without a next-frame
    shift. Image statistics use evenly sampled frames and spatial strides,
    while every encoded frame is retained in the output.
    """
    from robo_orchard_lab.dataset.robot.db_orm import Instruction

    length = episode.frame_num
    sample_count = min(length, max(100, min(int(length**0.75), 10000)))
    sample_indices = set(
        np.round(np.linspace(0, length - 1, sample_count)).astype(int)
    )
    data: dict[str, list] = {key: [] for key in features}
    image_samples: dict[str, list] = {key: [] for key in image_keys}
    instructions: dict[int, str] = {}
    episode_tasks = []
    for frame in range(length):
        row = columns[episode.dataset_begin_index + frame]
        if (
            row["episode_index"] != episode.index
            or row["frame_index"] != frame
        ):
            raise ValueError(
                f"Episode/frame boundary mismatch: {episode.index}/{frame}"
            )
        for column, key in (("joints", "state"), ("actions", "actions")):
            state = row[column]
            values = np.asarray(state.position, dtype=np.float32)
            if list(state.names) != joint_names or values.shape != (
                1,
                len(joint_names),
            ):
                raise ValueError(
                    f"{column} joint order/shape mismatch at "
                    f"episode {episode.index}, frame {frame}"
                )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite {column} at "
                    f"episode {episode.index}, frame {frame}"
                )
            data[key].append(values[0])
        instruction_id = row["instruction_index"]
        if instruction_id not in instructions:
            instruction = source.get_meta(Instruction, instruction_id)
            content = (
                instruction.json_content if instruction is not None else None
            )
            if (
                not isinstance(content, dict)
                or not isinstance(content.get("description"), str)
                or not content["description"].strip()
            ):
                raise ValueError(
                    f"Instruction {instruction_id} needs "
                    "a non-empty description"
                )
            instructions[instruction_id] = content["description"]
        text = instructions[instruction_id]
        if text not in episode_tasks:
            episode_tasks.append(text)
        task_index = tasks.setdefault(text, len(tasks))
        for key, value in (
            ("timestamp", frame / fps),
            ("frame_index", frame),
            ("episode_index", episode_index),
            ("index", frame_offset + frame),
            ("task_index", task_index),
            ("source_timestamp_ns", row["timestamp_min"]),
            ("done", frame == length - 1),
            ("is_success", success),
        ):
            data[key].append(value)
        for camera, key in zip(cameras, image_keys, strict=True):
            encoded = row[camera].sensor_data
            if len(encoded) != 1:
                raise ValueError(
                    f"Expected one encoded RGB image for {camera}"
                )
            with Image.open(io.BytesIO(encoded[0])) as image:
                if (
                    image.mode != "RGB"
                    or [image.height, image.width, 3] != features[key]["shape"]
                ):
                    raise ValueError(
                        f"{camera}: RGB mode or image size changed"
                    )
                if frame in sample_indices:
                    stride = (
                        max(1, max(image.size) // 150)
                        if max(image.size) >= 300
                        else 1
                    )
                    image_samples[key].append(
                        np.asarray(image)[::stride, ::stride].copy()
                    )
            data[key].append({"bytes": encoded[0], "path": None})
    stats = {}
    for key, values in data.items():
        if key in image_samples:
            array = np.stack(image_samples[key]).astype(np.float64) / 255
            axes = (0, 1, 2)
            shape = (3, 1, 1)
        else:
            array = np.asarray(values, dtype=np.float64)
            axes = 0
            shape = (-1,)
        stats[key] = {
            "min": np.min(array, axis=axes).reshape(shape).tolist(),
            "max": np.max(array, axis=axes).reshape(shape).tolist(),
            "mean": np.mean(array, axis=axes).reshape(shape).tolist(),
            "std": np.std(array, axis=axes).reshape(shape).tolist(),
            "count": [len(array)],
        }
    # datasets 4 serializes Sequence as List, which the datasets 3 reader in
    # RLinf cannot load. LeRobot v2.1 vectors use the Sequence metadata tag;
    # the underlying fixed-size Arrow list representation is unchanged.
    hf_metadata = hf_features.to_dict()
    for key in ("state", "actions"):
        hf_metadata[key]["_type"] = "Sequence"
    schema = hf_features.arrow_schema.with_metadata(
        {
            b"huggingface": json.dumps(
                {"info": {"features": hf_metadata}}
            ).encode()
        }
    )
    table = pa.Table.from_pydict(data, schema=schema)
    return table, stats, episode_tasks


def _aggregate_stats(episodes: list[dict]) -> dict:
    """Merge per-episode moments with LeRobot's count-weighted variance."""
    result = {}
    for key in episodes[0]:
        stats = [episode[key] for episode in episodes]
        means = np.asarray([s["mean"] for s in stats])
        counts = np.asarray([s["count"][0] for s in stats])
        weights = (counts / counts.sum()).reshape(
            (-1,) + (1,) * (means.ndim - 1)
        )
        mean = (means * weights).sum(axis=0)
        variance = (
            (np.asarray([s["std"] for s in stats]) ** 2 + (means - mean) ** 2)
            * weights
        ).sum(axis=0)
        result[key] = {
            "min": np.min([s["min"] for s in stats], axis=0).tolist(),
            "max": np.max([s["max"] for s in stats], axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "count": [int(counts.sum())],
        }
    return result


def _append_jsonl(path: Path, content: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(content, ensure_ascii=False) + "\n")


def _hydra_quote(value: str) -> str:
    """Quote a Hydra string, whose backslash escaping differs from JSON."""
    escaped = re.sub(
        r'(\\*)("|$)',
        lambda match: (
            "\\" * (2 * len(match[1]) + (1 if match[2] == '"' else 0))
            + match[2]
        ),
        value,
    )
    return '"' + escaped + '"'


if __name__ == "__main__":
    main()
