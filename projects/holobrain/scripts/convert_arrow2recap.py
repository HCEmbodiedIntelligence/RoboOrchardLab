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

r"""Export HoloBrain RODatasets as LeRobot v2.1 datasets for RLinf RECAP.

在脚本的 DATASET_EPISODE_SUCCESS 中配置轨迹结果，然后在仓库根目录运行

    python projects/holobrain/scripts/convert_arrow2recap.py \
        --config projects/holobrain/configs/config_hc_tj_ro_dataset.py \
        --dataset-names hc_tj \
        --data-paths \
            projects/holobrain/data/arrow_dataset/261116_grasp_small_newpos \
        --output-dir /tmp/recap_data

配置文件需要提供 dataset_config，各条目包含 data_paths 和 cam_names，
joint_names 可选。相对数据路径以当前工作目录为基准。通常可直接使用
配置中的路径，上例用 --data-paths 为 hc_tj 条目指定了测试数据。
每个条目输出到 <output-dir>/<条目名>，目标目录须为新目录。

导出保留所有帧。state 和 actions 分别取同一帧的实测和指令关节位置，
沿用源关节顺序和单位。第一个 RGB 相机写为 image，其余相机写为
<camera>_image。每个相机和轨迹对应一个 AV1 MP4，需要系统安装带
libsvtav1 的 FFmpeg。较小或奇数尺寸的图像使用 libaom-av1 编码。
timestamp 为 frame_index / fps。默认根据首条
至少有两帧的轨迹的中位帧间隔估算整数 FPS，也可以用 --fps 指定。

转换结束后，切换到 RLinf 环境，在 RLinf 仓库根目录运行脚本打印的
run_compute_returns.sh recap_compute_returns 命令。导出数据统一以 rollout
类型传给 RECAP，使其按每条轨迹的 is_success 计算回报。若需要参考
LIBERO 数据集那样把回报放在轨迹 Parquet 内，可用 --inline-returns
传入 RECAP 生成的 meta/returns[_<tag>].parquet，导出一份同样布局的副本。
"""

from __future__ import annotations
import argparse
import io
import json
import logging
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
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

# 键可用配置条目名或源目录名，配置条目名优先。
# True / False 标记整组轨迹成功 / 失败，字典必须覆盖所有轨迹 ID。
# 配置条目名使用从 0 开始的导出 ID，按源路径及源 Episode.index 排序。
# 源目录名使用原始 Episode.index。两种 ID 均可在 meta/conversion.json 核对。
DATASET_EPISODE_SUCCESS: dict[str, bool | dict[int, bool]] = {
    "261116_grasp_small_newpos": True,
    # "mixed_dataset": {0: True, 1: False, 2: True},
}

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
_VIDEO_PATH = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/"
    "episode_{episode_index:06d}.mp4"
)
_CHUNK_SIZE = 1000
_RETURN_COLUMNS = {
    "return": "float64",
    "reward": "float64",
    "prompt": "string",
}
_FRAME_KEYS = ["episode_index", "frame_index"]
_LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Export RODatasets for RECAP or inline a computed returns sidecar.

    With explicit dataset names, require labels for each selected entry.
    Otherwise, skip unlabeled entries and require at least one conversion.

    Outputs are published per config entry only after all its episodes and
    metadata have been written. On error, its temporary directory is removed;
    previously completed entries remain available. Source datasets are read
    through RODataset without training transforms or persistent upgrades.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument(
        "--inline-returns",
        type=Path,
        help="Copy a dataset with RECAP returns in its episode Parquet files",
    )
    parser.add_argument(
        "--dataset-names",
        nargs="+",
        help="Config entry names; default: all labeled entries",
    )
    parser.add_argument(
        "--data-paths",
        nargs="+",
        help="Override data_paths for a single named config entry",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Positive integer FPS; default: infer per entry",
    )
    args = parser.parse_args()
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive")
    if args.data_paths and len(args.dataset_names or ()) != 1:
        parser.error("--data-paths requires exactly one --dataset-names entry")
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s: %(message)s"
    )
    output_dir = args.output_dir.resolve()
    if args.inline_returns is not None:
        if args.dataset_names or args.data_paths or args.fps is not None:
            parser.error("--inline-returns takes only --output-dir")
        _export_inline_returns(args.inline_returns.resolve(), output_dir)
        return

    sys.path.insert(0, str(_REPO_ROOT))
    from projects.holobrain.utils import load_config

    config = load_config(str(args.config.resolve()))
    entries = getattr(config, "dataset_config", None)
    if not isinstance(entries, dict) or not entries:
        raise ValueError(
            "config.dataset_config must be a non-empty dictionary"
        )
    names = args.dataset_names or list(entries)
    if len(set(names)) != len(names) or set(names) - entries.keys():
        raise ValueError(f"Duplicate or unknown dataset names: {names}")
    planned_outputs = []
    for name in names:
        entry = entries[name]
        paths, unmatched = _expand_paths(
            args.data_paths or entry["data_paths"]
        )
        missing = sorted(
            {path.name for path in paths} - DATASET_EPISODE_SUCCESS.keys()
        )
        labeled = name in DATASET_EPISODE_SUCCESS or (
            bool(paths) and not missing
        )
        if unmatched and (labeled or args.dataset_names):
            raise FileNotFoundError(
                f"{name}: no RODataset matched {unmatched}"
            )
        if not labeled:
            message = (
                f"{name}: add a rule to DATASET_EPISODE_SUCCESS for the "
                f"config entry or each source directory (missing: {missing})"
            )
            if args.dataset_names:
                raise ValueError(message)
            _LOGGER.info("Skipping %s", message)
            continue
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid output dataset name: {name!r}")
        destination = output_dir / name
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        planned_outputs.append((name, entry, paths, destination))

    if not planned_outputs:
        raise ValueError("No configured datasets have episode success rules")
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("Install FFmpeg with the libsvtav1 encoder")
    for name, entry, paths, destination in planned_outputs:
        _convert_dataset(name, entry, paths, destination, args.fps)
    # Hydra requires bare dict keys. Preserve quoted path values through both
    # the caller's shell and the eval inside RLinf's wrapper.
    paths_override = (
        "["
        + ",".join(
            "{dataset_path:"
            + _hydra_quote(str(destination))
            + ",type:rollout}"
            for _, _, _, destination in planned_outputs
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
        or any(
            not isinstance(c, str) or not c or Path(c).name != c
            for c in cameras
        )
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
        first = first_source.frame_dataset.select_columns(
            ["joints", *cameras]
        )[first_episode.dataset_begin_index]
        joint_names = list(entry.get("joint_names", first["joints"].names))
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError(
                f"{name}: joint_names must be non-empty and unique"
            )
        if fps is None:
            for _, source, episodes in sources:
                episode = next(
                    (ep for ep in episodes if ep.frame_num > 1), None
                )
                if episode is None:
                    continue
                start = episode.dataset_begin_index
                timestamps = source.frame_dataset.select_columns(
                    ["timestamp_min"]
                )[start : start + episode.frame_num]["timestamp_min"]
                deltas = np.diff(np.asarray(timestamps, dtype=np.int64))
                if np.all(deltas > 0):
                    fps = round(1e9 / float(np.median(deltas)))
                break
            if fps is None or fps <= 0:
                raise ValueError(f"{name}: cannot infer FPS; provide --fps")

        features = {
            "state": {
                "dtype": "float32",
                "shape": [len(joint_names)],
                "names": {"motors": joint_names},
            },
            "actions": {
                "dtype": "float32",
                "shape": [len(joint_names)],
                "names": {"motors": joint_names},
            },
        }
        for key, dtype in (
            ("timestamp", "float32"),
            ("frame_index", "int64"),
            ("episode_index", "int64"),
            ("index", "int64"),
            ("task_index", "int64"),
            ("is_success", "bool"),
        ):
            features[key] = {"dtype": dtype, "shape": [1], "names": None}
        for camera, key in zip(cameras, image_keys, strict=True):
            with Image.open(io.BytesIO(first[camera].sensor_data[0])) as image:
                height, width = image.height, image.width
            features[key] = {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "rgb"],
                "info": {
                    "video.height": height,
                    "video.width": width,
                    "video.codec": "av1",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "video.fps": fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            }
        hf_features = datasets.Features(
            {
                key: datasets.Sequence(datasets.Value(ft["dtype"]))
                if key in ("state", "actions")
                else datasets.Value(ft["dtype"])
                for key, ft in features.items()
                if ft["dtype"] != "video"
            }
        )
        # The datasets 3 reader in RLinf uses the LeRobot v2.1 Sequence tag.
        hf_metadata = hf_features.to_dict()
        for key in ("state", "actions"):
            hf_metadata[key]["_type"] = "Sequence"
        parquet_schema = hf_features.arrow_schema.with_metadata(
            {
                b"huggingface": json.dumps(
                    {"info": {"features": hf_metadata}}
                ).encode()
            }
        )
        with _staged_dataset(destination) as staging:
            meta = staging / "meta"
            meta.mkdir()
            tasks: dict[str, int] = {}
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
                    ]
                )
                for episode in episodes:
                    success = (
                        entry_labels[episode_index]
                        if entry_labels is not None
                        else source_labels[path][episode.index]
                    )
                    episode_path = {
                        "episode_chunk": episode_index // _CHUNK_SIZE,
                        "episode_index": episode_index,
                    }
                    video_paths = {
                        key: staging
                        / _VIDEO_PATH.format(video_key=key, **episode_path)
                        for key in image_keys
                    }
                    table, stats, episode_tasks = _convert_episode(
                        source,
                        columns,
                        episode,
                        episode_index,
                        frame_offset,
                        success,
                        cameras,
                        video_paths,
                        joint_names,
                        features,
                        parquet_schema,
                        tasks,
                        fps,
                    )
                    target = staging / _DATA_PATH.format(**episode_path)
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
                "total_videos": total_episodes * len(image_keys),
                "total_chunks": (total_episodes + _CHUNK_SIZE - 1)
                // _CHUNK_SIZE,
                "chunks_size": _CHUNK_SIZE,
                "splits": {"train": f"0:{total_episodes}"},
                "data_path": _DATA_PATH,
                "video_path": _VIDEO_PATH,
                "features": features,
            }
            for filename, content in (
                ("info.json", info),
                ("stats.json", {}),
                (
                    "conversion.json",
                    {"dataset_name": name, "episodes": provenance},
                ),
            ):
                (meta / filename).write_text(
                    json.dumps(content, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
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
    video_paths: dict[str, Path],
    joint_names: list[str],
    features: dict,
    parquet_schema: pa.Schema,
    tasks: dict[str, int],
    fps: int,
) -> tuple[pa.Table, dict, list[str]]:
    """Convert one complete episode, keeping at most one episode in memory.

    Stream all RGB frames to per-camera encoders. Compute image statistics
    from evenly spaced source frames before video compression.
    """
    from robo_orchard_lab.dataset.robot.db_orm import Instruction

    length = episode.frame_num
    sample_count = min(length, max(100, min(int(length**0.75), 10000)))
    sample_indices = set(
        np.round(np.linspace(0, length - 1, sample_count)).astype(int)
    )
    data: dict[str, list] = {key: [] for key in parquet_schema.names}
    image_samples: dict[str, list] = {key: [] for key in video_paths}
    instructions: dict[int, str] = {}
    episode_tasks = []
    with ExitStack() as encoders:
        write_frames = {
            key: encoders.enter_context(
                _video_writer(path, features[key]["shape"], fps)
            )
            for key, path in video_paths.items()
        }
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
                    instruction.json_content
                    if instruction is not None
                    else None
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
                ("is_success", success),
            ):
                data[key].append(value)
            for camera, key in zip(cameras, video_paths, strict=True):
                encoded = row[camera].sensor_data
                if len(encoded) != 1:
                    raise ValueError(
                        f"Expected one encoded RGB image for {camera}"
                    )
                with Image.open(io.BytesIO(encoded[0])) as image:
                    if (
                        image.mode != "RGB"
                        or [image.height, image.width, 3]
                        != features[key]["shape"]
                    ):
                        raise ValueError(
                            f"{camera}: RGB mode or image size changed"
                        )
                    write_frames[key](image.tobytes())
                    if frame in sample_indices:
                        stride = (
                            max(1, max(image.size) // 150)
                            if max(image.size) >= 300
                            else 1
                        )
                        image_samples[key].append(
                            np.asarray(image)[::stride, ::stride].copy()
                        )
    stats = {}
    for key, values in {**data, **image_samples}.items():
        if key == "is_success":
            continue
        if key in image_samples:
            array = np.stack(values).astype(np.float64) / 255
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
    return (
        pa.Table.from_pydict(data, schema=parquet_schema),
        stats,
        episode_tasks,
    )


@contextmanager
def _video_writer(
    path: Path, hwc: list[int], fps: int
) -> Iterator[Callable[[bytes], None]]:
    """Stream RGB24 frames to FFmpeg and fail if it cannot finish the MP4."""
    height, width, _ = hwc
    path.parent.mkdir(parents=True, exist_ok=True)
    # SVT-AV1 requires even dimensions of at least 64 pixels for YUV420.
    if min(width, height) < 64 or width % 2 or height % 2:
        codec_args = ["-c:v", "libaom-av1", "-cpu-used", "8", "-threads", "2"]
    else:
        codec_args = [
            "-c:v",
            "libsvtav1",
            "-preset",
            "12",
            "-svtav1-params",
            "lp=2",
        ]
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        *codec_args,
        "-pix_fmt",
        "yuv420p",
        "-g",
        "2",
        "-crf",
        "30",
        str(path),
    ]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=errors
        ) as encoder,
    ):
        stream = encoder.stdin
        if stream is None:
            raise RuntimeError("FFmpeg stdin pipe is unavailable")

        def failure() -> RuntimeError:
            status = encoder.wait()
            errors.seek(0)
            details = errors.read().decode(errors="replace").strip()
            return RuntimeError(
                f"FFmpeg failed to encode {path} (exit {status}): {details}"
            )

        def write_frame(frame: bytes) -> None:
            try:
                stream.write(frame)
            except BrokenPipeError as exc:
                raise failure() from exc

        try:
            yield write_frame
        except BaseException:
            encoder.kill()
            try:
                stream.close()
            except BrokenPipeError:
                # Preserve the original exception when closing a killed pipe.
                pass
            raise
        try:
            stream.close()
        except BrokenPipeError as exc:
            raise failure() from exc
        if encoder.wait():
            raise failure()


@contextmanager
def _staged_dataset(destination: Path) -> Iterator[Path]:
    """Publish a complete dataset at a new path after all writes."""
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as directory:
        staging = Path(directory) / destination.name
        staging.mkdir()
        yield staging
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        staging.rename(destination)


def _export_inline_returns(sidecar_path: Path, output_dir: Path) -> None:
    """Copy a RECAP-labeled export with the LIBERO per-episode Parquet schema.

    Join by episode and frame IDs, so the sidecar's worker completion order
    has no effect. Publish the copy only after proving complete row coverage.
    """
    if sidecar_path.parent.name != "meta":
        raise ValueError(
            "Expected the RECAP sidecar in the dataset's meta directory"
        )
    meta = sidecar_path.parent
    root = meta.parent
    destination = output_dir / root.name
    if destination.is_relative_to(root):
        raise ValueError(f"Choose an output directory outside {root}")
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    if (
        info.get("codebase_version") != "v2.1"
        or info.get("data_path") != _DATA_PATH
        or info.get("video_path") != _VIDEO_PATH
        or info.get("chunks_size") != _CHUNK_SIZE
    ):
        raise ValueError(
            f"{root}: expected a LeRobot v2.1 export from this script"
        )
    returns = pq.read_table(
        sidecar_path, columns=[*_FRAME_KEYS, *_RETURN_COLUMNS]
    ).sort_by([(key, "ascending") for key in _FRAME_KEYS])
    if returns.num_rows != info["total_frames"]:
        raise ValueError(f"{sidecar_path}: frame count does not match {root}")

    with _staged_dataset(destination) as staging:
        offset = 0
        for index in range(info["total_episodes"]):
            path = _DATA_PATH.format(
                episode_chunk=index // _CHUNK_SIZE, episode_index=index
            )
            episode = pq.read_table(root / path)
            labels = returns.slice(offset, episode.num_rows)
            if not labels.select(_FRAME_KEYS).equals(
                episode.select(_FRAME_KEYS)
            ):
                raise ValueError(
                    f"{sidecar_path}: frame IDs do not match {path}"
                )

            episode = episode.drop(["is_success"])
            metadata = json.loads(episode.schema.metadata[b"huggingface"])
            hf_features = metadata["info"]["features"]
            del hf_features["is_success"]
            for key, dtype in _RETURN_COLUMNS.items():
                episode = episode.append_column(
                    key, labels[key].cast(pa.type_for_alias(dtype))
                )
                hf_features[key] = {"dtype": dtype, "_type": "Value"}
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                episode.replace_schema_metadata(
                    {b"huggingface": json.dumps(metadata).encode()}
                ),
                target,
            )
            offset += episode.num_rows
        if offset != returns.num_rows:
            raise ValueError(f"{sidecar_path}: unconsumed return rows")

        shutil.copytree(root / "videos", staging / "videos")
        target_meta = staging / "meta"
        target_meta.mkdir()
        for filename in (
            "episodes.jsonl",
            "episodes_stats.jsonl",
            "tasks.jsonl",
        ):
            shutil.copyfile(meta / filename, target_meta / filename)
        del info["features"]["is_success"]
        stats = {}
        for key, dtype in _RETURN_COLUMNS.items():
            # LIBERO declares numeric returns as float32 in info.json and
            # stores them as float64 in Parquet.
            info["features"][key] = {
                "dtype": "string" if dtype == "string" else "float32",
                "shape": [1],
                "names": None,
            }
            if dtype == "string":
                continue
            # Several tagged sidecars can coexist. Use the selected sidecar's
            # values, since RECAP's stats.json reflects the most recent run.
            values = returns[key].to_numpy()
            stats[key] = {
                "mean": float(values.mean()),
                "std": float(values.astype(np.float64).std()),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        for filename, content in (("info.json", info), ("stats.json", stats)):
            (target_meta / filename).write_text(
                json.dumps(content, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    _LOGGER.info(
        "Exported %s with inline returns from %s", destination, sidecar_path
    )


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
