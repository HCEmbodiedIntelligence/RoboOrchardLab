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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Merge RLinf RECAP returns into a LeRobot dataset in place.

使用方法
    先用 convert_arrow2recap.py 导出数据，再用 RLinf 的
    run_compute_returns.sh recap_compute_returns 计算回报。在已有
    PyArrow 和 NumPy 的 Conda 环境中，从 RoboOrchardLab 仓库根目录运行

        python projects/holobrain/scripts/merge_return_inline_recap.py \
            /path/to/recap/hc_tj

    脚本自动选择 meta/ 下唯一的 returns.parquet 或 returns_<tag>.parquet。
    有多个回报文件时，用 --tag hc_tj 选择 returns_hc_tj.parquet，
    或用 --tag '' 选择 returns.parquet。

    合并按 episode_index 和 frame_index 对齐，在原目录写入每条轨迹的
    return、reward、prompt 并更新元数据。同一回报文件可以重复合并。
    原有轨迹列、视频和回报文件均保留。执行时请暂停其他进程读写此数据集。
    如果进程在替换文件时被强制终止，先用相同参数重跑，脚本会恢复未完成的替换。
"""

from __future__ import annotations
import argparse
import fcntl
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

__all__ = ["merge_return_inline_recap"]

_DATA_PATH = (
    "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
)
_FRAME_KEYS = ["episode_index", "frame_index"]
_RETURN_TYPES = {"return": "float64", "reward": "float64", "prompt": "string"}
_STAGE_PREFIX = ".recap-inline-"
_STAGE_MARKER = "merge_return_inline_recap"


def merge_return_inline_recap(
    dataset_dir: str | Path, *, tag: str | None = None
) -> int:
    """把 RECAP 的回报和提示词原地写入 LeRobot v2.1 的轨迹 Parquet.

    dataset_dir 是转换并计算好回报的数据集根目录。tag 为 None 时自动选择
    唯一的回报文件，空字符串选择 returns.parquet。先校验并暂存全量结果，
    再替换文件。返回合并的帧数。
    """
    root = Path(dataset_dir).expanduser().resolve(strict=True)
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"已有合并进程正在使用 {root}") from error
        return _merge_dataset(root, _select_sidecar(root / "meta", tag))
    finally:
        os.close(directory_fd)


def _select_sidecar(meta_dir: Path, tag: str | None) -> Path:
    """Resolve one RLinf sidecar without assuming a tag when several exist."""
    if tag is not None:
        if tag and Path(tag).name != tag:
            raise ValueError("--tag 必须是回报标签")
        filename = f"returns_{tag}.parquet" if tag else "returns.parquet"
        sidecar = meta_dir / filename
        if not sidecar.is_file():
            raise FileNotFoundError(sidecar)
        return sidecar

    candidates = sorted(
        path
        for path in meta_dir.glob("returns*.parquet")
        if path.is_file()
        and (
            path.name == "returns.parquet" or path.stem.startswith("returns_")
        )
    )
    if not candidates:
        raise FileNotFoundError(f"{meta_dir} 中没有 RECAP 回报文件")
    if len(candidates) != 1:
        names = ", ".join(path.name for path in candidates)
        raise ValueError(f"找到多个回报文件，请用 --tag 指定一个。{names}")
    return candidates[0]


def _merge_dataset(root: Path, sidecar: Path) -> int:
    """Validate every input and stage its replacement before publication."""
    info_path = root / "meta/info.json"
    stats_path = root / "meta/stats.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if (
        info.get("codebase_version") != "v2.1"
        or info.get("data_path") != _DATA_PATH
    ):
        raise ValueError(f"{root} 需要是由转换脚本生成的 LeRobot v2.1 数据集")
    episode_count = info["total_episodes"]
    frame_count = info["total_frames"]
    chunk_size = info["chunks_size"]
    if any(
        type(value) is not int or value <= 0
        for value in (episode_count, frame_count, chunk_size)
    ):
        raise ValueError(f"{info_path} 中的轨迹数、帧数和分块大小必须是正整数")

    episode_paths = [
        root
        / _DATA_PATH.format(
            episode_chunk=index // chunk_size, episode_index=index
        )
        for index in range(episode_count)
    ]
    if set(episode_paths) != set((root / "data").rglob("*.parquet")):
        raise ValueError(
            f"{root}/data 的 Parquet 文件与元数据的轨迹列表不一致"
        )
    targets = [*episode_paths, info_path, stats_path]
    for path in targets:
        if path.resolve(strict=True) != path:
            raise ValueError(f"合并目标的路径不能经过符号链接。{path}")

    # 目录锁已持有。上次中断后先恢复旧版本，再释放暂存空间。
    for previous in root.glob(f"{_STAGE_PREFIX}*"):
        if not previous.is_symlink() and (previous / _STAGE_MARKER).is_file():
            _restore_originals(previous, targets)
            _discard_staging(previous)

    returns = pq.read_table(
        sidecar, columns=[*_FRAME_KEYS, *_RETURN_TYPES]
    ).sort_by([(key, "ascending") for key in _FRAME_KEYS])
    if returns.num_rows != frame_count:
        raise ValueError(
            f"{sidecar} 有 {returns.num_rows} 行，数据集有 {frame_count} 帧"
        )
    if any(column.null_count for column in returns.columns):
        raise ValueError(f"{sidecar} 包含空的帧索引、回报或提示词")

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for key in ("return", "reward"):
        values = returns[key].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{sidecar} 的 {key} 包含非有限值")
        stats[key] = {
            "mean": float(values.mean()),
            "std": float(values.astype(np.float64).std()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    for key, dtype in _RETURN_TYPES.items():
        info["features"][key] = {
            # 与 RLinf 元数据和原有 inline-returns 的物理列类型一致。
            "dtype": "string" if dtype == "string" else "float32",
            "shape": [1],
            "names": None,
        }

    staging = Path(tempfile.mkdtemp(prefix=_STAGE_PREFIX, dir=root))
    try:
        (staging / _STAGE_MARKER).touch()
        offset = 0
        for index, path in enumerate(episode_paths):
            episode = pq.ParquetFile(path).read()
            labels = returns.slice(offset, episode.num_rows)
            updated = _merge_episode(episode, labels, index, path, sidecar)
            pq.write_table(updated, staging / path.name)
            offset += episode.num_rows
        if offset != frame_count:
            raise ValueError(f"{root} 的轨迹 Parquet 共包含 {offset} 帧")

        for path, content in ((info_path, info), (stats_path, stats)):
            target = staging / path.name
            target.write_text(
                json.dumps(content, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        _publish(staging, targets)
    finally:
        if not (staging / "originals").exists():
            _discard_staging(staging)
    return offset


def _merge_episode(
    episode: pa.Table,
    labels: pa.Table,
    index: int,
    path: Path,
    sidecar: Path,
) -> pa.Table:
    """Check frame IDs and update label columns and their HF metadata."""
    if (
        not episode.num_rows
        or not np.all(episode["episode_index"].to_numpy() == index)
        or not np.array_equal(
            episode["frame_index"].to_numpy(), np.arange(episode.num_rows)
        )
        or not labels.select(_FRAME_KEYS).equals(episode.select(_FRAME_KEYS))
    ):
        raise ValueError(f"{sidecar} 的轨迹或帧索引与 {path} 不一致")

    metadata = dict(episode.schema.metadata or {})
    hf_metadata = json.loads(metadata[b"huggingface"])
    features = hf_metadata["info"]["features"]
    # 已合并过的列会被替换，使失败后重跑和更换 tag 都使用同一流程。
    for key, dtype in _RETURN_TYPES.items():
        position = episode.schema.get_field_index(key)
        values = labels[key].cast(pa.type_for_alias(dtype))
        if position == -1:
            episode = episode.append_column(key, values)
        else:
            episode = episode.set_column(position, key, values)
        features[key] = {"dtype": dtype, "_type": "Value"}
    metadata[b"huggingface"] = json.dumps(hf_metadata).encode("utf-8")
    return episode.replace_schema_metadata(metadata)


def _publish(staging: Path, targets: list[Path]) -> None:
    """Publish staged files in order and record when the commit is complete."""
    backups = staging / "originals"
    preparing = staging / "preparing"
    preparing.mkdir()
    for target in targets:
        shutil.copymode(target, staging / target.name)
        os.link(target, preparing / target.name)

    # originals 表示可能已有替换，进入此状态前已备份所有文件。
    preparing.rename(backups)
    try:
        for target in targets:
            (staging / target.name).replace(target)
        backups.rename(staging / "discard")
    except BaseException:
        _restore_originals(staging, targets)
        raise


def _restore_originals(staging: Path, targets: list[Path]) -> None:
    """Restore only replaced files and retain backups if any restore fails."""
    backups = staging / "originals"
    if not backups.exists():
        return
    failures = []
    for target in reversed(targets):
        backup = backups / target.name
        # 已替换的文件离开了暂存区，但在 originals 中仍有备份。
        if backup.exists() and not (staging / target.name).exists():
            try:
                backup.replace(target)
            except OSError as error:
                failures.append(str(error))
    if failures:
        details = "\n".join(failures)
        raise RuntimeError(f"恢复原文件失败，备份保存在 {backups}\n{details}")
    backups.rename(staging / "discard")


def _discard_staging(staging: Path) -> None:
    """Remove the ownership marker after all potentially large files."""
    marker = staging / _STAGE_MARKER
    for child in staging.iterdir():
        if child == marker:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    marker.unlink(missing_ok=True)
    staging.rmdir()


def _main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dataset_dir", type=Path, help="LeRobot 数据集根目录")
    parser.add_argument("--tag", help="RLinf 回报文件的标签")
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    frames = merge_return_inline_recap(dataset_dir, tag=args.tag)
    print(f"已将 {frames} 帧的回报和提示词合并到 {dataset_dir}")


if __name__ == "__main__":
    _main()
