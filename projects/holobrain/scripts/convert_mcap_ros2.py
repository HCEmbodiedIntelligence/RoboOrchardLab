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

"""使用 rosbags.rosbag2 将 MCAP 转换为标准 ROS 2 CDR MCAP.

只需安装 rosbags，不依赖 Python mcap 包或 ROS 2 环境。
参考 MCAP 必须使用 cdr/ros2msg 通道，包括 std_msgs/msg/String。
匹配类型复用参考 schema，其他 ROS 2 类型保留源 schema。
JSON 消息转成 std_msgs/msg/String CDR，data 保留原始 UTF-8 JSON 文本。
输入中的 jsonschema 通过脚本局部的 rosbags storage 适配读取；不修改依赖。

完整解析所有 JointState 的 CDR1 布局，仅移除确认多出的 8 字节尾部。
保留关节字段字节及最多 3 字节的正常 CDR 尾部填充，不修复关节值和数组形状。
其他 CDR 消息保留载荷字节；截断数据或其他异常尾长导致该文件转换失败。

保留所有 topic、消息数量、录制时间戳和 QoS，按 rosbags 的时间顺序写出。
使用 rosbag2 Writer 和 MCAP storage 的 ZSTD 块压缩，重建索引和容器元数据。
rosbags 的消息 API 不提供独立 publish_time 和 sequence；输出 publish_time
等于录制时间，sequence 为 0。任意 channel 元数据、原 MCAP 元数据记录和附件
不由该 API 保留。消息 header.stamp 等载荷内容不受这些容器层差异影响。

递归镜像源文件名到新的输出目录，只发布已完成写入的独立 .mcap 文件。
临时 rosbag2 目录及 metadata.yaml 自动清理，不覆盖源或已有输出。
失败时删除该文件的临时输出，保留已完成文件并继续批处理。
退出码：全部成功为 0，文件转换失败为 1，CLI/setup 错误为 2。

Example (from projects/holobrain)::

    python scripts/convert_mcap_ros2.py --input-dir /path/to/source \
        --output-dir /path/to/source_ros2 --reference /path/to/reference.mcap
    python scripts/check_mcap_joint_states.py --input-dir /path/to/source_ros2
"""

from __future__ import annotations
import argparse
import json
import os
import struct
from collections import Counter
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory

from rosbags.interfaces import (
    Connection,
    ConnectionExtRosbag2,
    MessageDefinitionFormat,
)
from rosbags.rosbag2 import (
    CompressionFormat,
    CompressionMode,
    Reader,
    StoragePlugin,
    Writer,
)
from rosbags.rosbag2.storage_mcap import McapReader, Schema
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """Convert a directory using a reference's ROS2 wire/schema conventions.

    Args:
        argv (list[str], optional): CLI arguments; None uses sys.argv.

    Returns:
        int: 0 on success or 1 if any source failed. Argument/setup errors
        raise SystemExit(2). Completed files remain after a batch failure.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args(argv)
    source_root = args.input_dir.expanduser().resolve()
    output_root = args.output_dir.expanduser().resolve()
    reference = args.reference.expanduser().resolve()
    if not source_root.is_dir():
        parser.error(f"Not an input directory: {source_root}")
    if (
        output_root == source_root
        or source_root in output_root.parents
        or output_root in source_root.parents
    ):
        parser.error("Input/output directories must be separate trees")
    sources = sorted(source_root.rglob("*.mcap"))
    if not sources:
        parser.error(f"No MCAP files found in {source_root}")
    if any(path.is_symlink() or not path.is_file() for path in sources):
        parser.error("Input MCAPs must be regular files, not symlinks")
    try:
        schemas = _reference_schemas(reference)
        output_root.parent.mkdir(parents=True, exist_ok=True)
        output_root.mkdir()  # Exclusive creation; no overwrite/resume mode.
    except Exception as exc:
        parser.error(f"Setup failed: {type(exc).__name__}: {exc}")

    print(f"Converting {len(sources)} files into {output_root}", flush=True)
    failures = 0
    for index, source in enumerate(sources, 1):
        destination = output_root / source.relative_to(source_root)
        try:
            count, converted, trimmed = _convert(source, destination, schemas)
        except Exception as exc:
            failures += 1
            print(
                f"[{index}/{len(sources)}] FAILED {source}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            continue
        print(
            f"[{index}/{len(sources)}] {source.relative_to(source_root)}: "
            f"messages={count}; JSON -> String CDR={dict(converted)}; "
            f"JointState trimmed eight-byte tails={dict(trimmed)}",
            flush=True,
        )
    print(
        f"Done: converted={len(sources) - failures}, failed={failures}; "
        f"output={output_root}",
        flush=True,
    )
    return int(bool(failures))


class _JsonSchemas(dict[int, Schema]):
    """Expose recorded JSON schemas as opaque rosbags message definitions.

    Adapt schema insertion before rosbags resolves connections. The change
    belongs to one reader instance and never touches the source file or the
    installed library. JSON payloads are converted explicitly in _convert;
    non-JSON connections with opaque schemas are rejected there.
    """

    def __setitem__(self, key: int, schema: Schema) -> None:
        if schema.encoding == "jsonschema":
            schema = schema._replace(encoding="", data="")
        super().__setitem__(key, schema)


class _JsonSchemaStorage(McapReader):
    """Own one MCAP handle with local JSON schema adaptation and cleanup."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.schemas = _JsonSchemas()

    def open(self) -> None:
        try:
            super().open()
        except BaseException:
            if self.bio is not None:
                self.close()
            raise


class _SourceReader(Reader):
    """Use the JSON schema adapter only for this script's MCAP readers."""

    STORAGE_PLUGINS = {".mcap": _JsonSchemaStorage}


def _normalize_msgtype(msgtype: str) -> str:
    """Normalize old ROS type aliases for rosbag2 Writer and schema lookup."""
    return (
        msgtype.replace("/", "/msg/", 1)
        if msgtype.count("/") == 1
        else msgtype
    )


def _reference_schemas(reference: Path) -> dict[str, str]:
    """Load unambiguous ros2msg definitions from a CDR-only reference."""
    schemas: dict[str, str] = {}
    with _SourceReader(reference) as reader:
        if not reader.connections:
            raise ValueError("Reference must contain channels")
        for connection in reader.connections:
            if (
                not isinstance(connection.ext, ConnectionExtRosbag2)
                or connection.ext.serialization_format != "cdr"
                or connection.msgdef.format != MessageDefinitionFormat.MSG
            ):
                raise ValueError(
                    f"Reference topic {connection.topic} must use cdr/ros2msg"
                )
            msgtype = _normalize_msgtype(connection.msgtype)
            previous = schemas.get(msgtype)
            if previous is not None and previous != connection.msgdef.data:
                raise ValueError(f"Conflicting reference type: {msgtype}")
            schemas[msgtype] = connection.msgdef.data
    if "std_msgs/msg/String" not in schemas:
        raise ValueError("Reference must include std_msgs/msg/String")
    return schemas


def _convert(
    source: Path, destination: Path, reference: dict[str, str]
) -> tuple[int, Counter[str], Counter[str]]:
    """Publish one completed standalone MCAP using rosbag2 Reader/Writer.

    Preserve topics, recording timestamps, QoS and payload bytes except for
    JSON wrapping and validated eight-byte JointState extensions. Rosbag2
    rebuilds container metadata and resets sequence/publish timestamps as
    documented above. Return message count, JSON counts and trim counts.
    Failures remove the temporary bag and leave existing files untouched.
    """
    fingerprint = _fingerprint(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    converted: Counter[str] = Counter()
    trimmed: Counter[str] = Counter()
    count = 0
    with TemporaryDirectory(
        prefix=".rosbag2_convert_", dir=destination.parent
    ) as temporary:
        bag = Path(temporary) / "bag"
        writer = Writer(bag, version=9, storage_plugin=StoragePlugin.MCAP)
        writer.set_compression(CompressionMode.STORAGE, CompressionFormat.ZSTD)
        typestore = get_typestore(Stores.EMPTY)
        definitions: dict[str, str] = {}
        hashes: dict[str, str] = {}
        connections: dict[int, Connection] = {}
        json_connections: set[int] = set()
        with _SourceReader(source) as reader, writer:
            for connection in reader.connections:
                if not isinstance(connection.ext, ConnectionExtRosbag2):
                    raise ValueError(f"Expected ROS2 connection: {connection}")
                encoding = connection.ext.serialization_format
                if encoding == "json" and (
                    connection.msgdef.format == MessageDefinitionFormat.NONE
                ):
                    msgtype = "std_msgs/msg/String"
                    msgdef = reference[msgtype]
                    json_connections.add(connection.id)
                elif (
                    encoding == "cdr"
                    and connection.msgdef.format == MessageDefinitionFormat.MSG
                ):
                    msgtype = _normalize_msgtype(connection.msgtype)
                    msgdef = reference.get(msgtype, connection.msgdef.data)
                    if msgdef != connection.msgdef.data:
                        raise ValueError(
                            f"Source/reference schema mismatch: {msgtype} "
                            f"on {connection.topic}"
                        )
                else:
                    raise ValueError(
                        f"Unsupported encoding on {connection.topic}: "
                        f"{encoding}/{connection.msgdef.format.name}"
                    )
                if msgtype in definitions and definitions[msgtype] != msgdef:
                    raise ValueError(f"Conflicting source type: {msgtype}")
                if msgtype not in definitions:
                    typestore.register(get_types_from_msg(msgdef, msgtype))
                    hashes[msgtype] = typestore.hash_rihs01(msgtype)
                    definitions[msgtype] = msgdef
                connections[connection.id] = writer.add_connection(
                    connection.topic,
                    msgtype,
                    msgdef=msgdef,
                    rihs01=hashes[msgtype],
                    serialization_format="cdr",
                    offered_qos_profiles=connection.ext.offered_qos_profiles,
                )
            for connection, timestamp, raw in reader.messages():
                target = connections[connection.id]
                payload = bytes(raw)
                if connection.id in json_connections:
                    json.loads(payload.decode("utf-8"))
                    payload = (
                        b"\x00\x01\x00\x00"
                        + struct.pack("<I", len(payload) + 1)
                        + payload
                        + b"\x00"
                    )
                    converted[connection.topic] += 1
                elif target.msgtype == "sensor_msgs/msg/JointState":
                    try:
                        payload, removed = _normalize_joint_state_cdr(payload)
                    except ValueError as exc:
                        raise ValueError(
                            f"{connection.topic} at log_time_ns={timestamp}: "
                            f"{exc}"
                        ) from exc
                    if removed:
                        trimmed[connection.topic] += 1
                writer.write(target, timestamp, payload)
                count += 1
            if count != reader.message_count:
                raise ValueError(
                    f"Incomplete source read: got {count} messages, "
                    f"expected {reader.message_count}"
                )
            if _fingerprint(source) != fingerprint:
                raise OSError("Source changed during conversion")
        completed = bag / "bag.mcap"
        with completed.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(completed, destination)  # Exclusive, completed-file publish.
    return count, converted, trimmed


def _normalize_joint_state_cdr(raw: bytes) -> tuple[bytes, bool]:
    """Remove only a confirmed eight-byte extension after JointState fields.

    Walk the complete ROS2 CDR1 layout, including empty/nonempty float64
    sequences and endian-specific alignment relative to the payload. Keep
    all field bytes unchanged, along with up to three bytes of standard CDR
    tail padding. Return (payload, extension_removed); reject truncated or
    invalid strings/arrays, unsupported encapsulations and other tail sizes.
    Joint names, array shapes and numeric values are not repaired.
    """
    if len(raw) < 12 or raw[:2] not in (b"\x00\x00", b"\x00\x01"):
        raise ValueError("Expected a complete plain CDR1 JointState header")
    endian = "<" if raw[1] else ">"
    data = memoryview(raw)[4:]
    cursor = 8  # Header.stamp: int32 sec + uint32 nanosec.

    def read_u32() -> int:
        nonlocal cursor
        cursor = (cursor + 3) & ~3
        value = struct.unpack_from(endian + "I", data, cursor)[0]
        cursor += 4
        return value

    def read_string() -> None:
        nonlocal cursor
        length = read_u32()
        end = cursor + length
        if length < 1 or end > len(data) or data[end - 1] != 0:
            raise ValueError("Invalid CDR string in JointState")
        bytes(data[cursor : end - 1]).decode("utf-8")
        cursor = end

    try:
        read_string()  # Header.frame_id.
        for _ in range(read_u32()):  # JointState.name.
            read_string()
        for field in ("position", "velocity", "effort"):
            size = read_u32()
            # Empty sequences have no float64 elements to align.
            if size:
                cursor = ((cursor + 7) & ~7) + size * 8
            if cursor > len(data):
                raise ValueError(f"Truncated JointState.{field} data")
    except (struct.error, UnicodeDecodeError) as exc:
        raise ValueError(f"Malformed JointState CDR: {exc}") from exc

    end = 4 + cursor
    trailing = len(raw) - end
    if trailing <= 3:
        return raw, False
    if trailing == 8:
        return raw[:end], True
    raise ValueError(
        f"Unexpected JointState trailing data: {trailing} bytes; "
        "only an exact eight-byte extension is supported"
    )


def _fingerprint(path: Path) -> tuple[int, ...]:
    """Check regular-file identity and content changes, excluding atime."""
    info = path.lstat()
    if not S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file, not a symlink: {path}")
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


if __name__ == "__main__":
    raise SystemExit(main())
