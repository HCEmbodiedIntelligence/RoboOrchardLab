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

"""Single-parameter network configuration and FastDDS profile helper for HC-TJ.

All inference-side IP references derive from one robot wired IPv4 setting
(``HC_TJ_ROBOT_IP``, stored in ``~/.config/holobrain/network.env`` or passed
via environment / CLI). The local wired interface and source IPv4 are resolved
from the Linux routing table, rejecting Wi-Fi routes by default.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from typing import Mapping

__all__ = [
    "DEFAULT_ENV_FILE",
    "DEFAULT_ROBOT_IP",
    "DEFAULT_TIMESYNCD_CONF",
    "check_timesyncd_alignment",
    "is_wireless_interface",
    "main",
    "parse_env_file",
    "read_timesyncd_ntp_servers",
    "render_fastdds_profile",
    "render_timesyncd_conf",
    "resolve_explicit_local_ip",
    "resolve_robot_ip",
    "resolve_route_to_robot",
    "update_ssh_config_text",
    "validate_ipv4",
    "write_network_env",
    "write_text_atomic",
]

DEFAULT_ROBOT_IP = "192.168.8.7"
DEFAULT_ENV_FILE = Path.home() / ".config" / "holobrain" / "network.env"
DEFAULT_TIMESYNCD_CONF = Path("/etc/systemd/timesyncd.conf.d/robot-ntp.conf")
SSH_BLOCK_START = "# >>> hc-tj-robot (managed by set_hc_tj_robot_ip.sh) >>>"
SSH_BLOCK_END = "# <<< hc-tj-robot <<<"

_DEV_RE = re.compile(r"\bdev\s+(\S+)")
_SRC_RE = re.compile(r"\bsrc\s+(\S+)")


def validate_ipv4(value: str, label: str = "IPv4 address") -> str:
    """Validate and normalize an IPv4 address string."""
    cleaned = value.strip()
    try:
        return str(ipaddress.IPv4Address(cleaned))
    except ipaddress.AddressValueError as exc:
        raise ValueError(f"{label} must be a valid IPv4 address: {value!r}") from exc


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse simple ``KEY=VALUE`` pairs from an env file."""
    if not path.is_file():
        return {}
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def resolve_robot_ip(
    cli_ip: str | None = None,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> str:
    """Resolve the robot wired IPv4 with clear precedence.

    Precedence:
      1. ``cli_ip``
      2. ``HC_TJ_ROBOT_IP`` environment variable
      3. ``HC_TJ_NTP_SERVER`` legacy environment variable
      4. ``HC_TJ_ROBOT_IP`` in ``env_file`` (default ``~/.config/holobrain/network.env``)
      5. ``DEFAULT_ROBOT_IP`` (``192.168.8.7``)
    """
    environ = os.environ if env is None else env
    cfg_path = (
        Path(environ["HC_TJ_NETWORK_ENV"]).expanduser()
        if env_file is None and environ.get("HC_TJ_NETWORK_ENV")
        else (DEFAULT_ENV_FILE if env_file is None else env_file)
    )
    file_values = parse_env_file(cfg_path)
    candidates = (
        ("CLI --robot-ip", cli_ip),
        ("HC_TJ_ROBOT_IP", environ.get("HC_TJ_ROBOT_IP")),
        ("HC_TJ_NTP_SERVER", environ.get("HC_TJ_NTP_SERVER")),
        (f"{cfg_path}:HC_TJ_ROBOT_IP", file_values.get("HC_TJ_ROBOT_IP")),
        ("default", DEFAULT_ROBOT_IP),
    )
    for label, candidate in candidates:
        if candidate and candidate.strip():
            return validate_ipv4(candidate, label=label)
    return DEFAULT_ROBOT_IP


def resolve_explicit_local_ip(
    cli_local_ip: str | None = None,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> str | None:
    """Resolve optional explicit local IPv4 override, or ``None`` for auto."""
    environ = os.environ if env is None else env
    cfg_path = (
        Path(environ["HC_TJ_NETWORK_ENV"]).expanduser()
        if env_file is None and environ.get("HC_TJ_NETWORK_ENV")
        else (DEFAULT_ENV_FILE if env_file is None else env_file)
    )
    file_values = parse_env_file(cfg_path)
    candidates = (
        ("CLI --local-ip", cli_local_ip),
        ("HC_TJ_LOCAL_IP", environ.get("HC_TJ_LOCAL_IP")),
        (f"{cfg_path}:HC_TJ_LOCAL_IP", file_values.get("HC_TJ_LOCAL_IP")),
    )
    for label, candidate in candidates:
        if candidate and candidate.strip():
            return validate_ipv4(candidate, label=label)
    return None


def is_wireless_interface(
    iface: str,
    sys_class_net: Path = Path("/sys/class/net"),
) -> bool:
    """Return True when the Linux network interface is a wireless device."""
    iface_dir = sys_class_net / iface
    return (iface_dir / "wireless").exists() or (iface_dir / "phy80211").exists()


def resolve_route_to_robot(
    robot_ip: str,
    *,
    allow_wifi: bool = False,
    route_output: str | None = None,
    sys_class_net: Path = Path("/sys/class/net"),
) -> tuple[str, str]:
    """Return ``(iface, local_ip)`` selected by the kernel to reach ``robot_ip``."""
    target = validate_ipv4(robot_ip, label="robot IP")
    if route_output is None:
        proc = subprocess.run(
            ["ip", "-4", "route", "get", target],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or "no route"
            raise RuntimeError(
                f"Cannot resolve local route to robot {target}: {detail}"
            )
        route_output = proc.stdout

    dev_match = _DEV_RE.search(route_output)
    src_match = _SRC_RE.search(route_output)
    if not dev_match or not src_match:
        raise RuntimeError(
            f"Unexpected `ip -4 route get {target}` output: {route_output.strip()!r}"
        )
    iface = dev_match.group(1)
    local_ip = validate_ipv4(src_match.group(1), label=f"source IP on {iface}")
    if iface == "lo":
        raise RuntimeError(
            f"Route to robot {target} resolves to loopback ({iface}); check wired IP configuration."
        )
    if not allow_wifi and is_wireless_interface(iface, sys_class_net=sys_class_net):
        raise RuntimeError(
            f"Route to robot {target} goes through wireless interface {iface} ({local_ip}). "
            f"Connect the wired Ethernet subnet for {target} or pass HC_TJ_ALLOW_WIFI=1 to override."
        )
    return iface, local_ip


def render_fastdds_profile(local_ip: str, robot_ip: str) -> str:
    """Render the inference FastDDS XML profile for ``local_ip`` -> ``robot_ip``."""
    valid_local = validate_ipv4(local_ip, label="local IP")
    valid_robot = validate_ipv4(robot_ip, label="robot IP")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">\n'
        "  <transport_descriptors>\n"
        "    <transport_descriptor>\n"
        "      <transport_id>inference_shm</transport_id>\n"
        "      <type>SHM</type>\n"
        "      <segment_size>134217728</segment_size>\n"
        "    </transport_descriptor>\n"
        "    <transport_descriptor>\n"
        "      <transport_id>inference_udp</transport_id>\n"
        "      <type>UDPv4</type>\n"
        "      <sendBufferSize>16777216</sendBufferSize>\n"
        "      <receiveBufferSize>16777216</receiveBufferSize>\n"
        "      <interfaceWhiteList>\n"
        f"        <address>{valid_local}</address>\n"
        "      </interfaceWhiteList>\n"
        "    </transport_descriptor>\n"
        "  </transport_descriptors>\n"
        '  <participant profile_name="inference_participant" is_default_profile="true">\n'
        "    <rtps>\n"
        "      <useBuiltinTransports>false</useBuiltinTransports>\n"
        "      <userTransports>\n"
        "        <transport_id>inference_shm</transport_id>\n"
        "        <transport_id>inference_udp</transport_id>\n"
        "      </userTransports>\n"
        "      <builtin>\n"
        "        <initialPeersList>\n"
        f"          <locator><udpv4><address>{valid_robot}</address></udpv4></locator>\n"
        "        </initialPeersList>\n"
        "      </builtin>\n"
        "    </rtps>\n"
        "  </participant>\n"
        "</profiles>\n"
    )


def write_text_atomic(path: Path, content: str, mode: int | None = None) -> bool:
    """Write ``content`` to ``path`` atomically; return True when changed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        if mode is not None:
            os.chmod(tmp_path, mode)
        elif path.exists():
            os.chmod(tmp_path, path.stat().st_mode & 0o777)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def write_network_env(
    robot_ip: str,
    local_ip: str | None = None,
    env_file: Path = DEFAULT_ENV_FILE,
) -> bool:
    """Write the single-source inference network configuration file."""
    valid_robot = validate_ipv4(robot_ip, label="robot IP")
    lines = [
        "# Single source of truth for HC-TJ inference <-> robot wired IP.",
        "# Update with: projects/holobrain/scripts/set_hc_tj_robot_ip.sh <ROBOT_IP>",
        f"HC_TJ_ROBOT_IP={valid_robot}",
    ]
    if local_ip and local_ip.strip():
        valid_local = validate_ipv4(local_ip, label="local IP")
        lines.append(f"HC_TJ_LOCAL_IP={valid_local}")
    else:
        lines.append("# Optional: leave unset to auto-detect local wired IP from routing table.")
        lines.append("# HC_TJ_LOCAL_IP=")
    return write_text_atomic(env_file, "\n".join(lines) + "\n")


def read_timesyncd_ntp_servers(conf_path: Path = DEFAULT_TIMESYNCD_CONF) -> list[str]:
    """Return active ``NTP=`` entries from a systemd-timesyncd drop-in."""
    if not conf_path.is_file():
        return []
    servers: list[str] = []
    in_time = False
    for raw_line in conf_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            in_time = line.lower() == "[time]"
            continue
        if not in_time or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() != "NTP":
            continue
        entries = value.strip().split()
        if not entries:
            servers.clear()
        else:
            servers.extend(entries)
    return servers


def check_timesyncd_alignment(
    robot_ip: str,
    conf_path: Path = DEFAULT_TIMESYNCD_CONF,
) -> tuple[bool, str]:
    """Verify systemd-timesyncd targets ``robot_ip``."""
    valid_robot = validate_ipv4(robot_ip, label="robot IP")
    if not conf_path.is_file():
        return (
            False,
            f"Missing {conf_path}; run: projects/holobrain/scripts/set_hc_tj_robot_ip.sh {valid_robot}",
        )
    servers = read_timesyncd_ntp_servers(conf_path)
    if servers != [valid_robot]:
        current = ", ".join(servers) if servers else "<empty>"
        return (
            False,
            f"{conf_path} points to NTP={current}, expected {valid_robot}. "
            f"Run: projects/holobrain/scripts/set_hc_tj_robot_ip.sh {valid_robot}",
        )
    return True, f"{conf_path} aligned with NTP={valid_robot}"


def render_timesyncd_conf(robot_ip: str) -> str:
    """Render ``/etc/systemd/timesyncd.conf.d/robot-ntp.conf``."""
    valid_robot = validate_ipv4(robot_ip, label="robot IP")
    return (
        "[Time]\n"
        "# The robot's wired clock is the common reference for all ROS timestamps.\n"
        "NTP=\n"
        f"NTP={valid_robot}\n"
        "FallbackNTP=\n"
        "PollIntervalMinSec=16\n"
        "PollIntervalMaxSec=32\n"
        "ConnectionRetrySec=5\n"
    )


def update_ssh_config_text(
    existing: str,
    robot_ip: str,
    user: str = "niic",
    alias: str = "hc-robot",
) -> str:
    """Update or insert a managed SSH host block for the robot."""
    valid_robot = validate_ipv4(robot_ip, label="robot IP")
    managed_block = "\n".join(
        [
            SSH_BLOCK_START,
            f"Host {alias} {valid_robot}",
            f"  HostName {valid_robot}",
            f"  User {user}",
            SSH_BLOCK_END,
        ]
    )

    # Remove existing managed block if present.
    block_pattern = re.compile(
        re.escape(SSH_BLOCK_START) + r".*?" + re.escape(SSH_BLOCK_END) + r"\n?",
        re.DOTALL,
    )
    cleaned = block_pattern.sub("", existing)

    # Remove legacy unmanaged standalone robot block (`Host 192.168.2.33` + HostName + User niic).
    legacy_pattern = re.compile(
        r"(?m)^Host\s+192\.168\.2\.33\s*\n"
        r"(?:[ \t]+HostName\s+192\.168\.2\.33\s*\n)?"
        r"(?:[ \t]+User\s+niic\s*\n?)?"
    )
    cleaned = legacy_pattern.sub("", cleaned).strip()

    if cleaned:
        return f"{cleaned}\n\n{managed_block}\n"
    return f"{managed_block}\n"


def _emit_shell(values: Mapping[str, str]) -> None:
    for key, value in values.items():
        print(f"{key}={shlex.quote(value)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_resolve = subparsers.add_parser("resolve", help="Resolve robot/local wired IPs")
    p_resolve.add_argument("--robot-ip", default=None)
    p_resolve.add_argument("--local-ip", default=None)
    p_resolve.add_argument("--env-file", type=Path, default=None)
    p_resolve.add_argument("--allow-wifi", action="store_true")
    p_resolve.add_argument("--shell", action="store_true")

    p_prepare = subparsers.add_parser(
        "prepare", help="Resolve IPs, render FastDDS XML, and optionally check timesyncd"
    )
    p_prepare.add_argument("--output", type=Path, required=True)
    p_prepare.add_argument("--robot-ip", default=None)
    p_prepare.add_argument("--local-ip", default=None)
    p_prepare.add_argument("--env-file", type=Path, default=None)
    p_prepare.add_argument("--allow-wifi", action="store_true")
    p_prepare.add_argument("--check-timesyncd", action="store_true")
    p_prepare.add_argument(
        "--timesyncd-conf", type=Path, default=DEFAULT_TIMESYNCD_CONF
    )
    p_prepare.add_argument("--shell", action="store_true")

    p_write_env = subparsers.add_parser("write-env", help="Write network.env")
    p_write_env.add_argument("--robot-ip", required=True)
    p_write_env.add_argument("--local-ip", default=None)
    p_write_env.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)

    p_ntp = subparsers.add_parser(
        "render-timesyncd", help="Print timesyncd robot-ntp.conf content"
    )
    p_ntp.add_argument("--robot-ip", required=True)

    p_check_ntp = subparsers.add_parser(
        "check-timesyncd", help="Verify timesyncd drop-in points to robot IP"
    )
    p_check_ntp.add_argument("--robot-ip", default=None)
    p_check_ntp.add_argument("--env-file", type=Path, default=None)
    p_check_ntp.add_argument(
        "--timesyncd-conf", type=Path, default=DEFAULT_TIMESYNCD_CONF
    )

    p_ssh = subparsers.add_parser(
        "update-ssh", help="Update managed robot host block in ~/.ssh/config"
    )
    p_ssh.add_argument("--robot-ip", required=True)
    p_ssh.add_argument(
        "--ssh-config", type=Path, default=Path.home() / ".ssh" / "config"
    )
    p_ssh.add_argument("--user", default="niic")
    p_ssh.add_argument("--alias", default="hc-robot")

    args = parser.parse_args(argv)

    try:
        if args.command == "resolve":
            robot_ip = resolve_robot_ip(args.robot_ip, env_file=args.env_file)
            explicit_local = resolve_explicit_local_ip(
                args.local_ip, env_file=args.env_file
            )
            if explicit_local is not None:
                iface, local_ip = "manual", explicit_local
            else:
                iface, local_ip = resolve_route_to_robot(
                    robot_ip, allow_wifi=args.allow_wifi
                )
            if args.shell:
                _emit_shell(
                    {
                        "HC_TJ_ROBOT_IP": robot_ip,
                        "HC_TJ_LOCAL_IP": local_ip,
                        "HC_TJ_WIRED_IFACE": iface,
                    }
                )
            else:
                print(f"robot_ip={robot_ip} local_ip={local_ip} iface={iface}")
            return 0

        if args.command == "prepare":
            robot_ip = resolve_robot_ip(args.robot_ip, env_file=args.env_file)
            explicit_local = resolve_explicit_local_ip(
                args.local_ip, env_file=args.env_file
            )
            if explicit_local is not None:
                iface, local_ip = "manual", explicit_local
            else:
                iface, local_ip = resolve_route_to_robot(
                    robot_ip, allow_wifi=args.allow_wifi
                )
            if args.check_timesyncd:
                ok, msg = check_timesyncd_alignment(
                    robot_ip, conf_path=args.timesyncd_conf
                )
                if not ok:
                    print(f"[hc-tj-network] ERROR: {msg}", file=sys.stderr)
                    return 2
            xml = render_fastdds_profile(local_ip=local_ip, robot_ip=robot_ip)
            write_text_atomic(args.output, xml)
            if args.shell:
                _emit_shell(
                    {
                        "HC_TJ_ROBOT_IP": robot_ip,
                        "HC_TJ_LOCAL_IP": local_ip,
                        "HC_TJ_WIRED_IFACE": iface,
                        "HC_TJ_DDS_PROFILE": str(args.output),
                    }
                )
            else:
                print(
                    f"[hc-tj-network] robot={robot_ip} local={local_ip} ({iface}) dds={args.output}"
                )
            return 0

        if args.command == "write-env":
            write_network_env(
                args.robot_ip, local_ip=args.local_ip, env_file=args.env_file
            )
            return 0

        if args.command == "render-timesyncd":
            sys.stdout.write(render_timesyncd_conf(args.robot_ip))
            return 0

        if args.command == "check-timesyncd":
            robot_ip = resolve_robot_ip(args.robot_ip, env_file=args.env_file)
            ok, msg = check_timesyncd_alignment(
                robot_ip, conf_path=args.timesyncd_conf
            )
            print(msg, file=sys.stdout if ok else sys.stderr)
            return 0 if ok else 2

        if args.command == "update-ssh":
            ssh_path: Path = args.ssh_config.expanduser()
            existing = (
                ssh_path.read_text(encoding="utf-8") if ssh_path.is_file() else ""
            )
            updated = update_ssh_config_text(
                existing,
                robot_ip=args.robot_ip,
                user=args.user,
                alias=args.alias,
            )
            ssh_path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(ssh_path.parent, 0o700)
            write_text_atomic(ssh_path, updated, mode=0o600)
            return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[hc-tj-network] ERROR: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

