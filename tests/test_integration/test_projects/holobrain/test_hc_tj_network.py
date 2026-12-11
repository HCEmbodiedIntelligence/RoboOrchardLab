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

"""Unit tests for single-parameter HC-TJ network configuration helper."""

from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

from projects.holobrain.scripts import hc_tj_network as net


REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = REPO_ROOT / "projects" / "holobrain" / "scripts"


def test_resolve_robot_ip_precedence(tmp_path):
    env_file = tmp_path / "network.env"
    env_file.write_text("HC_TJ_ROBOT_IP=192.168.8.7\n", encoding="utf-8")

    # Default when empty
    assert net.resolve_robot_ip(env={}, env_file=tmp_path / "missing.env") == "192.168.8.7"
    # File value
    assert net.resolve_robot_ip(env={}, env_file=env_file) == "192.168.8.7"
    # Legacy HC_TJ_NTP_SERVER overrides file
    assert (
        net.resolve_robot_ip(env={"HC_TJ_NTP_SERVER": "192.168.9.7"}, env_file=env_file)
        == "192.168.9.7"
    )
    # HC_TJ_ROBOT_IP overrides legacy HC_TJ_NTP_SERVER
    assert (
        net.resolve_robot_ip(
            env={
                "HC_TJ_ROBOT_IP": "192.168.10.7",
                "HC_TJ_NTP_SERVER": "192.168.9.7",
            },
            env_file=env_file,
        )
        == "192.168.10.7"
    )
    # CLI overrides everything
    assert (
        net.resolve_robot_ip(
            cli_ip="192.168.11.7",
            env={"HC_TJ_ROBOT_IP": "192.168.10.7"},
            env_file=env_file,
        )
        == "192.168.11.7"
    )


def test_resolve_route_to_robot_accepts_wired_and_blocks_wifi(tmp_path):
    sys_net = tmp_path / "sys_class_net"
    (sys_net / "eno1").mkdir(parents=True)
    (sys_net / "wlo1" / "wireless").mkdir(parents=True)

    wired_route = "192.168.8.7 dev eno1 src 192.168.8.8 uid 1000\n    cache\n"
    iface, local_ip = net.resolve_route_to_robot(
        "192.168.8.7", route_output=wired_route, sys_class_net=sys_net
    )
    assert (iface, local_ip) == ("eno1", "192.168.8.8")

    wifi_route = "192.168.2.33 via 192.168.10.1 dev wlo1 src 192.168.10.114 uid 1000\n"
    with pytest.raises(RuntimeError, match="wireless interface wlo1"):
        net.resolve_route_to_robot(
            "192.168.2.33", route_output=wifi_route, sys_class_net=sys_net
        )

    assert net.resolve_route_to_robot(
        "192.168.2.33",
        allow_wifi=True,
        route_output=wifi_route,
        sys_class_net=sys_net,
    ) == ("wlo1", "192.168.10.114")

    lo_route = "local 127.0.0.1 dev lo table local src 127.0.0.1\n"
    with pytest.raises(RuntimeError, match="loopback"):
        net.resolve_route_to_robot(
            "127.0.0.1", route_output=lo_route, sys_class_net=sys_net
        )


def test_render_fastdds_profile_valid_xml():
    xml_text = net.render_fastdds_profile("192.168.8.8", "192.168.8.7")
    root = ET.fromstring(xml_text)
    ns = {"p": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"}
    whitelist = [
        el.text for el in root.findall(".//p:interfaceWhiteList/p:address", ns)
    ]
    peers = [
        el.text
        for el in root.findall(
            ".//p:initialPeersList/p:locator/p:udpv4/p:address", ns
        )
    ]
    assert whitelist == ["192.168.8.8"]
    assert peers == ["192.168.8.7"]


def test_check_timesyncd_alignment(tmp_path):
    conf = tmp_path / "robot-ntp.conf"
    ok, msg = net.check_timesyncd_alignment("192.168.8.7", conf_path=conf)
    assert not ok
    assert "Missing" in msg

    conf.write_text(net.render_timesyncd_conf("192.168.2.33"), encoding="utf-8")
    ok, msg = net.check_timesyncd_alignment("192.168.8.7", conf_path=conf)
    assert not ok
    assert "192.168.2.33" in msg
    assert "set_hc_tj_robot_ip.sh 192.168.8.7" in msg

    conf.write_text(net.render_timesyncd_conf("192.168.8.7"), encoding="utf-8")
    ok, _ = net.check_timesyncd_alignment("192.168.8.7", conf_path=conf)
    assert ok


def test_update_ssh_config_text_replaces_legacy_and_is_idempotent():
    existing = (
        "Host 192.168.2.33\n"
        "  HostName 192.168.2.33\n"
        "  User niic\n\n"
        "Host github.com\n"
        "  User git\n"
    )
    first = net.update_ssh_config_text(existing, "192.168.8.7")
    assert "192.168.2.33" not in first
    assert "Host github.com" in first
    assert "Host hc-robot 192.168.8.7" in first
    assert "HostName 192.168.8.7" in first

    second = net.update_ssh_config_text(first, "192.168.9.7")
    assert "192.168.8.7" not in second
    assert "Host hc-robot 192.168.9.7" in second
    assert second.count(net.SSH_BLOCK_START) == 1
    assert "Host github.com" in second


def test_prepare_cli_end_to_end(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / "network.env"
    net.write_network_env("192.168.8.7", env_file=env_file)
    conf = tmp_path / "robot-ntp.conf"
    conf.write_text(net.render_timesyncd_conf("192.168.8.7"), encoding="utf-8")
    out_xml = tmp_path / "fastdds.xml"

    monkeypatch.setattr(
        net,
        "resolve_route_to_robot",
        lambda ip, **kwargs: ("eno1", "192.168.8.8"),
    )
    rc = net.main(
        [
            "prepare",
            "--output",
            str(out_xml),
            "--env-file",
            str(env_file),
            "--check-timesyncd",
            "--timesyncd-conf",
            str(conf),
            "--shell",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "HC_TJ_ROBOT_IP=192.168.8.7" in stdout
    assert "HC_TJ_LOCAL_IP=192.168.8.8" in stdout
    assert "HC_TJ_WIRED_IFACE=eno1" in stdout
    assert "<address>192.168.8.8</address>" in out_xml.read_text(encoding="utf-8")
    assert "<address>192.168.8.7</address>" in out_xml.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "script_name",
    ["start_hc_tj_ros_local.sh", "set_hc_tj_robot_ip.sh"],
)
def test_shell_scripts_syntax(script_name):
    subprocess.run(
        ["bash", "-n", str(SCRIPTS_DIR / script_name)],
        check=True,
        capture_output=True,
        text=True,
    )

