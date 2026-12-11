#!/usr/bin/env bash
# Apply a single robot wired IP across inference network config, FastDDS XML,
# systemd-timesyncd, and SSH config.
set -Eeuo pipefail

usage() {
  cat <<'EOF'
用法: set_hc_tj_robot_ip.sh <ROBOT_IP> [选项]

一键切换推理机连接的机器人有线 IP（单参数配置源）：
  1. 写入 ~/.config/holobrain/network.env (HC_TJ_ROBOT_IP)
  2. 按路由自动推导本机有线 IP，刷新 ~/fastdds_inference_profile.xml
  3. 更新 /etc/systemd/timesyncd.conf.d/robot-ntp.conf 并重启 systemd-timesyncd
  4. 更新 ~/.ssh/config（提供统一别名 Host hc-robot）

选项:
  --local-ip <IP>   显式指定本机有线 IP（默认按路由自动检测）
  --allow-wifi      允许经无线路由（仅调试，真机不推荐）
  --no-ntp          跳过更新 systemd-timesyncd
  --no-ssh          跳过更新 ~/.ssh/config
  -h, --help        显示帮助
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

ROBOT_IP=""
LOCAL_IP=""
ALLOW_WIFI=0
UPDATE_NTP=1
UPDATE_SSH=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --local-ip)
      [[ $# -ge 2 ]] || { echo "--local-ip 需要参数" >&2; exit 2; }
      LOCAL_IP="$2"
      shift 2
      ;;
    --allow-wifi)
      ALLOW_WIFI=1
      shift
      ;;
    --no-ntp)
      UPDATE_NTP=0
      shift
      ;;
    --no-ssh)
      UPDATE_SSH=0
      shift
      ;;
    -*)
      echo "未知选项: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "${ROBOT_IP}" ]]; then
        ROBOT_IP="$1"
        shift
      else
        echo "多余的位置参数: $1" >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
done

[[ -n "${ROBOT_IP}" ]] || { usage >&2; exit 2; }

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NETWORK_HELPER="${SCRIPT_DIR}/hc_tj_network.py"
ENV_FILE="${HC_TJ_NETWORK_ENV:-${HOME}/.config/holobrain/network.env}"
HOME_DDS_PROFILE="${HC_TJ_HOME_DDS_PROFILE:-${HOME}/fastdds_inference_profile.xml}"
TIMESYNCD_CONF="/etc/systemd/timesyncd.conf.d/robot-ntp.conf"

if [[ -n "${HC_TJ_PYTHON:-}" && -x "${HC_TJ_PYTHON}" ]]; then
  PYTHON="${HC_TJ_PYTHON}"
elif [[ -x "/home/hc-em-lap/miniforge3/envs/holobrain/bin/python" ]]; then
  PYTHON="/home/hc-em-lap/miniforge3/envs/holobrain/bin/python"
else
  PYTHON="$(command -v python3)"
fi

WRITE_ENV_ARGS=(write-env --robot-ip "${ROBOT_IP}" --env-file "${ENV_FILE}")
if [[ -n "${LOCAL_IP}" ]]; then
  WRITE_ENV_ARGS+=(--local-ip "${LOCAL_IP}")
fi
"${PYTHON}" "${NETWORK_HELPER}" "${WRITE_ENV_ARGS[@]}"
echo "[set-robot-ip] 已写入配置: ${ENV_FILE} (HC_TJ_ROBOT_IP=${ROBOT_IP})"

PREPARE_ARGS=(prepare --output "${HOME_DDS_PROFILE}" --robot-ip "${ROBOT_IP}" --env-file "${ENV_FILE}" --shell)
if [[ -n "${LOCAL_IP}" ]]; then
  PREPARE_ARGS+=(--local-ip "${LOCAL_IP}")
fi
if [[ "${ALLOW_WIFI}" -eq 1 ]]; then
  PREPARE_ARGS+=(--allow-wifi)
fi

if RESOLVED="$("${PYTHON}" "${NETWORK_HELPER}" "${PREPARE_ARGS[@]}")"; then
  eval "${RESOLVED}"
  echo "[set-robot-ip] 已更新 FastDDS: ${HOME_DDS_PROFILE} (local=${HC_TJ_LOCAL_IP} via ${HC_TJ_WIRED_IFACE} -> robot=${HC_TJ_ROBOT_IP})"
else
  echo "[set-robot-ip] 警告: 暂时无法推导去往 ${ROBOT_IP} 的有线路由，未更新 ${HOME_DDS_PROFILE}（待有线接通后启动脚本会自动生成）。" >&2
fi

if [[ "${UPDATE_NTP}" -eq 1 ]]; then
  NTP_CONTENT="$("${PYTHON}" "${NETWORK_HELPER}" render-timesyncd --robot-ip "${ROBOT_IP}")"
  if [[ -f "${TIMESYNCD_CONF}" ]] && diff -q <(printf '%s\n' "${NTP_CONTENT}") "${TIMESYNCD_CONF}" >/dev/null 2>&1; then
    echo "[set-robot-ip] systemd-timesyncd 已指向 ${ROBOT_IP}，无需重复写入。"
  else
    echo "[set-robot-ip] 更新 ${TIMESYNCD_CONF} 并重启 systemd-timesyncd..."
    sudo mkdir -p "$(dirname -- "${TIMESYNCD_CONF}")"
    printf '%s\n' "${NTP_CONTENT}" | sudo tee "${TIMESYNCD_CONF}" >/dev/null
    sudo systemctl restart systemd-timesyncd
  fi
fi

if [[ "${UPDATE_SSH}" -eq 1 ]]; then
  "${PYTHON}" "${NETWORK_HELPER}" update-ssh --robot-ip "${ROBOT_IP}"
  echo "[set-robot-ip] 已更新 ~/.ssh/config（支持 ssh hc-robot 或 ssh ${ROBOT_IP}）"
fi

echo "[set-robot-ip] 完成。当前推理目标机器人 IP: ${ROBOT_IP}"
