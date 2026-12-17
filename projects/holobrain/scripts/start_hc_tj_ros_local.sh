#!/usr/bin/env bash
# Start HoloBrain locally and exchange robot observations/actions through ROS 2 DDS.
set -Eeuo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
用法: start_hc_tj_ros_local.sh [--robot-ip <IP>] ['任务指令']
启动本机 HoloBrain 推理服务和 ROS 2 直连客户端。
观测直接订阅 /observation/*；动作通过 HC 中间件程序控制入口下发。
启动前自动按 HC_TJ_ROBOT_IP 推导本机有线 IP、生成 FastDDS 配置并校验 NTP 时钟。
机器人 IP 单一配置源（优先级从高到低）：
  1. --robot-ip <IP>
  2. 环境变量 HC_TJ_ROBOT_IP（兼容旧变量 HC_TJ_NTP_SERVER）
  3. ~/.config/holobrain/network.env（用 set_hc_tj_robot_ip.sh <IP> 一键切换）
  4. 默认 192.168.8.7
EOF
  exit 0
fi

CLI_ROBOT_IP=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --robot-ip)
      [[ $# -ge 2 ]] || { echo "[local-launcher] --robot-ip 需要 IPv4 地址" >&2; exit 2; }
      CLI_ROBOT_IP="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
CONDA_BASE="${HC_TJ_CONDA_BASE:-${HOME}/miniforge3}"
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  set +u
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${HC_TJ_CONDA_ENV:-holobrain}"
  set -u
fi
set +u
source /opt/ros/humble/setup.bash
set -u

PYTHON="${HC_TJ_PYTHON:-/home/hc-em-lap/miniforge3/envs/holobrain/bin/python}"
MODEL_DIR="${HC_TJ_MODEL_DIR:-/home/hc-em-lap/workspace/weights/holobrain/261130_export/model/}"
ROBOT_TYPE="${HC_TJ_ROBOT_TYPE:-}"
URDF_ARGS=()
INFERENCE_PORT="${HC_TJ_INFERENCE_PORT:-2000}"
INSTRUCTION="${*:-${HC_TJ_INSTRUCTION:-grasp red snack}}"
RUNTIME_DIR="${REPOSITORY_ROOT}/runtime/holobrain_ros"
INFERENCE_LOG="${RUNTIME_DIR}/inference_$(date +'%Y%m%d_%H%M%S').log"
CLIENT_LOG="${RUNTIME_DIR}/client_$(date +'%Y%m%d_%H%M%S').log"
TOKEN_FILE="${HC_TJ_CONTROL_TOKEN_FILE:-${HOME}/.config/holobrain/hc_tj_control_token}"
NETWORK_HELPER="${SCRIPT_DIR}/hc_tj_network.py"
USER_DDS_PROFILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-${HC_TJ_DDS_PROFILE:-}}"
RUNTIME_DDS_PROFILE="${RUNTIME_DIR}/fastdds_inference_profile.xml"
INFERENCE_PID=""

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_LOCALHOST_ONLY=0
export PYTHONPATH="${REPOSITORY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export no_proxy="${no_proxy:-},${NO_PROXY:-},localhost,127.0.0.1,::1"
export NO_PROXY="${no_proxy}"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "${INFERENCE_PID}" ]] && kill -0 "${INFERENCE_PID}" 2>/dev/null; then
    echo "[local-launcher] 正在停止本机推理服务..."
    kill -TERM "${INFERENCE_PID}" 2>/dev/null || true
    wait "${INFERENCE_PID}" 2>/dev/null || true
  fi
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

[[ -x "${PYTHON}" ]] || { echo "[local-launcher] 找不到 Python: ${PYTHON}" >&2; exit 2; }
[[ -d "${MODEL_DIR}" ]] || { echo "[local-launcher] 找不到模型目录: ${MODEL_DIR}" >&2; exit 2; }
INFERENCE_PREFIX="${HC_TJ_INFERENCE_PREFIX:-}"
if [[ -z "${INFERENCE_PREFIX}" ]]; then
  INFERENCE_PREFIX="hc_tj"
  if [[ ! -f "${MODEL_DIR}/hc_tj.config.json" && -f "${MODEL_DIR}/dev_test.config.json" ]]; then
    INFERENCE_PREFIX="dev_test"
  fi
fi
if [[ -n "${HC_TJ_URDF_PATH:-}" ]]; then
  [[ -f "${HC_TJ_URDF_PATH}" ]] || { echo "[local-launcher] 找不到机器人 URDF: ${HC_TJ_URDF_PATH}" >&2; exit 2; }
  URDF_ARGS=(--urdf-path "${HC_TJ_URDF_PATH}")
fi
mkdir -p -- "${RUNTIME_DIR}"

NET_COMMON_ARGS=()
if [[ -n "${CLI_ROBOT_IP}" ]]; then
  NET_COMMON_ARGS+=(--robot-ip "${CLI_ROBOT_IP}")
fi
if [[ -n "${USER_DDS_PROFILE}" ]]; then
  RESOLVE_ARGS=(resolve --shell "${NET_COMMON_ARGS[@]}")
  if [[ "${HC_TJ_ALLOW_WIFI:-0}" == "1" ]]; then
    RESOLVE_ARGS+=(--allow-wifi)
  fi
  RESOLVED_NET="$("${PYTHON}" "${NETWORK_HELPER}" "${RESOLVE_ARGS[@]}")"
  eval "${RESOLVED_NET}"
  if [[ "${HC_TJ_SKIP_TIMESYNCD_CHECK:-0}" != "1" ]]; then
    "${PYTHON}" "${NETWORK_HELPER}" check-timesyncd "${NET_COMMON_ARGS[@]}" >/dev/null
  fi
  export FASTRTPS_DEFAULT_PROFILES_FILE="${USER_DDS_PROFILE}"
else
  PREPARE_ARGS=(prepare --output "${RUNTIME_DDS_PROFILE}" --shell "${NET_COMMON_ARGS[@]}")
  if [[ "${HC_TJ_ALLOW_WIFI:-0}" == "1" ]]; then
    PREPARE_ARGS+=(--allow-wifi)
  fi
  if [[ "${HC_TJ_SKIP_TIMESYNCD_CHECK:-0}" != "1" ]]; then
    PREPARE_ARGS+=(--check-timesyncd)
  fi
  RESOLVED_NET="$("${PYTHON}" "${NETWORK_HELPER}" "${PREPARE_ARGS[@]}")"
  eval "${RESOLVED_NET}"
  export FASTRTPS_DEFAULT_PROFILES_FILE="${RUNTIME_DDS_PROFILE}"
fi
export HC_TJ_ROBOT_IP HC_TJ_LOCAL_IP HC_TJ_WIRED_IFACE
if [[ -z "${ROBOT_TYPE}" ]]; then
  if [[ "${HC_TJ_ROBOT_IP}" == "192.168.8.10" ]]; then
    ROBOT_TYPE="X1L_REAL"
  else
    ROBOT_TYPE="X1_REAL"
  fi
fi
[[ -f "${FASTRTPS_DEFAULT_PROFILES_FILE}" ]] || {
  echo "[local-launcher] 找不到 DDS 配置: ${FASTRTPS_DEFAULT_PROFILES_FILE}" >&2
  exit 2
}
if ss -ltnH "sport = :${INFERENCE_PORT}" | grep -q .; then
  echo "[local-launcher] 端口 ${INFERENCE_PORT} 已被占用，请先停止旧推理服务。" >&2
  exit 2
fi

if [[ ! -s "${TOKEN_FILE}" ]]; then
  mkdir -p -- "$(dirname -- "${TOKEN_FILE}")"
  umask 077
  "${PYTHON}" -c 'import secrets; print(secrets.token_urlsafe(32))' >"${TOKEN_FILE}"
fi
IFS= read -r HC_TJ_CONTROL_TOKEN <"${TOKEN_FILE}"
if (( ${#HC_TJ_CONTROL_TOKEN} < 16 )); then
  echo "[local-launcher] 控制令牌必须至少包含 16 个字符: ${TOKEN_FILE}" >&2
  exit 2
fi
chmod 600 "${TOKEN_FILE}"
echo "[local-launcher] Robot=${HC_TJ_ROBOT_IP} Local=${HC_TJ_LOCAL_IP} (${HC_TJ_WIRED_IFACE}) ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"
echo "[local-launcher] DDS=${FASTRTPS_DEFAULT_PROFILES_FILE}"
echo "[local-launcher] 使用 ${ROBOT_TYPE} 机器人配置读取观测和控制话题。"
echo "[local-launcher] 检查机器人有线时钟（${HC_TJ_ROBOT_IP}）：连续 2 秒偏差不超过 10 ms。"
"${PYTHON}" "${SCRIPT_DIR}/hc_tj_clock_check.py" \
  --server "${HC_TJ_ROBOT_IP}"
echo "[local-launcher] 启动 GPU 推理服务，日志: ${INFERENCE_LOG}"
"${PYTHON}" "${SCRIPT_DIR}/inference_server.py" \
  --model_dir "${MODEL_DIR}" \
  --inference_prefix "${INFERENCE_PREFIX}" \
  --server_name holobrain \
  --port "${INFERENCE_PORT}" \
  --require_control true \
  --control_token "${HC_TJ_CONTROL_TOKEN}" \
  > >(tee "${INFERENCE_LOG}" |
    awk '/^\[task_progress\] / { printf "\033[32m%s\033[0m\n", $0; fflush() }') 2>&1 &
INFERENCE_PID=$!

echo "[local-launcher] 等待模型加载完成..."
deadline=$((SECONDS + 300))
while ! curl --noproxy '*' -s --max-time 1 -o /dev/null "http://127.0.0.1:${INFERENCE_PORT}/"; do
  if ! kill -0 "${INFERENCE_PID}" 2>/dev/null; then
    wait "${INFERENCE_PID}" || true
    echo "[local-launcher] 推理服务启动失败，日志末尾：" >&2
    tail -n 50 "${INFERENCE_LOG}" >&2 || true
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "[local-launcher] 模型加载超过 300 秒，日志: ${INFERENCE_LOG}" >&2
    exit 1
  fi
  sleep 1
done

# Model loading may take minutes; do not reuse an earlier clock qualification.
echo "[local-launcher] 模型加载完成，再次确认机器人时钟同步（${HC_TJ_ROBOT_IP}）。"
"${PYTHON}" "${SCRIPT_DIR}/hc_tj_clock_check.py" \
  --server "${HC_TJ_ROBOT_IP}"
echo "[local-launcher] 推理服务已就绪，启动 ROS 2 直连客户端。按 Ctrl+C 全部停止。"
echo "[local-launcher] 模型持续推理；动作下发仍需 HC Dashboard 开启程序控制。"
echo "[local-launcher] 客户端频率、限速与抢占日志: ${CLIENT_LOG}"
# 手部命令格式、观测和控制话题由所选机器人 profile (X1_REAL / X1L_REAL) 决定；
# 首帧最大跳变弧度、跟踪误差阈值、关节最大速度/加速度由机器人中间件 middleware.yaml (ros.intervention) 唯一配置并经 /status/control/ownership 自动同步。
export HC_TJ_CONTROL_TOKEN
"${PYTHON}" "${SCRIPT_DIR}/hc_tj_async_client.py" \
  --robot-type "${ROBOT_TYPE}" \
  --server-url "http://127.0.0.1:${INFERENCE_PORT}/holobrain/hc_tj_async/v2" \
  --instruction "${INSTRUCTION}" \
  "${URDF_ARGS[@]}" \
  --depth-units-per-meter "${HC_TJ_DEPTH_UNITS_PER_METER:-1000}" \
  --enable-dagger \
  --enable-control 2>&1 | tee "${CLIENT_LOG}"
