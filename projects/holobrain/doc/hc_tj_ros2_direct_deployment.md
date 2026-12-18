# HC-TJ ROS 2 直连部署

HoloBrain 推理机通过有线专网直接加入机器人 ROS 2 DDS 域，不经过机器人侧 HTTP Gateway：

```text
HC_X1 /observation/* ──DDS 有线专网──> HoloBrain 推理客户端 (hc_tj_async_client.py)
HC Dashboard /status/control/ownership ──DDS──> HoloBrain 推理客户端
HoloBrain /hc_teleop/joint_cmd* ──DDS──> HC 中间件安全仲裁 ──> /action/*
```

推理动作始终经过 HC 中间件的所有权、急停、反馈时效、限位、限速与碰撞检查，推理客户端不直接发布 `/action/*`。

## 1. 网络、时钟与 UDP 缓冲配置

- **单参数 IP 配置（`HC_TJ_ROBOT_IP`）**：默认 `192.168.8.7`；推理机本机有线网卡与源 IP 按 Linux 路由表自动推导（若路由误走 Wi-Fi 默认拒绝，仅调试时可用 `HC_TJ_ALLOW_WIFI=1` 放行）。
- **ROS 域**：`ROS_DOMAIN_ID=13`，`ROS_LOCALHOST_ONLY=0`。
- **一键切换目标机器人 IP**：
  ```bash
  ./projects/holobrain/scripts/set_hc_tj_robot_ip.sh 192.168.8.7
  ```
  该脚本统一更新：
  1. `~/.config/holobrain/network.env`（写入 `HC_TJ_ROBOT_IP`）；
  2. `~/fastdds_inference_profile.xml`（`16 MB` UDP 收发缓冲 + `128 MB` SHM + 有线网卡白名单与 `initialPeersList`）；
  3. `/etc/systemd/timesyncd.conf.d/robot-ntp.conf` 并重启 `systemd-timesyncd`（详见 [时钟同步说明](clock_sync.md)）；
  4. `~/.ssh/config`（托管别名 `Host hc-robot`）。
- **内核 UDP 缓冲调优**：`30 Hz` 彩色与深度图像同走 DDS/UDP，Linux 默认约 `208 KB` 缓冲易溢出导致 `/observation/joint_states` 重传卡顿并触发反馈超时暂停。
  - 推理机安装 `projects/holobrain/scripts/99-ros2-udp.conf` 到 `/etc/sysctl.d/` 并执行 `sudo sysctl --system`；
  - 机器人侧 `/home/niic/shm_profile.xml` 同样需配置 `<useBuiltinTransports>false</useBuiltinTransports>` 与 `16 MB` UDP 缓冲（修改机器人侧 DDS 配置后须重启 `HC_X1` 与 HC 中间件）。

## 2. 启动流程

1. **机器人侧**分别启动底层硬件与遥操中间件：
   ```bash
   cd ~/HC_X1 && ./start.sh
   cd ~/HC-teleop-robotic && ./run.sh teleop
   ```

2. **推理机侧**从仓库根目录一键启动本地 GPU 推理服务与 ROS 2 客户端：
   ```bash
   ./projects/holobrain/scripts/start_hc_tj_ros_local.sh 'grasp red snack'
   ```
   临时指定机器人 IP 可传 `--robot-ip <IP>`，未传任务指令时默认使用 `HC_TJ_INSTRUCTION`（缺省 `"grasp red snack"`）。

### 常用环境变量（`start_hc_tj_ros_local.sh`）

| 环境变量 | 默认行为 / 默认值 | 说明 |
| :--- | :--- | :--- |
| `HC_TJ_MODEL_DIR` | 脚本内置默认导出目录 | 必查项：指向 `export.py` 导出的 `model/` 目录 |
| `HC_TJ_PYTHON` / `HC_TJ_CONDA_ENV` | `holobrain` 环境 Python | Python 解释器与 Conda 环境名 |
| `HC_TJ_INFERENCE_PREFIX` | 自动优先 `hc_tj`，否则回退 `dev_test` | 匹配模型目录下的 `<prefix>.config.json` |
| `HC_TJ_INFERENCE_PORT` | `2000` | 本机 `inference_server.py` 监听端口 |
| `HC_TJ_ROBOT_TYPE` | 机器人 IP 为 `192.168.8.10` 时 `X1L_REAL`，否则 `X1_REAL` | 客户端 `--robot-type`（从 `LIVE_ROBOT_PROFILES` 选择） |
| `HC_TJ_URDF_PATH` | `profile.urdf` | 覆盖客户端读取关节限位的 URDF 路径 |
| `HC_TJ_DEPTH_UNITS_PER_METER` | `1000` | `16UC1` 深度转米的除数 |
| `HC_TJ_INFERENCE_HZ` / `HC_TJ_CONTROL_HZ` | `15.0` / `100.0` | 覆盖客户端慢环推理频率与快环发布频率 |
| `HC_TJ_STATE_TIMEOUT_S` | `0.6` | 覆盖关节反馈超时秒数 |
| `HC_TJ_CONTROL_TOKEN_FILE` | `~/.config/holobrain/hc_tj_control_token` | 自动生成并复用 `≥16` 字符 Bearer 控制令牌 |

启动脚本执行顺序：推导有线路由并生成 `runtime/holobrain_ros/fastdds_inference_profile.xml`（若未显式设置 `FASTRTPS_DEFAULT_PROFILES_FILE`）→ 首次 NTP 时钟预检 → 启动受控模式 `inference_server.py --require_control true` → 模型就绪后二次 NTP 预检 → 启动 `hc_tj_async_client.py --enable-dagger --enable-control`。

## 3. 话题、门控与运行诊断

`X1_REAL` profile 绑定的 ROS 2 话题：
- **订阅观测**：`/observation/cameras/head/color/compressed`、`/observation/cameras/head/depth/compressed`、`/observation/cameras/head/camera_info`、`/observation/cameras/head/extrinsics`（支持 `base_link` 动态腰部 FK 或 `zhi_Link`）、`/observation/joint_states`。
- **订阅权属**：`/status/control/ownership`（可通过 `--ownership-topic` 覆盖）。
- **发布控制**：本体 `/hc_teleop/joint_cmd`（17 轴：`Joint1_R..7_R, Joint1_L..7_L, leg_1, leg_2, zhi`），左右手 `/hc_teleop/joint_cmd_finger_right` 与 `/hc_teleop/joint_cmd_finger_left`（每侧 10 个灵巧手目标角 + 末尾 `gripper_bin`，开合度 `≥ 0.5` 时 `gripper_bin = 1.0`，否则 `0.0`）。

**门控与日志诊断**：
- 未授权时模型仍持续预热推理，但仅当 HC Dashboard 开启程序控制、权属状态为 `AUTO` + `phase="grant"` + `source="motion"` 且 `10 Hz` 控制心跳有效时，客户端才向 `/hc_teleop/*` 发布指令；DAgger 模式下的保护参数（交接点跳变 `first_point_jump_rad`、跟踪误差 `max_target_error_rad`、关节速度 `max_arm_velocity_rad_s`、加速度 `max_arm_acceleration_rad_s2`）只由 HC 中间件配置，并随权属消息 `motion_limits` 下发；客户端收到完整的一组前不会发布指令（`control_wait=awaiting_robot_motion_limits`），生效值见日志 `[motion-limits-synced]` 与 `[motion-diag].motion_limits`。
- `runtime/holobrain_ros/client_*.log` 每秒输出一行 `[motion-diag]`：可重点观察 `hz`（`color`/`depth`/`joints`/`requests`/`completed`/`published`）、`inference_wait`、`control_wait`、`feedback_pause`、`fault` 以及 `counts.right_hand_close_ticks` / `counts.left_hand_close_ticks`（当秒 `gripper_bin == 1.0` 的发布拍数），并与 HC 仲裁后的 `/action/{right_hand,left_hand}/joint_states` 对照。
