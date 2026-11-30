# HC-TJ ROS 2 直连部署

HoloBrain 推理机直接加入机器人 ROS 2 DDS 域，不再经过机器人侧 HTTP Gateway：

```text
HC_X1 /observation/* ──DDS 有线专网──> HoloBrain 推理客户端
HC Dashboard /status/control/ownership ──DDS──> HoloBrain 推理客户端
HoloBrain /hc_teleop/joint_cmd* ──DDS──> HC 中间件安全仲裁 ──> /action/*
```

图像、深度、相机内外参和机器人反馈均保持原始标准话题。推理动作仍经过 HC
中间件的所有权、急停、反馈时效、限位、限速与碰撞检查，推理客户端不直接发布
`/action/*`。

## 网络与 DDS

- 机器人推理有线 IP（单参数配置 `HC_TJ_ROBOT_IP`）：当前示例 `192.168.8.7`
- 推理机有线 IP：按去往机器人的路由自动推导（当前示例 `192.168.8.8`，若误走 Wi-Fi 会自动拦截）
- `ROS_DOMAIN_ID=13`
- 机器人配置：`/home/niic/shm_profile.xml`（可通过 `~/HC_X1/scripts/set_robot_network.sh` 单参数更新）
- 推理机一键切换机器人 IP：
  ```bash
  ./projects/holobrain/scripts/set_hc_tj_robot_ip.sh 192.168.8.7
  ```
  该命令同步更新 `~/.config/holobrain/network.env`、`~/fastdds_inference_profile.xml`、
  `/etc/systemd/timesyncd.conf.d/robot-ntp.conf` 和 `~/.ssh/config`（别名 `hc-robot`）。
  启动 `start_hc_tj_ros_local.sh` 时会自动按 `HC_TJ_ROBOT_IP` 生成运行时 FastDDS 配置。

机器人侧 DDS 配置在进程启动时读取；修改后必须重新启动 HC_X1 与 HC 中间件。

## 启动

机器人侧分别启动硬件和中间件：

```bash
cd ~/HC_X1 && ./start.sh
cd ~/HC-teleop-robotic && ./run.sh teleop
```

`run.sh teleop` 不再检查、启动或管理 HoloBrain HTTP Gateway，端口 `8765` 不参与
直连链路。

推理机启动：

```bash
cd ~/workspace/RoboOrchardLab
./projects/holobrain/scripts/start_hc_tj_ros_local.sh 'Pick up the object.'
```

旧命令 `start_hc_tj_http_local.sh` 保留为兼容入口，会直接转到上述 ROS 2 启动脚本。

客户端直接订阅：

- `/observation/cameras/head/color/compressed`
- `/observation/cameras/head/depth/compressed`
- `/observation/cameras/head/calibration`
- `/observation/cameras/head/extrinsics`
- `/observation/joint_states`
- `/observation/hands/joint_states`
- `/status/control/ownership`

模型可以在未授权时持续计算，但动作只有在 Dashboard 开启程序控制、所有权状态为
`AUTO/grant/motion` 且控制心跳有效时才会送入中间件。启动和重连不会自动授权。

legacy 客户端通过 `/hc_teleop/joint_cmd_finger_right` 和对应的左手话题，
分别发送该手 10 个手指关节的位置目标。开启 DAgger 时，每条右手命令再追加
`R_ban`，每条左手命令再追加 `L_ban`，形成各侧 11 项消息。标签按模型开合量
`>= 0.5` 记为 1，否则记为 0，与 `convert_hc_tj_mcap.py` 的手部输入格式一致。
此修改适用于重启客户端后新录制的数据。

启动脚本的 `runtime/holobrain_ros/client_*.log`
每秒输出一次 `[motion-diag]`。`counts.right_hand_close_ticks` 和
`counts.left_hand_close_ticks` 分别统计这一秒内开合量达到 0.5 且成功发布的手部命令数；
缺省表示 0。实际执行情况可对照同一时段 HC 仲裁后的 `/action/right_hand/joint_states`
和实测反馈 `/observation/hands/joint_states`。

双手的 `R_ban`、`L_ban` 可在 `/action/joint_states` 中按名字查看。若 MCAP
要求在同一条右手消息中保存两个开合标签，应在录制器按时间戳合并左右手标签，
只修改写入 MCAP 的消息副本。

## UDP 缓冲调优

图像与关节反馈同走 DDS/UDP。内核默认 UDP 缓冲约 208 KB，会在 30 Hz 深度与彩色图像下溢出，
引发 `/observation/joint_states` 重传卡顿并触发“状态超时”。

- 推理机：安装 `projects/holobrain/scripts/99-ros2-udp.conf` 到 `/etc/sysctl.d/` 并执行
  `sudo sysctl --system`。
- `start_hc_tj_ros_local.sh` 启动时自动为 UDP 传输生成 16 MB 收发缓冲的 FastDDS 配置，
  `interfaceWhiteList` 自动填写本机有线地址（当前示例 `192.168.8.8`），`initialPeersList`
  填写 `HC_TJ_ROBOT_IP`（当前示例 `192.168.8.7`）。
- 机器人侧 `/home/niic/shm_profile.xml` 必须包含
  `<useBuiltinTransports>false</useBuiltinTransports>` 与同样的 16 MB 缓冲。
