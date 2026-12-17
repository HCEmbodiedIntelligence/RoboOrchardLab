# 具身机器人遥操作 MCAP 采集清单（X1 当前实现）

每个 X1 MCAP 对应一段遥操作示教（episode）。当前 X1 默认配置（`HC-teleop-robotic/adapters/robots/x1/middleware.yaml`）共勾选录制 **22 个标准 ROS 2 话题**；其余底盘、腰部、分部件及底层控制话题均保留在系统中用于实时监控，默认不写入 MCAP。

## 一、默认录制进 MCAP 的 22 个话题

| 主题名称（Topic） | 对应的 ROS 消息类型 | QoS / 频率 | 备注 |
| --- | --- | --- | --- |
| `/observation/joint_states` | `sensor_msgs/msg/JointState` | `reliable` / ~100 Hz | **机器人实测关节状态。** `name` 固定为 17 个关节：`Joint1_R`~`Joint7_R`、`Joint1_L`~`Joint7_L`、`leg_1`、`leg_2`、`zhi`（弧度）。同步推送 WebSocket（20 Hz）供 Dashboard 监控。 |
| `/observation/left_arm/pose` | `geometry_msgs/msg/PoseStamped` | `reliable` / ~100 Hz | **左臂末端实际位姿。** 由 `DatasetTopics` 基于 X1 URDF 正运动学计算，`header.frame_id = "base_link"`，末端连杆为 `io_teleop_ee_link_left`。 |
| `/observation/right_arm/pose` | `geometry_msgs/msg/PoseStamped` | `reliable` / ~100 Hz | **右臂末端实际位姿。** 由 `DatasetTopics` 基于 X1 URDF 正运动学计算，`header.frame_id = "base_link"`，末端连杆为 `io_teleop_ee_link_right`。 |
| `/observation/left_arm/twist` | `geometry_msgs/msg/TwistStamped` | `reliable` / ~100 Hz | **左臂末端实际线速度与角速度。** 基于 URDF 几何雅可比与关节速度计算（缺失关节速度时用差分补齐），`header.frame_id = "base_link"`。 |
| `/observation/right_arm/twist` | `geometry_msgs/msg/TwistStamped` | `reliable` / ~100 Hz | **右臂末端实际线速度与角速度。** `header.frame_id = "base_link"`，计算方式同左臂。 |
| `/action/left_arm/pose` | `geometry_msgs/msg/PoseStamped` | `reliable` / ~100 Hz | **左臂末端目标位姿。** 由 `/action/joint_states` 经 X1 URDF 正运动学计算，`header.frame_id = "base_link"`。 |
| `/action/right_arm/pose` | `geometry_msgs/msg/PoseStamped` | `reliable` / ~100 Hz | **右臂末端目标位姿。** `header.frame_id = "base_link"`，计算方式同左臂。 |
| `/action/joint_states` | `sensor_msgs/msg/JointState` | `reliable` / ~100 Hz | **遥操作下发的整机关节目标。** 与 `/observation/joint_states` 关节命名与顺序一致（不再混入 `R_ban`/`L_ban` 虚拟仿真关节）。同步推送 WebSocket（20 Hz）。 |
| `/action/right_hand/joint_states` | `sensor_msgs/msg/JointState` | `reliable` / ~10–30 Hz | **右手开合指令。** `name` 仅包含 `["gripper", "gripper_bin"]`：`gripper` 为 `[0.0, 1.0]` 原始连续开合值，`gripper_bin` 为 `0.0`（张开）或 `1.0`（闭合）；不再发送 10 个物理手指关节。同步推送 WebSocket（10 Hz）。 |
| `/action/left_hand/joint_states` | `sensor_msgs/msg/JointState` | `reliable` / ~10–30 Hz | **左手开合指令。** 格式同右手，仅包含 `["gripper", "gripper_bin"]`。同步推送 WebSocket（10 Hz）。 |
| `/observation/cameras/head/color/compressed` | `sensor_msgs/msg/CompressedImage` | `best_effort` / 30 Hz | **头部彩色图。** 640×400，`format` 为 JPEG（质量 80），`data` 为 JPEG 字节流；作为数据转换时间对齐基准。 |
| `/observation/cameras/head/depth/compressed` | `sensor_msgs/msg/CompressedImage` | `best_effort` / 30 Hz | **头部深度图。** 640×400，16UC1 无损 PNG（已配准到彩色图坐标系，保留原始深度值）。 |
| `/observation/cameras/head/camera_info` | `sensor_msgs/msg/CameraInfo` | `reliable` (`transient_local`) | **头部相机内参与畸变参数。** 由 `hc_tj_camera_bridge` 将 `/cameras/eye/param` 转换发布（640×400，`plumb_bob`）。 |
| `/observation/cameras/head/extrinsics` | `geometry_msgs/msg/TransformStamped` | `reliable` (`transient_local`) / ~100 Hz | **头部相机相对 `base_link` 的动态外参。** `header.frame_id = "base_link"`，`child_frame_id = "camera_head"`，随 `/observation/joint_states` 腰部角度实时通过 URDF FK 更新。 |
| `/observation/cameras/left_wrist/color/compressed` | `sensor_msgs/msg/CompressedImage` | `best_effort` / 30 Hz | **左腕彩色图（D405）。** 640×480，JPEG（质量 80）。注：机载 `d405_stereo.yaml` 默认关闭，需开启并带 `d405:=true` 启动才有流。 |
| `/observation/cameras/left_wrist/depth/compressed` | `sensor_msgs/msg/CompressedImage` | `best_effort` / 30 Hz | **左腕深度图（D405）。** 640×480，16UC1 PNG，采集节点内已执行 `rs2::align(RS2_STREAM_COLOR)` 配准到彩色图。 |
| `/observation/cameras/left_wrist/camera_info` | `sensor_msgs/msg/CameraInfo` | `reliable` / 30 Hz | **左腕相机内参与畸变参数。** 与彩色图同分辨率及内参。 |
| `/observation/cameras/left_wrist/extrinsics` | `geometry_msgs/msg/TransformStamped` | `reliable` (`transient_local`) / ~100 Hz | **左腕相机相对 `base_link` 的动态外参。** `header.frame_id = "base_link"`，`child_frame_id = "left_wrist_color_optical_frame"`，由 URDF 链计算（法兰到相机安装偏置 `left_flange_to_wrist_camera_xyz_rpy` 当前默认全 0，实机标定后填入 `cameras.yaml`）。 |
| `/observation/cameras/right_wrist/color/compressed` | `sensor_msgs/msg/CompressedImage` | `best_effort` / 30 Hz | **右腕彩色图（D405）。** 640×480，JPEG（质量 80），启动条件同左腕。 |
| `/observation/cameras/right_wrist/depth/compressed` | `sensor_msgs/msg/CompressedImage` | `best_effort` / 30 Hz | **右腕深度图（D405）。** 640×480，16UC1 PNG，已配准到彩色图。 |
| `/observation/cameras/right_wrist/camera_info` | `sensor_msgs/msg/CameraInfo` | `reliable` / 30 Hz | **右腕相机内参与畸变参数。** |
| `/observation/cameras/right_wrist/extrinsics` | `geometry_msgs/msg/TransformStamped` | `reliable` (`transient_local`) / ~100 Hz | **右腕相机相对 `base_link` 的动态外参。** `header.frame_id = "base_link"`，`child_frame_id = "right_wrist_color_optical_frame"`（`right_flange_to_wrist_camera_xyz_rpy` 实机标定后填入 `cameras.yaml`）。 |

---

## 二、保留监控但默认不勾选录制的话题（不写入 MCAP）

为了确保机器人上所有可控/可观测数据在 Dashboard 与 WebSocket 中都可实时查看频率与数值，同时不污染 MCAP 体积，以下话题默认**不进 MCAP**：

| 分类 | 主题名称（Topic） | 消息类型 | 当前行为 |
| --- | --- | --- | --- |
| **系统状态** | `/status/base`、`/status/hardware/ready`、`/status/teleop` | `String` / `Bool` | 仅 `websocket` 监控，不录制 |
| **底盘** | `/action/base/command` | `std_msgs/msg/Float64MultiArray` | Dashboard 标准表未勾选录制，`websocket`（10 Hz）实时监控 |
| **底盘** | `/action/base/velocity` | `geometry_msgs/msg/TwistStamped` | Dashboard 自定义表保留且未勾选，`websocket`（10 Hz）实时监控 |
| **腰部** | `/observation/waist/joint_states`、`/action/waist/joint_states` | `sensor_msgs/msg/JointState` | 对应 `leg_1`、`leg_2`、`zhi`；保留且未勾选，`websocket`（10 Hz）实时监控 |
| **左右臂分拆** | `/observation/{left,right}_arm/joint_states`、`/action/{left,right}_arm/joint_states` | `sensor_msgs/msg/JointState` | 保留且未勾选，`websocket`（10 Hz）实时监控 |
| **手部与力控** | `/observation/hands/joint_states`、`/observation/ee_wrenches` | `JointState` / `Float64MultiArray` | 保留且未勾选，`websocket`（10 Hz）实时监控 |
| **头部与 VR** | `/observation/head/pose`、`/action/head/pose`、`/observation/headset/pose`、`/vrdata` | `PoseStamped` / `String` | 保留且未勾选，`websocket`（10 Hz）实时监控 |
| **底层控制与求解器** | `/control/joint_cmd`、`/control/vr/joint_states`、`/control/solver/joint_targets`、`/control/solver/ee_targets`、`/action/ee_poses`、`/observation/ee_poses` | `JointState` / `PoseArray` | 保留且未勾选，`websocket`（10 Hz）实时监控 |
| **历史/可选目录** | `/observation/hands/vibration_feedback`、`/observation/cameras/head/calibration`、`/observation/{left,right}_arm/ee_pose`、`/action/{left,right}_arm/ee_pose`、`/tf` | 各自原类型 | 保留在自定义列表但默认关闭（不监控也不录制） |
