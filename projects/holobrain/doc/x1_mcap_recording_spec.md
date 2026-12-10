# HC-TJ（X1 / X1L）遥操作 MCAP 采集规范

每个 `.mcap` 文件对应一段遥操作示教（episode）。下表以 `convert_hc_tj_mcap.py` 与 `hc_tj_mcap_profiles.py` 的实际校验契约为准。

## 1. 必需 ROS 2 话题清单

转换器要求所选机型配置的以下必需话题**全部存在且每路至少包含 1 条消息**：

| 话题名称 | ROS 2 消息类型 | `X1`（单头相机） | `X1L`（头 + 双腕三相机） | 格式与内容要求 |
| :--- | :--- | :---: | :---: | :--- |
| `/observation/joint_states` | `sensor_msgs/msg/JointState` | 必需 | 必需 | **实测关节状态（弧度）**。<br>• `X1`：`name` 必须严格按固定 17 轴顺序排列：`Joint1_R..Joint7_R, Joint1_L..Joint7_L, leg_1, leg_2, zhi`。<br>• `X1L`：须包含双臂 14 轴（`Joint1_R..7_R, Joint1_L..7_L`），允许包含躯干 4 轴（`JGJ_Joint, QGJ_Joint, QG_Joint, YGJ_Joint`），按名称提取。 |
| `/action/joint_states` | `sensor_msgs/msg/JointState` | 必需 | 必需 | **遥操作关节目标（弧度）**。须包含双臂 14 轴 `Joint1_R..7_R, Joint1_L..7_L`（躯干关节可省略），按名称提取。 |
| `/action/right_hand/joint_states`<br>`/action/left_hand/joint_states` | `sensor_msgs/msg/JointState` | 必需 | 必需 | **右/左手开合指令**。`name` 中须包含二值字段 `R_ban` / `L_ban` 或 `gripper_bin`（值只能是精确的 `0.0` 张开 或 `1.0` 闭合）；若同时携带连续字段 `gripper`，其值须在 `[0.0, 1.0]` 内。其他手指关节可并存。 |
| `/observation/cameras/<cam>/color/compressed` | `sensor_msgs/msg/CompressedImage` | `<cam>=head` | `<cam>∈{head, left_wrist, right_wrist}` | **彩色图像**。`format` 含 `jpeg`/`jpg`，`data` 为合法 JPEG 字节流。头部彩色图时间戳作为整帧同步锚点。 |
| `/observation/cameras/<cam>/depth/compressed` | `sensor_msgs/msg/CompressedImage` | `<cam>=head` | `<cam>∈{head, left_wrist, right_wrist}` | **对齐深度图**。`format` 含 `png`，解码后须为单通道 `uint16`（`16UC1`，单位毫米），且在采集端已配准到本路 RGB 分辨率。 |
| `/observation/cameras/<cam>/camera_info`<br>*或* `.../calibration` | `sensor_msgs/msg/CameraInfo`<br>*或* `std_msgs/msg/String` | `head` 优先 `camera_info`（兼容 JSON `calibration`） | 三路均使用 `.../calibration` (`String` JSON) | **相机内参**。JSON 格式须符合 `hc_camera_calibration/v1`（`camera` 标识：头部为 `"eye"`，双腕分别为 `"left_wrist"`、`"right_wrist"`；RGB 与深度分辨率须一致）。`X1L` 若同时录了头部 `camera_info` 会作为辅助话题自动忽略。 |
| `/observation/cameras/<cam>/extrinsics` | `geometry_msgs/msg/TransformStamped` (`X1`)<br>*或* `std_msgs/msg/String` (`X1`/`X1L`) | `head` 支持 `TransformStamped`（`frame_id` 为 `base_link` 或 `zhi_Link`）或 JSON | 三路均使用 `std_msgs/msg/String` JSON | **相机外参**。<br>• `X1` `TransformStamped`：描述相机在 `base_link`（转换器结合实测腰部 3 轴角转至 `zhi_Link`）或 `zhi_Link` 下的位姿。<br>• JSON 格式须符合 `hc_robot_camera_extrinsics/v1`：`X1` 的 `common_frame` 为 `"zhi_Link"`（`child_frame="camera_head"`）；`X1L` 的 `common_frame` 为 `"QG_Link"`（三路 `child_frame` 分别为 `"camera_head"`、`"camera_left_wrist"`、`"camera_right_wrist"`）。 |

> [!NOTE]
> 笛卡尔末端位姿/速度话题（如 `/observation/{left,right}_arm/{pose,twist}`、`/action/{left,right}_arm/pose`）**不属于** HoloBrain 转换器读取范围，录包中若包含会被安全忽略。历史 `X1_io`（`io_teleop/*`）录制兼容规则见 `../../.know/hc_tj_mcap_converter_design.md`。

## 2. 数组合法性与时钟同步要求

- **`JointState` 数组约束**：每条消息的 `name` 不得重名且所有数值有限（无 `NaN`/`Inf`）；`position` 必填且与 `name` 等长；`velocity` 和 `effort` 可留空 `[]`，若非空则长度必须与 `name` 一致。转换器将手部二值状态同时写入输出数据集的 `joints` 与 `actions`。
- **统一时基与同步容差**：所有带 `header.stamp` 的消息须共享同一同步时钟（缺失或非正时转换器回退取 MCAP `log_time`；无 `header` 的 `String` 标定消息取 `log_time`，故 `X1L` 动态标定的 `log_time` 必须与图像 `header.stamp` 处于同一时基）。
  - 双臂状态/动作相对头部 RGB：`≤ 20 ms`；
  - 左右手动作相对头部 RGB：`≤ 150 ms`；
  - `X1L` 双腕 RGB 相对头部 RGB：`≤ 50 ms`；
  - 各路深度相对本路 RGB：`≤ 50 ms`；
  - `X1L` 各路内外参相对对应图像：`≤ 20 ms`（发布频率不应低于图像帧率）；`X1` 固定头相机在 `zhi_Link` 下的内外参在整段 episode 内须保持恒定。
