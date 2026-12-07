# 具身机器人遥操作 MCAP 采集清单（X1L 初版）

每个 X1 MCAP 对应一段遥操作示教（episode）。下表列出 HoloBrain 转换器需要的 8 个 ROS 2 主题，每路都应至少有一条消息。

| 主题名称（Topic）                            | 对应的 ROS 消息类型                  | 备注                                                         |
| -------------------------------------------- | ------------------------------------ | ------------------------------------------------------------ |
| `/observation/joint_states`                  | `sensor_msgs/msg/JointState`         | **机器人实测关节状态。** `name` 按固定顺序列出 17 个关节：先 `Joint1_R` 至 `Joint7_R`，再 `Joint1_L` 至 `Joint7_L`，最后是 `leg_1`、`leg_2`、`zhi`。`position` 与名称一一对应，手臂角度用弧度。转换器从中取双臂 14 轴。以上是X1的关节，X1L则需要和实际URDF对应，应该会有18个关节（腰部增加一个） |
| `/observation/left_arm/pose`                 | `geometry_msgs/msg/PoseStamped`      | 左臂法兰末端实际位姿。header 中frame_id 记录相对link的名称，一般用base_link |
| `/observation/left_arm/twist`                | `geometry_msgs/msg/TwistStamped`     | 左臂实际末端速度，header 中frame_id 记录相对link的名称，一般用base_link |
| `/action/left_arm/pose`                      | `geometry_msgs/msg/PoseStamped`      | 左臂目标末端位姿 ，header 中frame_id 记录相对link的名称，一般用base_link |
| `/action/right_arm`                          |                                      | 右臂要求同左臂                                               |
| `/action/joint_states`                       | `sensor_msgs/msg/JointState`         | **遥操作下发的关节目标。** 要求和`/observation/joint_states` 一致 |
| `/action/right_hand/joint_states`            | `sensor_msgs/msg/JointState`         | **右手开合指令。** 在 `name` 中标明 `gripper`和`gripper_bin`，其中gripper记录原始gripper 开合连续值，`gripper_bin` 是gripper的二值化，只能取0（张开）或1（闭合）。 |
| `/action/left_hand/joint_states`             | `sensor_msgs/msg/JointState`         | **左手开合指令。**  在 `name` 中标明 `gripper`和`gripper_bin`，其中gripper记录原始gripper 开合连续值，`gripper_bin` 是gripper的二值化，只能取0（张开）或1（闭合）。 |
| `/observation/cameras/head/color/compressed` | `sensor_msgs/msg/CompressedImage`    | **头部彩色图。** `format` 标明 JPEG，`data` 存放 JPEG 编码字节。每张彩色图的时间戳是匹配关节、手部和深度数据的基准。 |
| `/observation/cameras/head/depth/compressed` | `sensor_msgs/msg/CompressedImage`    | **头部深度图。** `format` 标明 PNG，`data` 解码后须为单通道 16 位无符号整数图。采集端须先将深度配准到彩色图的像素坐标系，两图分辨率一致；转换器保留原始深度值。 |
| `/observation/cameras/head/camera_info`      | `sensor_msgs/msg/CameraInfo`         | 相机内参和畸变矫正参数。                                     |
| `/observation/cameras/head/extrinsics`       | `geometry_msgs/msg/TransformStamped` | 头部相机相对`base_link`的外参。header中的string 记录相对哪个link，一般都用base_link。频率不低于图像频率 |
| `/observation/cameras/left_wrist`            |                                      | 左腕相机，要求同head                                         |
| `/observation/cameras/right_wrist`           |                                      | 右腕相机，要求同head                                         |

## 注意

- **关节数组。** 每条 `JointState` 的 `name` 不得重名，`position` 与 `name` 等长。`velocity`、`effort` 可留空，填写时须与 `name` 等长。手部主题提供的是开合指令，当前转换器将其同时填入 Arrow 的手部状态和动作通道。

- **时间同步。** 图像和关节消息的 `header.stamp` 应使用同一时钟。转换器优先使用该时间戳，缺失或非正时回退到 MCAP 的 `log_time`。以每张头部彩色图为基准，最近的关节状态和关节目标各须在 20 ms 内，深度图须在 50 ms 内。任一路超限，该彩色帧就会被丢弃。  

## HoloBrain 当前要求

当前observation 和action 中的速度，effort 以及笛卡尔空间的信息可以不要。  末端状态使用01表示。



