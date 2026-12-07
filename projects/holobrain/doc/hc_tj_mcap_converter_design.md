<!--
Project RoboOrchard

Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# X1_io、X1、X1L 遥操 MCAP 转换器设计

**状态：设计已确认，转换器已实现。** 三种机型共用 MCAP 读取、同步和 RODataset 打包流程。关节投影、相机数量、参考坐标系和标定同步策略由机型配置决定。本次交付的边界是转换和 RODataset 回读。

## 重构前的转换流程与实包基线

1. 入口展开文件和目录，一个 MCAP 对应一个 episode。计算源文件哈希，用于报告和 episode 标识。启用截断恢复时，通过临时文件读取完整记录。
2. 读取连接表并验证必需 topic 和 ROS 消息类型。原脚本的 `EXPECTED_TOPIC_TYPES` 的键是 X1_io 的实际路径，`_October2026Adapter` 负责把 X1 的 observation/action 布局映射到旧路径。
3. 解码 JPEG、16 位单通道 PNG、关节与手部消息及标定 JSON。原脚本将头相机内外参各归并为一个 episode 常量，按头部 RGB 时间匹配深度、关节状态、动作和双手。
4. 将有效帧写成 `joints`、`actions`、`head`、`head_depth` 四列。逐 episode 释放图像缓冲，写出转换报告，整批打包成功后替换目标目录。

| 机型与已读样例 | 头部 RGB | 头部内参 / 外参 | 同步结果 |
|---|---:|---:|---|
| X1_io · `hc_tj_description_260818_142128_0.mcap` | 340 | 39 / 39 | 339 帧，1 帧关节动作超时 |
| X1 · `teleop_20261119_094314_480339bc97a9091729284ed1c02526ff.mcap` | 472 | 31 / 31 | 472 帧，全部保留 |

已分别用重构前后的转换器打包上述实包。两个数据集共 811 帧，全部 Arrow 列逐行一致，现有训练读取器也已回读两个 episode 的首尾样本。X1L 的相机消息按下述采集约定设计，实包验证待首份录制提供后进行。[现有转换器](../scripts/convert_hc_tj_mcap.py)

## 机型配置与输入契约

机型定义集中在与转换脚本同目录的配置模块，用两个不可变 dataclass 保存配置。每个机型注册一个 `RobotProfile`，包含默认 URDF、状态和动作 topic、双手的 topic 与关节名、源关节选择规则、机身参考系、允许的历史 CDR 尾字节处理，以及有序的相机配置。`CameraProfile` 描述一台相机的 RGB、深度、内参和外参 topic，标定中的相机标识与位姿坐标系，输出列名，以及静态或逐帧匹配策略。读取器由配置生成所需连接和类型，打包器由同一组相机配置生成列定义和行数据。[机型配置](../scripts/hc_tj_mcap_profiles.py)

| 采集项 | X1_io | X1 | X1L |
|---|---|---|---|
| 状态 / 动作 | `io_teleop/joint_states`、`io_teleop/joint_cmd`，均无前导斜杠 | `/observation/joint_states`、`/action/joint_states` | 同 X1 |
| 双手动作 | `/io_teleop/joint_cmd_finger_right`、`/io_teleop/joint_cmd_finger_left` | `/action/right_hand/joint_states`、`/action/left_hand/joint_states` | 同 X1 |
| 相机 | `/io_teleop/camera_head/` | `/observation/cameras/head/` | `/observation/cameras/{head,left_wrist,right_wrist}/` |
| 位姿参考系 | `zhi_Link` | `zhi_Link` | `QG_Link` |
| 默认 URDF | `hc_assets/hc_tj_description/urdf/hc_tj_robot.urdf` | 同 X1_io | `hc_assets/X1L.SLDASM/urdf/X1L.SLDASM.urdf` |

X1_io 相机的图像后缀为 `color`、`depth`，X1 和 X1L 为 `color/compressed`、`depth/compressed`。三种机型的 `calibration` 可携带 RGB 与深度传感器各自的内参以及两者间的变换。采集端需提供已配准到本路 RGB 像素网格的深度 PNG，包括 X1L 的双腕。转换器使用 RGB 内参、畸变和图像分辨率描述两列，从 `extrinsics` 读取相机相对机身的位姿。原生深度需在采集端完成配准。两类 JSON 分别沿用 `hc_camera_calibration/v1` 和 `hc_robot_camera_extrinsics/v1`。例如，X1L 左腕相机在机身参考系下的动态位姿由 `/observation/cameras/left_wrist/extrinsics` 提供。

**关节投影。** 三种机型的 `joints` 和 `actions` 都使用 `Joint1_R … Joint7_R, R_ban, Joint1_L … Joint7_L, L_ban`。右、左手分别从对应 topic 按名称取值，0 表示张开，1 表示闭合。同一对开合值同时写入状态和动作，手部速度、力矩填零。保留 X1_io 既有的源关节顺序检查和特定 topic 的 CDR 尾部兼容。X1 保留动作中身体关节可缺省的按名投影。X1L 按名称提取所需双臂关节，拒绝必需关节缺失、重名和数组长度错误。

| X1 关节 / Link | X1L 关节 / Link |
|---|---|
| `leg_1` / `leg_1_Link` | `JGJ_Joint` / `JGJ_Link` |
| `leg_2` / `leg_2_Link` | `QGJ_Joint` / `QGJ_Link` |
| `zhi` / `zhi_Link` | `QG_Joint` / `QG_Link` |

X1L 新增的 `YGJ_Joint` 连接 `QGJ_Link` 与 `YGJ_Link`。这组映射用于解释原始关节和参考系，16 维输出只保留双臂与双手。相机位姿取自录制，保留其相对于本机型参考系的几何含义。

## 帧同步与输出

每张头部 RGB 产生一个候选帧。所有最近邻匹配等距时取较早样本。图像和关节使用有效的 ROS header 时间戳，缺失或非正时使用 MCAP 记录时间。标定和位姿是无 header 的字符串消息，使用 MCAP 记录时间。X1L 采集端需要让记录时间和图像、关节时间处于同一时基。

| 数据流 | 匹配目标 | 规则 |
|---|---|---|
| 双臂状态、动作 / 双手动作 | 头部 RGB | 最近邻，双臂 20 ms，双手 150 ms |
| X1L 左、右腕 RGB | 头部 RGB | 最近邻，初始容差 50 ms |
| 各路深度 | 同一相机已选 RGB | 最近邻，50 ms |
| X1_io、X1 头相机内外参 | 整个 episode | 验证消息内容一致后复用。X1 固定头部允许约 2 Hz 的标定 |
| X1L 各路内参和位姿 | 各自 RGB 或深度的实际图像时间 | 分别取最近样本，初始容差 20 ms，保留头部及双腕运动 |

图像保存各自的采样时间。相机位姿采用 `BatchFrameTransform(child=相机, parent=机身参考系)`，平移用米，源四元数由 xyzw 转为 wxyz。X1_io 和 X1 保留既有 `eye` 子坐标系和 `zhi_Link` 父坐标系。X1L 三路相机分别记录指向 `QG_Link` 的位姿，按配置匹配各自的子坐标系。X1L 当前采集约定中，头、左腕、右腕的 calibration.camera 分别为 `eye`、`left_wrist`、`right_wrist`，对应 extrinsics.transforms 的 child_frame 分别为 `camera_head`、`camera_left_wrist`、`camera_right_wrist`。合成包已覆盖这些标识，首份实包需要核对标识、深度配准和同步容差。

X1_io 与 X1 保留现有四列。X1L 增加 `left_wrist`、`left_wrist_depth`、`right_wrist`、`right_wrist_depth`，每行具备三台相机的 RGB 和深度。每个 episode 写入对应的 URDF。现有训练读取器固定读取头部视角并校验 `eye` 和 `zhi_Link`，X1L 三视角训练接入单独设计。[训练读取器](../../../robo_orchard_lab/dataset/hc_tj/hc_tj_ro_dataset.py)

## 调用、失败处理与验收

Python 入口新增可选 `robot_type`，CLI 对应 `--robot-type`，可选 `auto`、`X1_io`、`X1`、`X1L`。默认逐文件自动识别，显式机型用于约束输入布局。已有调用可继续传 `urdf_path` 或 `--urdf`，省略时使用配置的默认 URDF。

打包前检查各文件连接表和输出列。出现任一腕部相机 topic 即按 X1L 校验三路完整性。允许 X1_io 与 X1 合并，遇到单相机与三相机混批则列出冲突文件，提示分别转换。混合采集布局、必需流缺失、类型错误、非法手部值或错误坐标系均使转换失败，错误包含源文件、机型和相关 topic。单帧超出同步容差时丢弃该候选帧，报告按相机和数据流记录原因。一个 episode 没有有效帧时，保留原目标目录并报错。

- **历史实包回归**：复现上表帧数与丢帧原因，对照重构前后的逐帧时间、关节名称和数值、双手开合值及头部位姿，并由现有训练读取器回读。
- **X1L 三相机回读**：合成 MCAP 为三路相机写入可区分的图像、内参和随时间变化的位姿，刻意错开各路时间。用通用 RODataset 回读六个相机列，核对每路样本、内外参匹配、坐标方向、16 维关节投影及所选 URDF。
- **失败与兼容性**：覆盖单腕缺流、动态标定超时、非法坐标系和混批拒绝。保留既有截断恢复、历史 CDR 尾字节、多 episode、单文件报告及覆盖失败回滚测试。[转换器集成测试](../../../tests/test_integration/test_projects/holobrain/test_convert_hc_tj_mcap.py)
