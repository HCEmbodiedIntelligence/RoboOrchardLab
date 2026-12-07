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

# hc_tj：从 MCAP 到 HoloBrain 训练与离线推理

第 3 节介绍 X1_io、X1 和 X1L 的 MCAP 转换。第 4、5 节使用现有单头相机训练配置，适用于 X1_io 和 X1。

## 1. 数据约定

- 一个 MCAP 文件对应一个 episode。
- X1_io 从 `io_teleop/joint_states` 和 `io_teleop/joint_cmd` 读取手臂状态和动作，从 `/io_teleop/joint_cmd_finger_right` 和 `/io_teleop/joint_cmd_finger_left` 读取双手开合。前两个 topic 在录制中没有前导斜杠。
- X1 和 X1L 从 `/observation/joint_states` 和 `/action/joint_states` 读取手臂状态和动作，分别从 `/action/right_hand/joint_states` 和 `/action/left_hand/joint_states` 读取右手和左手。
- 保留双臂与末端共 16 维，顺序为右臂 `Joint1_R..Joint7_R, R_ban`，
  再到左臂 `Joint1_L..Joint7_L, L_ban`；末端值 0 表示打开，1 表示闭合。
- X1_io 和 X1 输出 `head`、`head_depth`，相机位姿以 `zhi_Link` 为参考系。X1L 额外输出 `left_wrist`、`left_wrist_depth`、`right_wrist`、`right_wrist_depth`，三台相机的位姿均以 `QG_Link` 为参考系。各路深度图均应已配准到本路 RGB。

相关实现：

```text
scripts/convert_hc_tj_mcap.py
configs/config_hc_tj_ro_dataset.py
configs/config_holobrain_qwen_hc_tj.py
../../robo_orchard_lab/dataset/hc_tj/hc_tj_ro_dataset.py
```

## 2. 准备环境和路径

从仓库根目录开始：

```bash
conda activate holobrain

export REPO_ROOT="$(pwd)"
export MCAP_DIR="<X1_io 或 X1 录制目录的绝对路径>"
export QWEN_DIR="<Qwen2.5-VL-3B-Instruct 本地目录>"
export PRETRAIN_CKPT="<HoloBrain Qwen 预训练 model.safetensors>"

cd "${REPO_ROOT}/projects/holobrain"
```

转换使用安装了 `rosbags` 和本项目依赖的 `holobrain` 环境。`QWEN_DIR` 和 `PRETRAIN_CKPT` 用于后续训练。

## 3. 将 MCAP 转为 RODataset

### 3.1 转换一个或多个 episode

以下命令均在 `projects/holobrain` 下运行。`--input` 后可列出一个或多个文件或目录，目录会递归查找小写 `.mcap` 文件。每次转换的所有 episode 共用同一个 `--task-name`（默认 `hc_tj`）和必填的 `--instruction`，请按实际录制任务填写指令。

**X1_io 和 X1** 可放在同一批次中。默认按每个文件的 topic 自动识别机型，下面的输出目录与后续训练示例一致。

```bash
python scripts/convert_hc_tj_mcap.py \
  --input "${MCAP_DIR}" \
  --output ./data/arrow_dataset/hc_tj \
  --instruction "用左手抓起桌上的物体"
```

**X1L** 需要单独转换，使用独立输出目录。把 `--input` 换成一个文件即可只转换一个 episode。

```bash
python scripts/convert_hc_tj_mcap.py \
  --robot-type X1L --input ./data/mcap/x1l \
  --output ./data/arrow_dataset/x1l \
  --instruction "用左手抓起桌上的物体"
```

- `--robot-type` 可取 `auto`（默认）、`X1_io`、`X1`、`X1L`。显式指定机型时会校验输入布局。
- 默认 URDF 位于仓库根目录的 `hc_assets/` 下。X1_io、X1 使用 `hc_tj_description/urdf/hc_tj_robot.urdf`，X1L 使用 `X1L.SLDASM/urdf/X1L.SLDASM.urdf`。若文件放在其他位置，可用 `--urdf /path/to/robot.urdf` 指定本批次的模型。
- 文件未正常闭合或尾部截断时，可加 `--recover-truncated` 从完整记录恢复，源文件保持原样。目标目录已存在时，只有加 `--force-overwrite` 才会在转换成功后替换原数据集。

每张头部 RGB 对应一个候选帧。手臂状态和动作与头部 RGB 的最近邻容差为 20 ms，双手为 150 ms。每台相机的深度与本路 RGB 的容差为 50 ms。X1_io 和 X1 在整个 episode 内复用固定头部的内外参，因此 2 Hz 标定也可用于高帧率图像。X1L 的腕部 RGB 与头部 RGB 的容差为 50 ms，三路相机的内外参分别按各自 RGB 或深度图像的实际时间匹配，容差为 20 ms。任一必需流超限就丢弃该候选帧。[多机型转换设计](hc_tj_mcap_converter_design.md)

### 3.2 检查转换结果

输出目录应至少包含：

```text
data/arrow_dataset/hc_tj/
├── state.json
├── dataset_info.json
├── meta_db.duckdb
├── conversion_report.json
└── *.arrow
```

查看刚生成的数据集报告。检查 X1L 时，将路径中的 `hc_tj` 替换为 `x1l`。

```bash
python -m json.tool ./data/arrow_dataset/hc_tj/conversion_report.json
```

重点查看 `conversion_report.json` 中的：

- `episode_count` 和 `total_frames`；
- `episodes` 中每项的 `robot_type`、`source.path`、`source.sha256` 和 `recovery.recovered`；
- 每个 episode 的 `frames.output_frames`、`frames.dropped_by_reason` 和 `frames.nearest_neighbor_error_ms`，可用于定位导致丢帧的数据流。

## 4. 启动训练

### 4.1 先运行一步 smoke test

当前深度损失使用普通 BCE；不要设置
`ACCELERATE_MIXED_PRECISION=bf16`，否则 PyTorch autocast 会拒绝该算子。

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_smoke \
  --kwargs "{\
    \"vlm_pretrain\":\"${QWEN_DIR}\",\
    \"checkpoint\":\"${PRETRAIN_CKPT}\",\
    \"max_step\":1,\
    \"step_log_freq\":1,\
    \"save_step_freq\":1,\
    \"batch_size\":1\
  }"
```

日志应显示：

- `training_datasets: ["hc_tj"]`；
- checkpoint 的 `missing_keys` 和 `unexpected_keys` 均为 0；
- 完成至少一个训练 step 并保存 checkpoint。

### 4.2 正式训练

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_train \
  --kwargs "{\
    \"vlm_pretrain\":\"${QWEN_DIR}\",\
    \"checkpoint\":\"${PRETRAIN_CKPT}\",\
    \"batch_size\":1,\
    \"max_step\":100000,\
    \"step_log_freq\":50,\
    \"save_step_freq\":5000\
  }"
```

这里的网络监督目标是未来 64 步、16 维的双臂绝对目标关节角与二值末端状态，
不是头部相机坐标系下的末端位姿变化量。模型内部会按 hc_tj URDF 做 FK，
用于几何特征和 FK loss。

训练 checkpoint 目录中会包含 `model.safetensors`。离线评测需要传入这个文件，
而不是 checkpoint 目录：

```bash
export TRAINED_CKPT="<训练 checkpoint 目录>/model.safetensors"
```

## 5. 使用 RODataset 做离线推理评测

`train.py --eval_only` 会执行扩散推理，并把预测关节轨迹与数据中的真实
`joint_cmd` 比较；不会更新模型参数。

### 5.1 评测全部 episode

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_eval_all \
  --eval_only \
  --kwargs "{\
    \"vlm_pretrain\":\"${QWEN_DIR}\",\
    \"checkpoint\":\"${TRAINED_CKPT}\",\
    \"validation_datasets\":[\"hc_tj\"],\
    \"batch_size\":1\
  }"
```

### 5.2 只评测指定 episode

episode 编号从 0 开始。例如只评测编号为 1 和 8 的两个 episode：

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_eval_ep_1_8 \
  --eval_only \
  --kwargs "{\
    \"vlm_pretrain\":\"${QWEN_DIR}\",\
    \"checkpoint\":\"${TRAINED_CKPT}\",\
    \"validation_datasets\":[\"hc_tj\"],\
    \"validation_episode_indices\":[1,8],\
    \"batch_size\":1\
  }"
```

空列表、重复编号、负数和越界编号会直接报错。选择多个 episode 时，指标会在
这些 episode 的全部帧上汇总；如果需要逐 episode 指标，应每次只传一个编号并
分别运行。

评测输出包括 16、32、64 步预测长度下的：

- `average_joint`、`final_joint`：关节角误差；
- `average_xyz`、`final_xyz`：FK 后的位置误差；
- `average_quat`、`final_quat`：FK 后的姿态误差；
- `jerk`、`jerk_xyz`：关节和空间轨迹平滑度。

## 6. 结果解释与常见问题

1. **训练集评测不等于泛化能力。** 如果评测使用的就是训练数据，结果只能用于
   检查数据链路、收敛和过拟合情况。正式实验应单独转换未参与训练的 MCAP，
   并注册为独立验证数据集。
2. **不要使用错误 URDF。** hc_tj 的关节顺序、限位、FK 索引和 `zhi_Link`
   外参都依赖 `hc_tj_robot.urdf`。
3. **不要把 checkpoint 目录传给 `checkpoint`。** 应传具体的
   `model.safetensors`。
4. **离线模式仍需要 Qwen 基础权重。** 训练 checkpoint 不包含冻结的
   `vlm.*` 参数，推理时会从 `QWEN_DIR` 重新加载。
5. **显存占用较低是正常的。** 当前配置从 Qwen2.5-VL-3B 初始化，但只保留
   1 层语言 Transformer，并冻结 VLM；batch size 为 1 的纯推理通常只需约
   3 GiB 显存。

