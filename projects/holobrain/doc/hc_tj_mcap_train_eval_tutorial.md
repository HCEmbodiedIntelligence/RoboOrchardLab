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

# hc_tj：从 MCAP 转换到 HoloBrain 训练、导出与离线评测

本文汇总 `X1_io`、`X1_old`、`X1`、`X1L` 的 MCAP 数据转换，以及单头相机（`X1_io` / `X1_old` / `X1`）的训练、离线评测与模型导出命令。

## 1. 数据约定

- 一个 `.mcap` 文件对应一个 episode。
- **源话题**：
  - `X1_io`：`io_teleop/joint_states`、`io_teleop/joint_cmd`（无前导 `/`），双手 `/io_teleop/joint_cmd_finger_{right,left}`，相机 `/io_teleop/camera_head/{color,depth,calibration,extrinsics}`。
  - `X1_old` / `X1` / `X1L`：`/observation/joint_states`、`/action/joint_states`，双手 `/action/{right_hand,left_hand}/joint_states`，相机 `/observation/cameras/<cam>/...`（`X1` 头相机支持 `camera_info` 与 `TransformStamped` `extrinsics`，自动兼容 `X1_old` 的 JSON `calibration` / `extrinsics`）。
- **关节契约**：`X1` 系列 `joints` 与 `actions` 列保存 16 维 `Joint1_R..Joint7_R, R_ban, Joint1_L..Joint7_L, L_ban`；`X1L` 额外在尾部保存 4 个腰腿关节 `JGJ_Joint, QGJ_Joint, YGJ_Joint, QG_Joint`（共 20 维，默认训练预测 16 维并用腰腿做 `base_link` FK，也可在 `config_x1l_dataset.py` 中切换 `x1l_20dof` 预测 20 维；对应的实机客户端（`--robot-type X1L_REAL`）与 `eval_hc_tj_async.py` 需加 `--predict-waist`）。手部二值状态 `0.0` 表示张开、`1.0` 表示闭合，同时写入 `joints` 和 `actions`。
- **相机列与参考系**：`X1_io`、`X1_old`、`X1` 输出 `head`、`head_depth`（位姿参考系 `zhi_Link`）；`X1L` 额外输出 `left_wrist`、`left_wrist_depth`、`right_wrist`、`right_wrist_depth`（三路位姿参考系均为 `base_link`）。所有深度图须在采集端配准到本路 RGB 分辨率（`16UC1` PNG，单位 1 mm）。

相关文件：
- `projects/holobrain/scripts/convert_hc_tj_mcap.py`
- `projects/holobrain/configs/hc_tj_mcap_profiles.py`
- `robo_orchard_lab/dataset/hc_tj/hc_tj_ro_dataset.py`
- `projects/holobrain/configs/config_hc_tj_ro_dataset.py`
- `projects/holobrain/configs/config_x1l_dataset.py`
- `projects/holobrain/configs/config_holobrain_qwen_hc_tj.py`

## 2. 环境与路径准备

从仓库根目录执行：

```bash
conda activate holobrain

export REPO_ROOT="$(pwd)"
export MCAP_DIR="<MCAP 录制目录或文件路径>"
export QWEN_DIR="<Qwen2.5-VL-3B-Instruct 本地目录>"
export PRETRAIN_CKPT="<HoloBrain Qwen 预训练 model.safetensors 路径>"

cd "${REPO_ROOT}/projects/holobrain"
```

## 3. 将 MCAP 转为 RODataset

### 3.1 执行转换

以下命令均在 `projects/holobrain` 下运行。`--input` 支持一个或多个 `.mcap` 文件或目录（目录递归查找 `.mcap`）。同一批次共用 `--task-name`（默认 `hc_tj`）和必填的 `--instruction`。

- **`X1_io`、`X1_old`、`X1`**（相机列一致，支持同批混转与自动识别）：

```bash
python scripts/convert_hc_tj_mcap.py \
  --input "${MCAP_DIR}" \
  --output ./data/arrow_dataset/hc_tj \
  --instruction "grasp red snack"
```

- **`X1L`**（含双腕共 6 个相机列，必须单独转换到独立目录）：

```bash
python scripts/convert_hc_tj_mcap.py \
  --robot-type X1L \
  --input ./data/mcap/x1l \
  --output ./data/arrow_dataset/x1l \
  --instruction "grasp red snack"
```

关键参数说明：
- `--robot-type`：可选 `auto`（默认）、`X1_io`、`X1_old`、`X1`、`X1L`。
- `--urdf`：可选覆盖写入 episode 元数据的 URDF。省略时 `X1` 系列优先读取 `hc_assets/hc_tj_description/urdf/hc_tj_robot.urdf`（不存在时回退 `projects/holobrain/assets/hc_tj_robot.urdf`），`X1L` 默认读取 `hc_assets/x1l/urdf/x1l.urdf`。
- `--recover-truncated`：当 MCAP 异常断电缺少尾部 Footer 时，在临时副本中仅恢复已完整写入的顶层 record，不修改源文件。
- `--force-overwrite`：转换全部成功后通过临时 staging 目录原子替换已存在的输出目录。

同步容差（以每帧头部 RGB 为基准，任一必需流超差则丢弃该帧）：双臂状态/动作 `20 ms`，双手动作 `150 ms`，各相机深度与本路 RGB `50 ms`；`X1L` 双腕 RGB 与头部 RGB `50 ms`，`X1L` 各路内外参逐帧匹配 `20 ms`（`X1` 系列头相机内外参在整段 episode 内校验恒定后复用）。转换器实现细节见 `../../.know/hc_tj_mcap_converter_design.md`。

### 3.2 检查转换结果

输出目录结构：

```text
data/arrow_dataset/hc_tj/
├── state.json
├── dataset_info.json
├── meta_db.duckdb
├── conversion_report.json
└── *.arrow
```

查看审计报告：

```bash
python -m json.tool ./data/arrow_dataset/hc_tj/conversion_report.json
```

重点核对 `episode_count`、`total_frames`，以及每条 episode 的 `robot_type`、`recovery.recovered`、`frames.output_frames`、`frames.dropped_by_reason` 和 `frames.nearest_neighbor_error_ms`。

## 4. 配置数据集路径并启动训练

> [!IMPORTANT]
> 训练前请打开 `configs/config_hc_tj_ro_dataset.py`，确认 `dataset_config` 中目标数据集项（如 `"hc_tj"` 或 `"dev_test"`）的 `"data_paths"` 指向第 3 节生成的 RODataset 目录（支持具体路径或 glob 通配）。`configs/config_holobrain_qwen_hc_tj.py` 默认设置 `training_datasets=["dev_test"]`、`deploy_datasets=["dev_test"]`，可在 `--kwargs` 中按需覆盖为 `["hc_tj"]`。

### 4.1 单步 Smoke Test

深度损失包含普通 BCE 算子，请勿设置 `ACCELERATE_MIXED_PRECISION=bf16`。

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_smoke \
  --kwargs "{
    \"training_datasets\":[\"hc_tj\"],
    \"deploy_datasets\":[\"hc_tj\"],
    \"vlm_pretrain\":\"${QWEN_DIR}\",
    \"checkpoint\":\"${PRETRAIN_CKPT}\",
    \"max_step\":1,
    \"step_log_freq\":1,
    \"save_step_freq\":1,
    \"batch_size\":1,
    \"num_workers\":0
  }"
```

### 4.2 正式训练

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_train \
  --kwargs "{
    \"training_datasets\":[\"hc_tj\"],
    \"deploy_datasets\":[\"hc_tj\"],
    \"vlm_pretrain\":\"${QWEN_DIR}\",
    \"checkpoint\":\"${PRETRAIN_CKPT}\",
    \"batch_size\":1,
    \"max_step\":100000,
    \"step_log_freq\":50,
    \"save_step_freq\":5000
  }"
```

模型监督目标为未来 `64 步`（`30 Hz`）的 16 维双臂绝对关节角与二值手部状态，内部结合 `hc_tj_robot.urdf` 计算双臂正运动学几何特征与 FK loss。

## 5. 离线推理评测与部署模型导出

训练保存的 checkpoint 目录下包含 `model.safetensors`，评测与导出均需传入该文件路径（而非目录）：

```bash
export TRAINED_CKPT="<训练 checkpoint 目录>/model.safetensors"
```

### 5.1 使用 `train.py --eval_only` 离线评测

评测全部 episode：

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/train.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_eval_all \
  --eval_only \
  --kwargs "{
    \"vlm_pretrain\":\"${QWEN_DIR}\",
    \"checkpoint\":\"${TRAINED_CKPT}\",
    \"validation_datasets\":[\"hc_tj\"],
    \"batch_size\":1
  }"
```

若只需评测指定 episode（从 `0` 开始编号，不允许空列表、重复或越界），在 `--kwargs` 中增加 `"validation_episode_indices":[1,8]`。评测会输出 `16`、`32`、`64` 步预测跨度下的 `average_joint` / `final_joint`、`average_xyz` / `final_xyz`、`average_quat` / `final_quat` 与 `jerk` / `jerk_xyz`。

### 5.2 导出真机推理模型

`config_holobrain_qwen_hc_tj.py` 已内置 `RTCInferencePlugin` 配置，导出后可直接用于 `inference_server.py` 与 `start_hc_tj_ros_local.sh`：

```bash
HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 \
python scripts/export.py \
  --config configs/config_holobrain_qwen_hc_tj.py \
  --workspace ./workspace/hc_tj_export \
  --kwargs "{
    \"deploy_datasets\":[\"hc_tj\"],
    \"vlm_pretrain\":\"${QWEN_DIR}\",
    \"checkpoint\":\"${TRAINED_CKPT}\"
  }"
```

导出的模型目录位于 `./workspace/hc_tj_export/model`（内含 `model.config.json`、`model.safetensors`、`urdf/` 及 `hc_tj.config.json`）。

## 6. 注意事项

1. **独立验证集**：在训练集上跑 `--eval_only` 仅能验证数据链路与拟合程度，评估泛化需单独转换未参与训练的 MCAP 并在 `config_hc_tj_ro_dataset.py` 中注册。
2. **基础 VLM 权重**：`freeze_vlm=True` 时训练保存的 `model.safetensors` 不含冻结的 `vlm.*` 权重，离线评测与导出仍需提供本地 `QWEN_DIR`（在 `export.py` 导出目录中才会合并保存完整推理权重）。
3. **URDF 一致性**：`dataset_config` 通过 `_dataset("<机型>", data_paths)` 指定 `configs/hc_tj_mcap_profiles.py` 中的机型（现有配置均为 `X1_old`）；URDF、相机列、末端连杆、关节归一化参数 `joint_scale_shift`、FK 链索引和 `T_base2world`（零位 URDF 根 -> profile `reference_frame`）均由该 profile 统一解析，不支持额外传入 URDF。
