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

# 为 HoloBrain 添加新机器人数据集并启动训练

本文说明如何将新机器人的 ROS 2 MCAP 录制数据接入 HoloBrain 训练管线，并以仓库内已实现的 `hc_tj`（16 轴双臂 + 双手二值状态）作为参考实例。

> [!IMPORTANT]
> 每种机器人必须使用自身的 URDF、关节名称与顺序、关节上下限、正运动学链、相机内外参及参考坐标系，切勿直接套用 Agilex 或其他机型的运动学与归一化参数。

## 1. 接入链路与涉及文件

```text
MCAP 录制文件（单文件 = 单条 episode）
  ──> MCAP 转换脚本（话题/类型校验 + 时间同步 + EpisodePackaging/DatasetPackaging）
  ──> RODataset（Arrow + DuckDB 元数据 + state.json + conversion_report.json）
  ──> Dataset Adapter（解码多模态时序窗口）
  ──> 训练/验证/部署 Transforms 与 dataset_factory 注册
  ──> 专用训练配置 ──> scripts/train.py & scripts/export.py
```

新增一款机器人通常涉及以下文件（以 `<robot>` 代指，仓库参考实例为 `hc_tj`）：

```text
projects/holobrain/configs/hc_tj_mcap_profiles.py          # 若复用同构录制协议可在此新增 RobotProfile
projects/holobrain/scripts/convert_<robot>_mcap.py         # 或独立 MCAP -> RODataset 转换脚本
robo_orchard_lab/dataset/<robot>/<robot>_ro_dataset.py     # RODataset 时序读取适配器
robo_orchard_lab/dataset/<robot>/__init__.py
projects/holobrain/configs/config_<robot>_ro_dataset.py    # 归一化、FK、Transforms 与数据集注册
projects/holobrain/configs/dataset_factory.py              # 在 apply_dataset_register() 中导入上述模块
projects/holobrain/configs/config_holobrain_qwen_<robot>.py
tests/test_integration/test_projects/holobrain/test_convert_<robot>_mcap.py
```

## 2. 明确数据契约

编码前先固定三类契约（以 `hc_tj` 当前 16 轴标准实现为例）：

1. **状态与动作语义**：
   - 明确观测话题（如 `/observation/joint_states`）、监督动作话题（如 `/action/joint_states` 与左右手话题）、保留关节的固定顺序与物理单位（弧度 / 开合度）。
   - `hc_tj` 统一输出 16 维 `HC_TJ_JOINT_NAMES`：`Joint1_R..Joint7_R, R_ban, Joint1_L..Joint7_L, L_ban`（双臂为绝对关节角，手部 `0.0` 张开 / `1.0` 闭合，躯干轴不进入动作向量；同时在 `config_hc_tj_ro_dataset.py` 中仍保留无夹爪 14 维 `"hc_tj_14dof"` 配置项供兼容对比）。
2. **相机与共同参考系**：
   - 明确深度图是否已在采集端配准到 RGB 像素网格、图像编码（JPEG RGB + `16UC1` PNG 深度，读取时除以 `1000` 转为米）、外参矩阵方向与四元数顺序（`xyzw` vs `wxyz`）。
   - `hc_tj` 单相机配置使用 `head`（`frame_id="eye"`），相机位姿与双臂正运动学统一对齐在躯干参考系 `zhi_Link` 下（`RODataset` 存储 `eye -> zhi_Link`，读取器求逆输出 `T_world2cam` 即 `zhi_Link -> eye`）。
3. **时间同步容差**：
   - 以主相机 RGB 时间戳为候选帧锚点做最近邻匹配，超差帧直接丢弃并计入报告。`convert_hc_tj_mcap.py` 默认容差：双臂状态/动作 `20 ms`、双手动作 `150 ms`、各路深度 `50 ms`（多相机 `X1L` 腕部 RGB `50 ms`、动态标定 `20 ms`）。

## 3. 检查并转换 MCAP 为 RODataset

### 3.1 快速检查录制话题与消息数量

```bash
python - <<'PY'
from pathlib import Path
from rosbags.highlevel import AnyReader

root = Path("<MCAP_DIR>")
for path in sorted(root.rglob("*.mcap")):
    with AnyReader([path]) as reader:
        print(f"\n{path}")
        for conn in reader.connections:
            print(f"  {conn.topic}  {conn.msgtype}  count={conn.msgcount}")
PY
```

### 3.2 打包 RODataset 要点

继承 `EpisodePackaging` 产出逐帧 `DataFrame`（包含 `BatchJointsState` 与 `BatchCameraDataEncoded`）及 `EpisodeMeta`（含 `RobotData` URDF、`TaskData`、`EpisodeData`、`InstructionData`），再交由 `DatasetPackaging` 写出。工程规范要求：
- 源文件只读；若需支持断电截断恢复（如 `--recover-truncated`），仅在临时目录拷贝完整顶层 record 补齐 Footer，绝不改写原包或抢救残缺 chunk。
- 逐 episode 解析后及时释放图像缓冲，避免目录批处理时内存随文件数线性增长。
- 目标目录覆盖（`--force-overwrite`）必须先写临时 staging 目录并生成 `conversion_report.json`，全部成功后再原子重命名替换。

*(若直接使用 `hc_tj` 转换与训练命令，请参见 [hc_tj 训练与评测教程](hc_tj_mcap_train_eval_tutorial.md)。)*

## 4. 实现 Dataset Adapter（`robo_orchard_lab/dataset/<robot>/`）

参考 `HcTjRODataset`（`robo_orchard_lab/dataset/hc_tj/hc_tj_ro_dataset.py`）：
- 使用 `EpisodeChunkSamplerConfig`（或按进度变步长的 `ProcessEpisodeChunkSamplerConfig`）配合 `ROMultiRowDataset` 采样单条 episode 内的历史窗口 `hist_steps` 与预测窗口 `pred_steps`，严禁跨 episode 拼接。
- 解析函数解码图像与关节序列，输出 HoloBrain 标准字典字段：

| 字段 | 形状 / 类型 | 说明 |
| :--- | :--- | :--- |
| `imgs` | `(num_cams, H, W, 3)` `uint8` | OpenCV 解码的 BGR 图像（模型预处理器中翻转为 RGB） |
| `depths` | `(num_cams, H, W)` `float64` | 以米为单位的对齐深度图 |
| `intrinsic` | `(num_cams, 4, 4)` `float64` | 齐次相机内参矩阵 |
| `T_world2cam` | `(num_cams, 4, 4)` `float64` | 共同参考系到相机坐标系的变换矩阵 |
| `joint_state` | `(hist_steps + pred_steps, num_joints)` | 观测关节位置序列 |
| `master_joint_state` | `(hist_steps + pred_steps, num_joints)` | 监督目标动作序列 |
| `text` / `task_name` / `cam_names` / `uuid` | `str` / `str` / `list[str]` / `str` | 任务指令、任务名、相机名列表与 episode 标识 |

## 5. 配置 Transforms、运动学与工厂注册

在 `projects/holobrain/configs/config_<robot>_ro_dataset.py`（参考 `config_hc_tj_ro_dataset.py`）中完成三件事：

1. **从本机 URDF 派生归一化与基座变换**（hc_tj 在 `resolve_kinematics` 中按需读取 URDF，数据集条目本身不读文件，避免注册阶段依赖未使用机器人的资产）：
   - `joint_scale_shift`：手臂关节从 URDF `<limit lower upper>` 计算 `scale = (upper - lower) / 2`、`shift = (upper + lower) / 2`，二值夹爪槽位固定为 `[0.5, 0.5]`。训练归一化与部署反归一化严格共用同一组参数。
   - `MultiArmKinematics`：核对 `pytorch_kinematics.build_chain_from_urdf` 解析出的关节参数下标 `arm_joint_id`、连杆名 `arm_link_keys` 与末端 `finger_keys`，以及基座到共同参考系的 `T_base2world`。
2. **按模式构建 `build_transforms(config, mode, data_config)`**：
   - `training`：`AddItems`（含 `joint_mask`、`state_loss_weights`、`fk_loss_weight`）→ `SimpleStateSampling` → 随机裁剪/外参噪声/关节噪声增强 → `Resize` → `MoveEgoToCam` & `GetProjectionMat` → `MultiArmKinematics` → `ItemSelection`。
   - `validation`：去除随机增强与损失权重，保留确定性几何变换与标签。
   - `deploy`：与 `validation` 共用确定性几何变换，保留 `remaining_actions` / `delay_horizon` 并 `UnsqueezeBatch`。只有当部署输入确实携带 `calibration`（例如手眼标定需在线换算外参）时才加入 `CalibrationToExtrinsic`；hc_tj 直接上传参考系到相机的外参，不需要它。
3. **注册并导入**：
   - 用 `@train_dataset_register()`、`@validation_dataset_register()` 装饰 `build_datasets`，用 `@processor_register()` 装饰 `build_processors`；
   - 在 `projects/holobrain/configs/dataset_factory.py` 的 `apply_dataset_register()` 中添加 `import config_<robot>_ro_dataset  # noqa: F401`。

## 6. 创建训练配置并验证

新建 `projects/holobrain/configs/config_holobrain_qwen_<robot>.py`（参考 `config_holobrain_qwen_hc_tj.py`），深拷贝 `config_holobrain_qwen_common.config` 后覆盖 `training_datasets`、`deploy_datasets`（如需真机 RTC 异步推理，同步配置 `config["async_inference_plugin"]`）。

上线前按三步验证：

1. **校验底层 RODataset 与 Adapter 输出**：
   ```bash
   python - <<'PY'
   import numpy as np
   from robo_orchard_lab.dataset.hc_tj import HcTjRODataset

   ds = HcTjRODataset(["projects/holobrain/data/arrow_dataset/hc_tj"], hist_steps=1, pred_steps=64)
   s = ds[0]
   for k in ("imgs", "depths", "joint_state", "master_joint_state", "intrinsic", "T_world2cam"):
       assert np.all(np.isfinite(s[k])), f"{k} has non-finite values"
       print(k, s[k].shape, s[k].dtype)
   print("text:", s["text"])
   PY
   ```
2. **运行 `max_step=1` Smoke Test**（勿开 `ACCELERATE_MIXED_PRECISION=bf16`，以免深度普通 BCE 报错）：确认 Dataloader、checkpoint 加载、前向/反向传播与 checkpoint 保存均正常。
3. **补齐集成测试**（参考 `tests/test_integration/test_projects/holobrain/test_convert_hc_tj_mcap.py`）：覆盖单文件/多目录转换、缺流/错序拒绝、同步超差丢帧、截断显式恢复及覆盖失败回滚。
