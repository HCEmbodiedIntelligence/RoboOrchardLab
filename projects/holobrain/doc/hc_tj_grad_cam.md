# HC-TJ 异步推理 Grad-CAM 可视化

以下命令在 `projects/holobrain` 目录下、激活 `holobrain` 环境后运行。不需要额外安装 `pytorch-grad-cam`。

## 1. 启动推理服务

使用导出的 HC-TJ 16 轴模型启动 `scripts/inference_server.py`（`--inference_prefix` 需对应模型目录中的 `<prefix>.config.json`，如 `hc_tj` 或 `dev_test`）：

```bash
python scripts/inference_server.py \
  --model_dir /path/to/export/model \
  --inference_prefix hc_tj \
  --port 2000
```

> [!NOTE]
> Grad-CAM 由 `/<server_name>/hc_tj_async/v1`（及受控 `/v2`）端点原生支持，无需传 `--input_profile hc_tj`（该参数仅作用于旧版 14 轴 `/<server_name>` 端点）。

## 2. 离线样本评估并保存热力图

在 `scripts/eval_hc_tj_async.py` 中传入 `--grad-cam-dir` 开启归因（`--sample-index` 可重复指定多个样本，省略时默认评估 `0, 300, 600`）：

```bash
python scripts/eval_hc_tj_async.py \
  --server-url http://127.0.0.1:2000/holobrain/hc_tj_async/v1 \
  --dataset-path data/arrow_dataset/hc_tj \
  --sample-index 0 --sample-index 300 \
  --grad-cam-dir workspace/grad_cam
```

可选目标筛选参数（均需配合 `--grad-cam-dir`，从 0 开始计数）：
- `--grad-cam-joint <0..15>`：仅解释单个关节（顺序与 `HC_TJ_JOINT_NAMES` 一致：`Joint1_R..Joint7_R, R_ban, Joint1_L..Joint7_L, L_ban`）。
- `--grad-cam-step <0..63>`：仅解释单个预测时间步（不得超过模型实际返回的动作步数）。
- 不指定时默认对返回动作序列全部时间步与全部关节的**均方值（`mean_squared_action`）**求导（各关节尺度不同，默认目标可能由幅值较大的关节主导）。

每个样本在 `--grad-cam-dir` 下生成 4 个文件：
- `sample_XXXXXX_head_rgb.png`：输入图像；
- `sample_XXXXXX_head_grad_cam.png`：红黄高亮叠加图（不透明度随归因强度增大，每张图独立归一化，不能跨图比较颜色深浅）；
- `sample_XXXXXX_head_grad_cam.npy`：原始空间网格（`float32`，范围 `[0, 1]`）；
- `sample_XXXXXX_head_grad_cam.json`：归因目标、分数、文件路径及 `empty` 标记（无正向响应时热力图全零，`empty: true`）。

> [!NOTE]
> `HcTjRODataset` 输出的 `imgs` 为 OpenCV BGR 顺序，推理服务内部 `BaseDataPreprocessor(channel_flip=True)` 会将其翻转为 RGB；`eval_hc_tj_async.py` 保存 PNG 时直接按原数组通道写出，空间位置与热力图严格对齐。

## 3. 实现原理与性能影响

- **归因层**：对动作解码器接收的第一层空间视觉特征 `decoder.feature_maps[0]`（形状 `[B, V, C, H, W]`，融合 RGB、深度与语言特征后的空间表征）求目标梯度，空间平均得到通道权重，加权求和经 `ReLU` 后按单图最大值归一化。
- **坐标映射**：默认 HC-TJ `deploy` 变换仅包含 `Resize`，热力图通过双线性插值放回原图尺寸；若自定义 `deploy` 变换加入了裁剪或翻转，需同步调整可视化映射。
- **开销**：未开启时不产生任何梯度开销；开启后需在扩散去噪全过程保留计算图，显存与推理耗时显著增加（评估报告中的 `latency_ms` 包含归因耗时，`effective_action_steps` 会相应减少，不可作为常规部署延迟参考）。推理服务持锁串行执行请求，共享服务上会阻塞其他请求。

单元测试命令（在 `projects/holobrain` 下运行）：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/test_hc_tj_grad_cam.py -q -c /dev/null -p no:cacheprovider
```

## 4. URDF 闭环模拟实时预览

先按第 1 节启动推理服务，再从仓库根目录运行端到端模拟脚本：

```bash
python projects/holobrain/scripts/simulate_hc_tj_async_e2e.py \
  --dataset-path projects/holobrain/data/arrow_dataset/hc_tj \
  --grad-cam
```

- 可附加 `--grad-cam-joint <0..15>`、`--grad-cam-step <0..63>`、`--port 2000`、`--server-name holobrain`。
- GUI 窗口左侧显示最近一次完成推理的 BGR 图像与 Grad-CAM 叠加（标注请求序号与目标），右侧显示同一请求的深度图；等待下一帧响应期间保持上一帧归因结果，避免旧热力图叠到新图像上。
- 传入 `--no-gui` 时同样请求并校验 Grad-CAM，结束汇总 JSON 中包含 `grad_cam_responses` 计数；服务端未返回合法热力图时客户端会直接触发推理故障停止，不会静默降级为普通图像。
