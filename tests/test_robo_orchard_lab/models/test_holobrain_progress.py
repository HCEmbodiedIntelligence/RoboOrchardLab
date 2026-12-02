# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (
    BatchFeature,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from robo_orchard_lab.models.bip3d.spatial_enhancer import (
    DepthFusionSpatialEnhancer,
)
from robo_orchard_lab.models.holobrain import structure
from robo_orchard_lab.models.holobrain.processor import (
    HoloBrainProcessor,
    HoloBrainProcessorCfg,
)


@pytest.fixture()
def model(monkeypatch):
    torch.manual_seed(7)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=32,
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=3,
            num_key_value_heads=1,
            rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
        ),
        vision_config=dict(
            depth=1,
            hidden_size=24,
            intermediate_size=32,
            num_heads=3,
            out_hidden_size=24,
        ),
        image_token_id=29,
        video_token_id=28,
        vision_start_token_id=27,
    )
    vlm = Qwen2_5_VLForConditionalGeneration(config)
    monkeypatch.setattr(
        structure.Qwen2_5_VLForConditionalGeneration,
        "from_pretrained",
        lambda *args, **kwargs: vlm,
    )
    monkeypatch.setattr(
        structure.AutoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(
            tokenizer=SimpleNamespace(pad_token_id=0)
        ),
    )
    monkeypatch.setattr(
        structure,
        "build",
        lambda cfg: _Decoder() if cfg is not None else None,
    )
    cfg = structure.HoloBrain_Qwen2_5_VL_HC_TaskProgressConfig(
        vlm_pretrain="unused",
        decoder={},
    )
    return structure.HoloBrain_Qwen2_5_VL_HC_TaskProgress(cfg).float().eval()


class _Decoder(nn.Module):
    embed_dims = 8

    def forward(self, feature_maps, **kwargs):
        return {}

    def loss(self, outputs, inputs, **kwargs):
        return {"loss_action": torch.tensor(0.0, requires_grad=True)}

    def post_process(self, outputs, inputs, **kwargs):
        return [{} for _ in outputs["task_progress"]]


@pytest.fixture()
def multimodal_inputs(model):
    ids = torch.tensor(
        [[0, 4, 27, 29, 26, 27, 29, 26, 5], [8, 7, 27, 29, 26, 27, 29, 26, 6]]
    )
    vision = model.vlm.config.vision_config
    pixels = torch.randn(
        16,
        vision.in_channels * vision.temporal_patch_size * vision.patch_size**2,
    )

    class Processor:
        tokenizer = model.vlm_processor.tokenizer

        def __call__(self, **kwargs):
            return BatchFeature(
                data=dict(
                    input_ids=ids,
                    attention_mask=ids != 0,
                    pixel_values=pixels,
                    image_grid_thw=torch.tensor([[1, 2, 2]] * 4),
                )
            )

    model.vlm_processor = Processor()
    size = model.qwen_patch_size
    return {
        "imgs": torch.zeros(2, 2, 3, size, size),
        "text": ["first task", "second task"],
        "image_wh": torch.tensor([[[size, size]] * 2] * 2),
        "projection_mat": torch.eye(4).repeat(2, 2, 1, 1),
    }


class TestHoloBrainProgress:
    def test_processor_preserves_optional_progress(self):
        processor = HoloBrainProcessor(
            HoloBrainProcessorCfg(valid_action_step=2)
        )
        actions = torch.arange(4 * 16 * 8).reshape(1, 4, 16, 8)
        prediction = {"pred_actions": actions}
        assert processor.post_process([prediction], {}).task_progress is None

        progress = torch.tensor(0.625)
        prediction["task_progress"] = progress
        output = processor.post_process([prediction], {})
        torch.testing.assert_close(output.action, actions[0, :2, :, 0])
        assert output.task_progress is progress

    def test_multimodal_vlm_preserves_prompt_token_alignment(self, model):
        ids = torch.tensor([[0, 4, 27, 29, 26, 5]])
        vision = model.vlm.config.vision_config
        pixels = torch.randn(
            4,
            vision.in_channels
            * vision.temporal_patch_size
            * vision.patch_size**2,
        )
        output = model._forward_vlm(
            input_ids=ids,
            attention_mask=ids != 0,
            pixel_values=pixels,
            image_grid_thw=torch.tensor([[1, 2, 2]]),
        )
        assert "task_progress" not in output
        assert all(h.shape[1] == ids.shape[1] for h in output.hidden_states)
        size = model.qwen_patch_size
        features, text = model._vlm_outputs_handler(
            output,
            {"input_ids": ids},
            {"imgs": torch.zeros(1, 1, 3, size, size)},
        )
        assert features[0].shape == (1, 1, model.decoder.embed_dims, 1, 1)
        assert text["embedded"].shape == (1, 5, model.decoder.embed_dims)
        assert text["text_token_mask"].tolist() == [
            [False, True, True, True, True]
        ]

    def test_progress_reads_enhanced_features(self, model, multimodal_inputs):
        model.spatial_enhancer = DepthFusionSpatialEnhancer(
            embed_dims=model.decoder.embed_dims,
            num_depth=4,
            with_feature_3d=False,
        ).eval()
        first = model.predict(multimodal_inputs)
        with torch.no_grad():
            model.spatial_enhancer.fusion_norm.bias.add_(
                torch.arange(model.decoder.embed_dims)
            )
        changed = model.predict(multimodal_inputs)
        progress = torch.stack([result["task_progress"] for result in first])
        changed_progress = torch.stack(
            [result["task_progress"] for result in changed]
        )
        assert progress.shape == (2,)
        assert ((progress > 0) & (progress < 1)).all()
        assert not torch.allclose(progress, changed_progress)

    @pytest.mark.parametrize(
        ("with_cot", "freeze_vlm"),
        [(False, True), (True, True), (True, False)],
    )
    def test_progress_gradients(
        self, model, multimodal_inputs, monkeypatch, with_cot, freeze_vlm
    ):
        model.with_cot = with_cot
        model.vlm.requires_grad_(not freeze_vlm)
        if with_cot:
            generate = model.vlm.generate

            def generate_short_cot(**kwargs):
                kwargs.update(
                    max_new_tokens=3,
                    pad_token_id=0,
                    suppress_tokens=[27, 28, 29],
                )
                return generate(**kwargs)

            monkeypatch.setattr(model.vlm, "generate", generate_short_cot)

        model.train()
        multimodal_inputs["task_progress"] = torch.tensor([0.0, 1.0])
        losses = model(multimodal_inputs)
        losses["loss_task_progress"].backward()
        assert model.progress_query.grad.abs().sum() > 0
        assert len(model.progress_cross_attn) == 2
        for layer in model.progress_cross_attn:
            assert layer.attention.in_proj_weight.grad.abs().sum() > 0
        assert model.progress_head[0].weight.grad.abs().sum() > 0
        assert model.feat_mapping[0].weight.grad.abs().sum() > 0
        assert any(p.grad is not None for p in model.vlm.parameters()) == (
            not freeze_vlm
        )
        state = model.state_dict()
        assert "progress_query" in state
        assert "progress_head.0.weight" in state
        assert not any(k.startswith("vlm.") for k in state)

    def test_unlabeled_loss_keeps_progress_branch_in_backward_graph(
        self, model, multimodal_inputs
    ):
        model.train()
        losses = model(multimodal_inputs)
        assert losses["loss_task_progress"].item() == 0
        losses["loss_task_progress"].backward()
        for parameter in (
            model.progress_query,
            *model.progress_cross_attn.parameters(),
            *model.progress_head.parameters(),
        ):
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) == 0

    @pytest.mark.parametrize("column", [False, True])
    def test_loss_and_prediction_contract(self, model, monkeypatch, column):
        progress = torch.tensor([0.2, 0.7], requires_grad=True)
        outputs = {"task_progress": progress}
        monkeypatch.setattr(
            model,
            "_forward",
            lambda inputs: (
                (outputs, None, {}, None)
                if model.training
                else (outputs, None, {})
            ),
        )
        model.train()
        target = torch.tensor([0.0, 1.0])
        losses = model.loss(
            {"task_progress": target[:, None] if column else target}
        )
        torch.testing.assert_close(
            losses["loss_task_progress"], torch.tensor(0.065)
        )
        losses["loss_task_progress"].backward()
        assert progress.grad is not None
        assert model.loss({})["loss_task_progress"].item() == 0
        model.eval()
        results = model.predict({})
        torch.testing.assert_close(
            torch.stack([r["task_progress"] for r in results]), progress
        )

    @pytest.mark.parametrize(
        "target", [[0.2], [[0.1, 0.2]], [float("nan"), 0.5], [-0.1, 1.1]]
    )
    def test_invalid_targets(self, model, monkeypatch, target):
        monkeypatch.setattr(
            model,
            "_forward",
            lambda inputs: (
                {"task_progress": torch.tensor([0.2, 0.7])},
                None,
                {},
                None,
            ),
        )
        with pytest.raises(ValueError, match="task_progress"):
            model.loss({"task_progress": target})
