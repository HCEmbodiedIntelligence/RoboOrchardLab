# Project RoboOrchard
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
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

from __future__ import annotations
import logging

import torch
from accelerate import Accelerator
from pydantic import Field
from typing_extensions import deprecated

from robo_orchard_lab.pipeline.hooks.mixin import (
    ClassType,
    HookContext,
    ModelOutput,
    ModelOutputHasLossKeys,
    PipelineHookArgs,
    PipelineHooks,
    PipelineHooksConfig,
)

__all__ = [
    "LossTracker",
    "LossTrackerConfig",
    "LossMovingAverageTrackerConfig",
    "LossMovingAverageTracker",
]


logger = logging.getLogger(__name__)


class LossTracker(PipelineHooks):
    """Aggregate model-output losses across completed accumulation windows.

    The hook reads only ``PipelineHookArgs.model_outputs`` at ``on_step``
    after-hooks. For outputs implementing ``ModelOutputHasLossKeys``, the
    declared ``loss_keys()`` select tracked entries; otherwise keys containing
    ``"loss"`` are selected. The separate backward loss returned as the second
    value of ``SimpleStepProcessor.forward`` is not part of this contract and
    is never inspected by this hook.

    Selected losses are accumulated as detached local sum/count tensors. One
    packed distributed reduction runs only when a completed accumulation window
    reaches the logging boundary. Logging and reset happen from
    ``on_optimizer_step`` after-hooks once the trainer knows whether the
    optimizer boundary committed.

    Aggregation state is not included in the trainer checkpoint. If a
    checkpoint interrupts a logging window, the resumed window contains only
    the values observed after recovery. Its configured logging boundary and
    metric names do not change.

    Each logging window establishes its complete loss-key set on the first
    update. Every later update in that window must provide exactly the same
    set; key presence is not synchronized across ranks, so callers must keep
    the set identical on every rank. The former two-argument ``update`` call
    shape remains accepted for source compatibility, but the accelerator is
    ignored and the retired mutable cache fields are not part of the
    supported contract. A custom ``update`` override must delegate to
    ``super().update`` to contribute to this canonical aggregation; the
    tracker does not reconstruct arbitrary override-owned state.
    """

    cfg: LossTrackerConfig

    def __init__(self, cfg: LossTrackerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.reset_cached_loss()

        self.register_hook(
            "on_step", HookContext.from_callable(after=self._on_step_end)
        )
        self.register_hook(
            "on_optimizer_step",
            HookContext.from_callable(after=self._on_optimizer_step_end),
        )

    def reset_cached_loss(self) -> None:
        """Reset the current optimizer-step loss aggregation window."""

        self.cached_loss: dict[str, float] = {}
        self.moving_average_count: dict[str, float] = {}

    def update(
        self,
        accelerator: Accelerator,
        model_outputs: ModelOutput,
    ) -> None:
        """Track and update the loss values.

        ``accelerator`` is accepted only for compatibility with the former
        ``update(accelerator, model_outputs)`` public API. It is ignored:
        distributed reduction belongs to the completed-window hook,
        after all local micro-step losses have been accumulated.

        Args:
            accelerator: Retired compatibility argument. When
                ``model_outputs`` is omitted, the sole positional argument is
                interpreted as the canonical model output instead.
            model_outputs (ModelOutput): Model outputs containing scalar loss
                entries or entries that can be reduced to a scalar mean. This
                value does not include the processor's separate backward-loss
                return value. Non-0-D tensors are reduced with ``mean()``.
                Every update in one logging window must expose the same
                complete loss-key set.

        Raises:
            TypeError: If no model outputs are provided.
            ValueError: If a logging window changes its loss-key set or
                publishes duplicate loss keys.
        """

        # find loss keys
        if isinstance(model_outputs, ModelOutputHasLossKeys):
            loss_keys = list(model_outputs.loss_keys())
        else:
            loss_keys = [k for k in model_outputs.keys() if "loss" in k]
        for k in loss_keys:
            loss = model_outputs[k]
            assert isinstance(loss, torch.Tensor), f"Loss {k} is not a tensor."

            reduced_loss = loss.detach()
            if reduced_loss.numel() != 1:
                logger.warning(
                    f"The loss {k} is not a scalar, "
                    f"got shape {reduced_loss.shape}. "
                    "Using mean value as the loss."
                )
                reduced_loss = reduced_loss.mean()

            reduced_loss = accelerator.reduce(reduced_loss, reduction="mean")
            reduced_loss_value = reduced_loss.item()

            if k not in self.cached_loss:
                self.cached_loss[k] = 0.0
                self.moving_average_count[k] = 0
            cnt = float(self.moving_average_count[k])
            self.cached_loss[k] = (
                cnt / (cnt + 1) * self.cached_loss[k]
                + 1 / (cnt + 1) * reduced_loss_value
            )
            if self.cfg.moving_average:
                self.moving_average_count[k] += 1

    def _on_step_end(self, args: PipelineHookArgs) -> None:
        """Collect loss values at the end of each micro step.

        Loss logging is finalized by ``_on_optimizer_step_end`` after the
        trainer knows whether the optimizer boundary committed.

        Args:
            args (PipelineHookArgs): Arguments containing the current
                micro-step model outputs and training progress.
        """
        if args.exception is not None:
            return

        if args.model_outputs is not None:
            self.update(args.accelerator, args.model_outputs)

    def _on_optimizer_step_end(self, args: PipelineHookArgs) -> None:
        """Log and reset losses after a completed accumulation window."""
        if args.exception is not None:
            return

        if not args.is_optimizer_step_boundary:
            return

        if args.global_step_id % self.cfg.step_log_freq == 0:
            # only log in main process
            if args.accelerator.is_main_process:
                msg = "Epoch[{}/{}] Step[{}] GlobalStep[{}/{}]: ".format(
                    args.epoch_id,
                    args.max_epoch - 1 if args.max_epoch is not None else "NA",
                    args.step_id,
                    args.global_step_id,
                    args.max_step if args.max_step is not None else "NA",
                )
                total_loss = 0
                for k, v in self.cached_loss.items():
                    msg += f"{k}[{v:.4f}]\t"
                    total_loss += v
                    args.accelerator.log(
                        {f"Loss/{k}": v},
                        step=args.global_step_id,
                    )

                if self.cfg.log_total_loss:
                    msg += f"total_loss[{total_loss:.4f}]"
                    args.accelerator.log(
                        {"Loss/Total_Loss": total_loss},
                        step=args.global_step_id,
                    )

                logger.info(msg)
            self.reset_cached_loss()


class LossTrackerConfig(PipelineHooksConfig[LossTracker]):
    """Configuration for completed-window model-output loss logging."""

    class_type: ClassType[LossTracker] = LossTracker

    step_log_freq: int = Field(ge=1, default=5)
    """The frequency in completed accumulation windows to log the loss."""

    log_total_loss: bool = False
    """If True, log the total loss as well."""

    moving_average: bool = True
    """If True, compute moving average of the loss.

    If True, accumulate a sum/count across all updates in the window. If
    False, retain only the latest value for each key with a count of one. The
    window size is controlled by ``step_log_freq`` completed windows.
    """


@deprecated(
    "LossMovingAverageTrackerConfig is deprecated, "
    "please use LossTrackerConfig instead."
)
class LossMovingAverageTrackerConfig(LossTrackerConfig):
    step_log_freq: int = 25
    log_total_loss: bool = True


@deprecated(
    "LossMovingAverageTracker is deprecated, please use LossTracker instead."
)
class LossMovingAverageTracker(LossTracker):
    def __init__(self, cfg: LossMovingAverageTrackerConfig):
        super().__init__(cfg)
