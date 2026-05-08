from typing import Any

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from nicheflow.datasets import STTrainDataBatch, STValDataItem
from nicheflow.models import CTClassifierNet, StateGuidedFlowLosses
from nicheflow.tasks.flow_matching import FlowMatching


class StateGuidedFlowMatching(FlowMatching):
    def __init__(
        self,
        flow,
        classifier: CTClassifierNet,
        classifier_ckpt_path: str,
        optimizer: type[Optimizer],
        lr_scheduler: type[LRScheduler] | None = None,
        lr_scheduler_args: dict[str, Any] | None = None,
        nn_chunk_size: int = 5_000,
        spd_chunk_size: int = 1_000,
    ) -> None:
        super().__init__(
            flow=flow,
            classifier=classifier,
            classifier_ckpt_path=classifier_ckpt_path,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            lr_scheduler_args=lr_scheduler_args,
            nn_chunk_size=nn_chunk_size,
            spd_chunk_size=spd_chunk_size,
        )

    def training_step(self, batch: STTrainDataBatch, batch_idx: int) -> torch.Tensor:
        losses = self.flow.loss(batch=batch)

        if isinstance(losses, StateGuidedFlowLosses):
            loss = losses.loss
            log_dict = {
                "train/loss": losses.loss,
                "train/flow_loss": losses.flow_loss,
                "train/flow_loss_x": losses.flow_loss_x,
                "train/flow_loss_pos": losses.flow_loss_pos,
                "train/regime_kl": losses.regime_kl,
            }
        elif isinstance(losses, torch.Tensor):
            loss = losses
            log_dict = {"train/loss": loss}
        elif hasattr(losses, "items"):
            losses_dict = dict(losses.items())

            if "loss" in losses_dict:
                loss = losses_dict["loss"]
            elif "total" in losses_dict:
                loss = losses_dict["total"]
            elif "loss_state_guided" in losses_dict:
                loss = losses_dict["loss_state_guided"]
            else:
                loss = sum(losses_dict.values())

            log_dict = {f"train/{key}": value for key, value in losses_dict.items()}
            log_dict["train/loss"] = loss
        else:
            raise TypeError(f"Unsupported loss type: {type(losses)}")

        self.log_dict(
            log_dict,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=batch["X_t1"].size(0),
        )

        return loss

    def sample_flow(
        self,
        batch: STValDataItem,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        return self.flow.sample(batch=batch)

    def configure_optimizers(self) -> Any:
        optimizer = self._optimizer(params=self.flow.parameters())

        config = {"optimizer": optimizer}

        if self._lr_scheduler is not None and self._lr_scheduler_args is not None:
            config["lr_scheduler"] = {
                "scheduler": self._lr_scheduler(optimizer=optimizer),
                **self._lr_scheduler_args,
            }

        return config
