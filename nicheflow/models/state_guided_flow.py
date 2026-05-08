import torch
from torch import Tensor, nn

from nicheflow.datasets import STTrainDataBatch
from nicheflow.models.flows import PointCloudFlow
from nicheflow.models.regime_encoder import RegimeEncoder
from nicheflow.models.regime_transition import MarkovTransition


class StateGuidedFlowLosses:
    def __init__(
        self,
        loss: Tensor,
        flow_loss: Tensor,
        flow_loss_x: Tensor,
        flow_loss_pos: Tensor,
        regime_kl: Tensor,
        source_gamma: Tensor,
        target_gamma: Tensor,
        target_alpha: Tensor,
    ) -> None:
        self.loss = loss
        self.flow_loss = flow_loss
        self.flow_loss_x = flow_loss_x
        self.flow_loss_pos = flow_loss_pos
        self.regime_kl = regime_kl
        self.source_gamma = source_gamma
        self.target_gamma = target_gamma
        self.target_alpha = target_alpha

class StateGuidedNicheFlow(nn.Module):
    def __init__(
        self,
        flow: PointCloudFlow,
        regime_encoder: RegimeEncoder,
        transition: MarkovTransition,
        lambda_regime: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        self.flow = flow
        self.regime_encoder = regime_encoder
        self.transition = transition
        self.lambda_regime = lambda_regime
        self.eps = eps

    @property
    def backbone(self):
        return self.flow.backbone
    
    def sample(self, batch):
        source_out = self.regime_encoder(
            x=batch["X_t1"],
            pos=batch["pos_t1"],
            mask=batch.get("mask_t1", None),
        )

        target_alpha = self.transition(source_out.gamma)
        target_state_emb = target_alpha @ self.regime_encoder.regime_embedding.weight

        return self.flow.sample(
            batch=batch,
            source_state_emb=source_out.state_emb,
            target_state_emb=target_state_emb,
        )

    def regime_kl_loss(
        self,
        target_gamma: Tensor,
        target_alpha: Tensor,
    ) -> Tensor:
        """
        KL(q_phi(Z_target | M_target) || alpha_target).
        """
        target_gamma = target_gamma.clamp_min(self.eps)
        target_alpha = target_alpha.clamp_min(self.eps)

        kl = target_gamma * (target_gamma.log() - target_alpha.log())
        return kl.sum(dim=-1).mean()

    def loss(self, batch: STTrainDataBatch) -> StateGuidedFlowLosses:
        source_out = self.regime_encoder(
            x=batch["X_t1"],
            pos=batch["pos_t1"],
            mask=batch.get("mask_t1", None),
        )

        target_out = self.regime_encoder(
            x=batch["X_t2"],
            pos=batch["pos_t2"],
            mask=batch.get("mask_t2", None),
        )

        target_alpha = self.transition(source_out.gamma)

        flow_losses = self.flow.loss(
            batch=batch,
            source_state_emb=source_out.state_emb,
            target_state_emb=target_out.state_emb,
        )

        regime_kl = self.regime_kl_loss(
            target_gamma=target_out.gamma,
            target_alpha=target_alpha,
        )

        loss = flow_losses["loss"] + self.lambda_regime * regime_kl

        return StateGuidedFlowLosses(
            loss=loss,
            flow_loss=flow_losses["loss"],
            flow_loss_x=flow_losses["loss_x"],
            flow_loss_pos=flow_losses["loss_pos"],
            regime_kl=regime_kl,
            source_gamma=source_out.gamma,
            target_gamma=target_out.gamma,
            target_alpha=target_alpha,
        )
