import torch
from torch import Tensor, nn


class RegimeEncoderOutput:
    def __init__(
        self,
        logits: Tensor,
        gamma: Tensor,
        state_emb: Tensor,
    ) -> None:
        self.logits = logits
        self.gamma = gamma
        self.state_emb = state_emb


class RegimeEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        coord_dim: int,
        hidden_dim: int,
        n_regimes: int,
        regime_emb_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.coord_dim = coord_dim
        self.hidden_dim = hidden_dim
        self.n_regimes = n_regimes
        self.regime_emb_dim = regime_emb_dim

        self.point_mlp = nn.Sequential(
            nn.Linear(input_dim + coord_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.out = nn.Linear(hidden_dim, n_regimes)
        self.regime_embedding = nn.Embedding(n_regimes, regime_emb_dim)

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        mask: Tensor | None = None,
    ) -> RegimeEncoderOutput:
        """
        Encode each niche into a posterior distribution over latent regimes.

        Parameters
        ----------
        x:
            Tensor with shape [B, M, D], where B is batch size,
            M is the number of points/cells in the niche, and D is feature dimension.

        pos:
            Tensor with shape [B, M, C], where C is coordinate dimension.

        mask:
            Optional tensor with shape [B, M] or [B, M, 1].
            Valid points should be marked by True/1.
            Invalid padded points should be marked by False/0.

        Returns
        -------
        RegimeEncoderOutput
            logits:
                Tensor with shape [B, K].
            gamma:
                Posterior regime probabilities q_phi(Z | M), shape [B, K].
            state_emb:
                Soft regime embedding, shape [B, regime_emb_dim].
        """
        if x.ndim != 3:
            raise ValueError(f"x must have shape [B, M, D], but got shape {tuple(x.shape)}.")

        if pos.ndim != 3:
            raise ValueError(
                f"pos must have shape [B, M, C], but got shape {tuple(pos.shape)}."
            )

        if x.size(0) != pos.size(0) or x.size(1) != pos.size(1):
            raise ValueError(
                "x and pos must have the same batch size and number of points. "
                f"Got x shape {tuple(x.shape)} and pos shape {tuple(pos.shape)}."
            )

        h = torch.cat([x, pos], dim=-1)
        h = self.point_mlp(h)

        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(-1)

            if mask.ndim != 3:
                raise ValueError(
                    "mask must have shape [B, M] or [B, M, 1], "
                    f"but got shape {tuple(mask.shape)}."
                )

            mask = mask.to(device=h.device, dtype=h.dtype)
            h = h * mask

            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = h.sum(dim=1) / denom
        else:
            pooled = h.mean(dim=1)

        logits = self.out(pooled)
        gamma = torch.softmax(logits, dim=-1)

        regime_weight = self.regime_embedding.weight
        state_emb = gamma @ regime_weight

        return RegimeEncoderOutput(
            logits=logits,
            gamma=gamma,
            state_emb=state_emb,
        )