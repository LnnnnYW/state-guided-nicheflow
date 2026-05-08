import torch
from torch import Tensor, nn


class MarkovTransition(nn.Module):
    def __init__(self, n_regimes: int) -> None:
        super().__init__()
        self.n_regimes = n_regimes
        self.transition_logits = nn.Parameter(torch.zeros(n_regimes, n_regimes))

    def transition_matrix(self) -> Tensor:
        return torch.softmax(self.transition_logits, dim=-1)

    def forward(self, source_gamma: Tensor) -> Tensor:
        """
        Parameters
        ----------
        source_gamma:
            Tensor with shape [B, K].

        Returns
        -------
        alpha:
            Predictive target regime prior with shape [B, K].
        """
        if source_gamma.ndim != 2:
            raise ValueError(
                "source_gamma must have shape [B, K], "
                f"but got shape {tuple(source_gamma.shape)}."
            )

        if source_gamma.size(-1) != self.n_regimes:
            raise ValueError(
                f"source_gamma has K={source_gamma.size(-1)}, "
                f"but n_regimes={self.n_regimes}."
            )

        P = self.transition_matrix()
        alpha = source_gamma @ P

        return alpha