import torch
from torch import Tensor, nn


class FeedForward(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, input_dim)
        self.activation = nn.LeakyReLU()

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)

        return x + residual


class EncoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        ff_hidden_dim: int,
    ) -> None:
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ff = FeedForward(input_dim=embed_dim, hidden_dim=ff_hidden_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        key_padding_mask: Tensor | None = None

        if mask is not None:
            # The mask contains 1s for cells to be considered and 0s for cells
            # to be ignored. MultiheadAttention expects True for tokens to be
            # ignored and False for tokens to be kept. Therefore, we invert the mask.
            key_padding_mask = ~mask.bool()

        attn_output, _ = self.attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        x = x + attn_output
        x = self.ln_1(x)
        x = self.ff(x)
        x = self.ln_2(x)

        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float,
        ff_hidden_dim: int,
    ) -> None:
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_1 = nn.LayerNorm(embed_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

        self.ff = FeedForward(input_dim=embed_dim, hidden_dim=ff_hidden_dim)
        self.ln_3 = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: Tensor,
        enc_output: Tensor,
        self_mask: Tensor | None = None,
        cross_mask: Tensor | None = None,
    ) -> Tensor:
        self_key_padding_mask: Tensor | None = None
        if self_mask is not None:
            self_key_padding_mask = ~self_mask.bool()

        cross_key_padding_mask: Tensor | None = None
        if cross_mask is not None:
            cross_key_padding_mask = ~cross_mask.bool()

        attn_output, _ = self.self_attn(
            x,
            x,
            x,
            key_padding_mask=self_key_padding_mask,
            need_weights=False,
        )
        x = x + attn_output
        x = self.ln_1(x)

        cross_attn_output, _ = self.cross_attn(
            x,
            enc_output,
            enc_output,
            key_padding_mask=cross_key_padding_mask,
            need_weights=False,
        )
        x = x + cross_attn_output
        x = self.ln_2(x)

        x = self.ff(x)
        x = self.ln_3(x)

        return x


class TimeEmbedding(nn.Module):
    def __init__(self, time_emb_dim: int, out_dim: int) -> None:
        super().__init__()

        self.time_emb_dim = time_emb_dim
        self.out_dim = out_dim
        self.out_linear = nn.Linear(2 * time_emb_dim, out_dim)

    def forward(self, t: Tensor) -> Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(1)

        freqs = torch.arange(
            self.time_emb_dim,
            device=t.device,
            dtype=t.dtype,
        )
        freqs = freqs.unsqueeze(0)

        t_freq = t * freqs
        t_emb = torch.cat(
            [
                torch.cos(t_freq),
                torch.sin(t_freq),
            ],
            dim=-1,
        )

        return self.out_linear(t_emb)


class PointCloudTransformer(nn.Module):
    def __init__(
        self,
        pca_dim: int,
        ohe_dim: int,
        coord_dim: int,
        output_dim: int,
        embed_dim: int = 128,
        ff_hidden_dim: int = 256,
        num_heads: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dropout: float = 0.1,
        regime_emb_dim: int = 0,
    ) -> None:
        super().__init__()

        self.pca_dim = pca_dim
        self.ohe_dim = ohe_dim
        self.coord_dim = coord_dim
        self.output_dim = output_dim
        self.regime_emb_dim = regime_emb_dim

        # Recalculate the embedding dimension.
        # The model concatenates expression, time, and position embeddings,
        # so we keep embed_dim divisible by both 3 and num_heads.
        embed_dim = (3 * num_heads) * (embed_dim // (3 * num_heads))
        concat_dim = embed_dim // 3

        self.embed_dim = embed_dim
        self.concat_dim = concat_dim

        if regime_emb_dim > 0:
            self.regime_cond_proj: nn.Linear | None = nn.Linear(
                2 * regime_emb_dim,
                embed_dim,
            )
        else:
            self.regime_cond_proj = None

        self.x_emb = nn.Linear(pca_dim + ohe_dim, concat_dim)
        self.pos_emb = nn.Linear(coord_dim, concat_dim)
        self.time_emb = TimeEmbedding(
            time_emb_dim=embed_dim,
            out_dim=concat_dim,
        )

        self.enc_blocks = nn.ModuleList(
            [
                EncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    ff_hidden_dim=ff_hidden_dim,
                )
                for _ in range(num_encoder_layers)
            ]
        )

        self.dec_blocks = nn.ModuleList(
            [
                DecoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    ff_hidden_dim=ff_hidden_dim,
                )
                for _ in range(num_decoder_layers)
            ]
        )

        self.out_linear = nn.Linear(embed_dim, output_dim)

    def forward(
        self,
        pcs_cond: Tensor,
        pos_cond: Tensor,
        ohe_cond: Tensor,
        pcs_target: Tensor,
        pos_target: Tensor,
        ohe_target: Tensor,
        t_target: Tensor,
        mask_condition: Tensor | None = None,
        mask_target: Tensor | None = None,
        source_state_emb: Tensor | None = None,
        target_state_emb: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        # Concatenate the timestep one-hot encoding to the PCs.
        pcs_cond = torch.cat([pcs_cond, ohe_cond], dim=-1)
        pcs_target = torch.cat([pcs_target, ohe_target], dim=-1)

        # Encode source/condition niche.
        x_cond = self.x_emb(pcs_cond)
        pos_cond = self.pos_emb(pos_cond)
        t_cond = torch.zeros_like(x_cond)

        enc_output = torch.cat(
            [
                x_cond,
                t_cond,
                pos_cond,
            ],
            dim=-1,
        )

        for block in self.enc_blocks:
            enc_output = block(
                x=enc_output,
                mask=mask_condition,
            )

        # Embed target/interpolated niche.
        x_target = self.x_emb(pcs_target)
        pos_target = self.pos_emb(pos_target)

        t_target = self.time_emb(t_target)
        t_target = t_target[:, None, :].expand(
            -1,
            x_target.size(1),
            -1,
        )

        # Decode target niche, optionally conditioned on source/target regime embeddings.
        dec_output = torch.cat(
            [
                x_target,
                t_target,
                pos_target,
            ],
            dim=-1,
        )

        if source_state_emb is not None and target_state_emb is not None:
            if self.regime_cond_proj is None:
                raise ValueError(
                    "source_state_emb and target_state_emb were provided, "
                    "but PointCloudTransformer was initialized with regime_emb_dim=0."
                )

            regime_cond = torch.cat(
                [
                    source_state_emb,
                    target_state_emb,
                ],
                dim=-1,
            )
            regime_bias = self.regime_cond_proj(regime_cond).unsqueeze(1)
            dec_output = dec_output + regime_bias

        for block in self.dec_blocks:
            dec_output = block(
                x=dec_output,
                enc_output=enc_output,
                self_mask=mask_target,
                cross_mask=mask_condition,
            )

        out = self.out_linear(dec_output)

        x_pred = out[:, :, : self.pca_dim]
        pos_pred = out[:, :, self.pca_dim :]

        return x_pred, pos_pred