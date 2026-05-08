import torch

from nicheflow.models.backbones.pc_transformer import PointCloudTransformer
from nicheflow.models.flows import CFM, PointCloudFlow
from nicheflow.models.regime_encoder import RegimeEncoder
from nicheflow.models.regime_transition import MarkovTransition
from nicheflow.models.state_guided_flow import StateGuidedNicheFlow


B = 2
M1 = 16
M2 = 18
pca_dim = 20
coord_dim = 2
ohe_dim = 3
n_regimes = 4
regime_emb_dim = 16

backbone = PointCloudTransformer(
    pca_dim=pca_dim,
    ohe_dim=ohe_dim,
    coord_dim=coord_dim,
    output_dim=pca_dim + coord_dim,
    regime_emb_dim=regime_emb_dim,
)

flow = PointCloudFlow(
    backbone=backbone,
    variant=CFM(
        lambda_features=1.0,
        lambda_pos=1.0,
    ),
)

regime_encoder = RegimeEncoder(
    input_dim=pca_dim,
    coord_dim=coord_dim,
    hidden_dim=64,
    n_regimes=n_regimes,
    regime_emb_dim=regime_emb_dim,
)

transition = MarkovTransition(
    n_regimes=n_regimes,
)

model = StateGuidedNicheFlow(
    flow=flow,
    regime_encoder=regime_encoder,
    transition=transition,
    lambda_regime=0.1,
)

batch = {
    "X_t1": torch.randn(B, M1, pca_dim),
    "pos_t1": torch.randn(B, M1, coord_dim),
    "t1_ohe": torch.zeros(B, M1, ohe_dim),
    "X_t2": torch.randn(B, M2, pca_dim),
    "pos_t2": torch.randn(B, M2, coord_dim),
    "t2_ohe": torch.zeros(B, M2, ohe_dim),
    "mask_t1": torch.ones(B, M1),
    "mask_t2": torch.ones(B, M2),
}

batch["t1_ohe"][:, :, 0] = 1.0
batch["t2_ohe"][:, :, 1] = 1.0

losses = model.loss(batch)

print("loss:", losses.loss.item())
print("flow_loss:", losses.flow_loss.item())
print("flow_loss_x:", losses.flow_loss_x.item())
print("flow_loss_pos:", losses.flow_loss_pos.item())
print("regime_kl:", losses.regime_kl.item())
print("source_gamma:", losses.source_gamma.shape)
print("target_gamma:", losses.target_gamma.shape)
print("target_alpha:", losses.target_alpha.shape)