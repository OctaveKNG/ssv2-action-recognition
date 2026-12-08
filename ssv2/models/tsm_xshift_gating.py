"""
Ablation de tsm_xshift : gating appris sur la fusion finale.

Seul changement par rapport à tsm_xshift :
  la concaténation brute avant `Dropout → Linear(2D, num_classes)` est
  remplacée par :
    gate  = sigmoid(Linear(2D, 2D))      ← pondération canal par canal
    fused = gate * cat([rgb, flow])

Pourquoi le gating :
  Something-Something mélange des classes discriminées par le mouvement
  (Pulling_left vs _right, Moving_up vs _down) et d'autres par l'apparence
  (Holding vs Covering). Un concat brut laisse au Linear final le soin
  d'ignorer la mauvaise modalité, sur des distributions hétérogènes (RGB
  features ≠ flow features). Le gate supprime adaptativement les canaux non
  pertinents avant la projection finale.

  Poids et biais du gate initialisés à 0 → sigmoid(0) = 0.5, i.e. une moyenne
  équilibrée au début, ce qui préserve la dynamique de départ.
"""

import torch
import torch.nn as nn

from .tsm_xshift import TwoStreamTSMXShift


INPUT_MODE = "two_stream"


class GatedFusion(nn.Module):
    """gate = sigmoid(Linear(2D, 2D)) ; fused = gate * cat([rgb, flow])."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.gate = nn.Linear(2 * feature_dim, 2 * feature_dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, rgb: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        x    = torch.cat([rgb, flow], dim=1)   # (B, 2D)
        gate = torch.sigmoid(self.gate(x))     # (B, 2D) ∈ (0,1)
        return gate * x


class TwoStreamTSMXShiftGated(TwoStreamTSMXShift):
    def __init__(self, num_classes: int = 33, num_frames: int = 4,
                 num_flow_pairs: int = 3, feature_dim: int = 256,
                 n_div: int = 8, cross_n_div: int = 8, dropout: float = 0.5):
        super().__init__(num_classes, num_frames, num_flow_pairs,
                         feature_dim, n_div, cross_n_div, dropout)
        self.gating = GatedFusion(feature_dim)

    def fuse(self, rgb_feat: torch.Tensor, flw_feat: torch.Tensor) -> torch.Tensor:
        return self.gating(rgb_feat, flw_feat)


def build(
    num_classes: int = 33,
    dropout: float = 0.5,
    n_div: int = 8,
    cross_n_div: int | None = None,
    **_,
) -> nn.Module:
    if cross_n_div is None:
        cross_n_div = n_div
    return TwoStreamTSMXShiftGated(
        num_classes=num_classes,
        dropout=dropout,
        n_div=n_div,
        cross_n_div=cross_n_div,
    )
