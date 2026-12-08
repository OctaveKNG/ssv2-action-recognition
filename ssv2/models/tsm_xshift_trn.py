"""
Ablation de tsm_xshift : agrégation temporelle par TRN
(Temporal Relational Network, Zhou et al. 2018).

Seul changement par rapport à tsm_xshift :
  le mean-pool temporel de chaque backbone est remplacé par un
  TemporalRelationModule.

Pourquoi TRN ici :
  Something-Something réclame de raisonner sur des *relations* entre frames
  (e.g. "l'objet s'éloigne puis revient" discrimine Pretending_to_throw de
  Throwing). Mean-pool efface cette structure temporelle. TRN calcule un MLP
  sur chaque paire de frames (i,j), i<j, et moyenne les résultats — il apprend
  quelles paires sont discriminantes sans coût d'attention quadratique.

  T_rgb=4 → 6 paires. T_flow=3 → 3 paires. MLP léger (2D→D, ReLU).
"""

import torch
import torch.nn as nn

from .tsm_xshift import TSMBackbone, TwoStreamTSMXShift


INPUT_MODE = "two_stream"


class TemporalRelationModule(nn.Module):
    """
    Pour T frames, calcule un MLP(f_i ⊕ f_j) pour toutes les paires i<j,
    puis moyenne les résultats → (B, D).
    """

    def __init__(self, feature_dim: int, num_segments: int):
        super().__init__()
        self.pairs = [
            (i, j)
            for i in range(num_segments)
            for j in range(i + 1, num_segments)
        ]
        self.relation = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, T, D)
        rels = [
            self.relation(torch.cat([x[:, i], x[:, j]], dim=1))
            for i, j in self.pairs
        ]
        return torch.stack(rels, dim=1).mean(dim=1)  # (B, D)


class TSMBackboneTRN(TSMBackbone):
    def __init__(self, in_channels: int, num_segments: int,
                 feature_dim: int = 256, n_div: int = 8):
        super().__init__(in_channels, num_segments, feature_dim, n_div)
        self.trn = TemporalRelationModule(feature_dim, num_segments)

    def temporal_pool(self, x: torch.Tensor) -> torch.Tensor:
        return self.trn(x)


class TwoStreamTSMXShiftTRN(TwoStreamTSMXShift):
    backbone_cls = TSMBackboneTRN


def build(
    num_classes: int = 33,
    dropout: float = 0.5,
    n_div: int = 8,
    cross_n_div: int | None = None,
    **_,
) -> nn.Module:
    if cross_n_div is None:
        cross_n_div = n_div
    return TwoStreamTSMXShiftTRN(
        num_classes=num_classes,
        dropout=dropout,
        n_div=n_div,
        cross_n_div=cross_n_div,
    )
