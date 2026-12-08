"""
Meilleur modèle du projet (43,1 % top-1 en validation) : trn_tsm_attention
avec encodage positionnel temporel appris dans la Cross-Frame Spatial Attention.

RGB uniquement : ResNet-18 from scratch + TSM + stochastic depth, attention
temporelle à chaque position spatiale après layer4 (avec position des frames),
puis Multi-Scale TRN sur les sous-ensembles de 2, 3 et 4 frames.

Recette d'entraînement : voir le README (224 px, SGD + warmup, MixUp/CutMix,
random erasing, EMA, drop_path=0.15).
"""

import torch.nn as nn

from .trn_tsm_attention import INPUT_MODE, TRNTSMAttention  # noqa: F401


def build(num_classes: int = 33, drop_path: float = 0.1, dropout: float = 0.5,
          use_tsm: bool = True, shift_div: int = 8,
          use_diff_stream: bool = False, fusion_weight: float = 0.5, **_) -> nn.Module:
    return TRNTSMAttention(
        num_classes=num_classes,
        drop_path=drop_path,
        dropout=dropout,
        use_tsm=use_tsm,
        shift_div=shift_div,
        use_diff_stream=use_diff_stream,
        fusion_weight=fusion_weight,
        temporal_pos=True,
    )
