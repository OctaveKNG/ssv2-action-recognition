"""
Multi-Scale TRN sur ResNet-18 + TSM, RGB uniquement (36,1 % top-1 en validation).

Point de départ de la phase 2 : trn_tsm_attention sans la Cross-Frame Spatial
Attention. ResNet-18 from scratch avec TSM dans chaque bloc résiduel et
stochastic depth, global average pool par frame, puis Multi-Scale TRN
(Zhou et al. 2018) sur les sous-ensembles de 2, 3 et 4 frames.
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
        use_attention=False,
    )
