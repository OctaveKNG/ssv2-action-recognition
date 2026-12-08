"""
Multi-Scale TRN + TSM + Cross-Frame Spatial Attention — RGB uniquement.

INPUT_MODE = "rgb_stack" : le pipeline fournit (B, 12, H, W) (4 frames × 3 canaux).
Le forward regroupe en (B, 4, 3, H, W) avant traitement.

Architecture :
  - Backbone ResNet-18 from scratch avec Temporal Shift Module (TSM) optionnel
    et Stochastic Depth dans chaque BasicBlock.
  - Cross-Frame Spatial Attention après layer4, avant le Global Average Pool :
    auto-attention multi-tête sur l'axe temporel à chaque position spatiale (7×7).
  - Multi-Scale TRN (Zhou et al. 2018) : relations sur sous-ensembles de 2, 3 et
    4 frames, logits moyennés sur toutes les combinaisons et toutes les échelles.
  - Stream de différences inter-frames optionnel (use_diff_stream=True),
    désactivé par défaut (risque de surapprentissage sur ~45k vidéos).

Kwargs exposés via --model-arg :
  drop_path=0.1          stochastic depth max (linéaire sur les 8 blocs)
  dropout=0.5            dropout dans TRN et tête diff_stream
  shift_div=8            fraction des canaux décalés : 1/shift_div
  use_tsm=True           active TSM + Cross-Frame Attention dans le backbone
  use_diff_stream=False  active le stream de différences RGB inter-frames
  fusion_weight=0.5      poids du stream de différences si activé
  temporal_pos=False     encodage positionnel temporel dans l'attention
                         (activé par trn_tsm_self_attention)

Variantes : trn_tsm (sans l'attention), trn_tsm_self_attention (avec
encodage positionnel temporel).
"""

from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_MODE = "rgb_stack"  # (B, 12, H, W) — 4 frames × 3 canaux

_NUM_FRAMES = 4


# ------------------------------------------------------------------ DropPath --

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, device=x.device, dtype=x.dtype) < keep
        return x.div(keep) * mask


# ------------------------------------------------------------------ TSM -------

def _temporal_shift(x: torch.Tensor, num_segments: int, shift_div: int) -> torch.Tensor:
    """Temporal Shift Module (Lin et al., ICCV 2019). Sans paramètre, sans FLOP."""
    BT, C, H, W = x.shape
    B = BT // num_segments
    x = x.view(B, num_segments, C, H, W)
    fold = C // shift_div
    out = torch.zeros_like(x)
    out[:, :-1, :fold]          = x[:, 1:, :fold]           # shift forward
    out[:, 1:, fold:2 * fold]   = x[:, :-1, fold:2 * fold]  # shift backward
    out[:, :, 2 * fold:]        = x[:, :, 2 * fold:]
    return out.view(BT, C, H, W)


# ------------------------------------------------------------------ BasicBlock -

class BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1,
                 drop_path: float = 0.0, num_segments: int = 1, shift_div: int = 8):
        super().__init__()
        self.num_segments = num_segments
        self.shift_div = shift_div

        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_c)
        self.drop_path = DropPath(drop_path)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                          nn.BatchNorm2d(out_c))
            if stride != 1 or in_c != out_c else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shifted = (_temporal_shift(x, self.num_segments, self.shift_div)
                   if self.num_segments > 1 else x)
        out = F.relu(self.bn1(self.conv1(shifted)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(self.drop_path(out) + self.shortcut(x), inplace=True)


# ------------------------------------------------------------------ Attention --

class CrossFrameSpatialAttention(nn.Module):
    """
    Auto-attention multi-tête sur l'axe temporel à chaque position spatiale.
    Appliquée après layer4 (feature maps 7×7), avant le global average pool.
    Capture la dynamique du mouvement local sans fusionner les positions spatiales.

    temporal_pos=True ajoute un encodage positionnel temporel appris, injecté
    seulement dans le chemin attention (pas dans le résiduel). Sans lui,
    nn.MultiheadAttention est invariante par permutation des T frames : l'ordre
    temporel est perdu, alors qu'il détermine la classe sur SSv2 (pousser vs
    tirer, poser vs ramasser).
    """
    def __init__(self, dim: int = 512, num_heads: int = 8,
                 dropout: float = 0.1, num_segments: int = 4,
                 temporal_pos: bool = False):
        super().__init__()
        self.num_segments = num_segments
        self.temporal_pos = temporal_pos and num_segments > 1
        if num_segments > 1:
            if self.temporal_pos:
                # (1, T, C), partagé entre positions spatiales ; init ViT std=0.02
                self.temporal_pos_embed = nn.Parameter(torch.zeros(1, num_segments, dim))
                nn.init.trunc_normal_(self.temporal_pos_embed, std=0.02)
            self.norm = nn.LayerNorm(dim)
            self.mha  = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                              batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_segments <= 1:
            return x
        BT, C, H, W = x.shape
        B = BT // self.num_segments
        x = x.view(B, self.num_segments, C, H, W)
        # (B*H*W, T, C)
        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, self.num_segments, C)
        q = self.norm(x + self.temporal_pos_embed if self.temporal_pos else x)
        attn_out, _ = self.mha(q, q, q)
        out = x + attn_out
        out = out.view(B, H, W, self.num_segments, C).permute(0, 3, 4, 1, 2).contiguous()
        return out.view(BT, C, H, W)


# ------------------------------------------------------------------ Backbone ---

class ResNet18Backbone(nn.Module):
    def __init__(self, in_channels: int = 3, drop_path: float = 0.1,
                 num_segments: int = 1, shift_div: int = 8,
                 temporal_pos: bool = False, use_attention: bool = True):
        super().__init__()
        self.num_segments = num_segments
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1))

        dprs = torch.linspace(0, drop_path, 8).tolist()

        def blk(ic, oc, stride, dp):
            return BasicBlock(ic, oc, stride, dp, num_segments, shift_div)

        self.layer1 = nn.Sequential(blk(64,  64,  1, dprs[0]), blk(64,  64,  1, dprs[1]))
        self.layer2 = nn.Sequential(blk(64,  128, 2, dprs[2]), blk(128, 128, 1, dprs[3]))
        self.layer3 = nn.Sequential(blk(128, 256, 2, dprs[4]), blk(256, 256, 1, dprs[5]))
        self.layer4 = nn.Sequential(blk(256, 512, 2, dprs[6]), blk(512, 512, 1, dprs[7]))

        self.attn    = (CrossFrameSpatialAttention(512, 8, num_segments=num_segments,
                                                   temporal_pos=temporal_pos)
                        if use_attention else nn.Identity())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = 512

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn(x)
        return self.avgpool(x).flatten(1)


# ------------------------------------------------------------------ TRN --------

class RelationModule(nn.Module):
    """MLP appliqué aux features concaténées de n frames."""
    def __init__(self, n_frames: int, feat_dim: int,
                 hidden: int = 256, num_classes: int = 33, dropout: float = 0.5):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_frames * feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),              nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class MultiScaleTRN(nn.Module):
    """
    Multi-Scale Temporal Relation Network (Zhou et al., ECCV 2018).
    Modélise les relations sur tous les sous-ensembles de 2, 3 et 4 frames
    puis moyenne les logits sur les combinaisons et les échelles.
    """
    def __init__(self, num_frames: int = 4, feat_dim: int = 512,
                 num_classes: int = 33, scales: tuple = (2, 3, 4),
                 hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.scales = scales
        self.subsets = {n: list(combinations(range(num_frames), n)) for n in scales}
        self.heads = nn.ModuleDict({
            str(n): RelationModule(n, feat_dim, hidden, num_classes, dropout)
            for n in scales
        })

    def forward(self, frame_feats: torch.Tensor) -> torch.Tensor:
        # frame_feats : (B, T, feat_dim)
        total = 0.0
        for n in self.scales:
            scale_logits = sum(
                self.heads[str(n)](torch.cat([frame_feats[:, i] for i in sub], dim=1))
                for sub in self.subsets[n]
            ) / len(self.subsets[n])
            total = total + scale_logits
        return total / len(self.scales)


# ------------------------------------------------------------------ Diff stream -

class DifferenceStream(nn.Module):
    """Backbone séparé sur les T-1 différences RGB inter-frames."""
    def __init__(self, num_frames: int = 4, num_classes: int = 33,
                 drop_path: float = 0.1, dropout: float = 0.5):
        super().__init__()
        self.backbone = ResNet18Backbone(in_channels=3, drop_path=drop_path, num_segments=1)
        feat_dim = self.backbone.feat_dim
        self.head = nn.Sequential(
            nn.Linear(feat_dim * (num_frames - 1), 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        # clip : (B, T, 3, H, W)
        diffs = clip[:, 1:] - clip[:, :-1]          # (B, T-1, 3, H, W)
        B, Td, C, H, W = diffs.shape
        feats = self.backbone(diffs.reshape(B * Td, C, H, W))   # (B*Td, 512)
        return self.head(feats.view(B, -1))


# ------------------------------------------------------------------ Full model -

class TRNTSMAttention(nn.Module):
    def __init__(self, num_classes: int = 33, num_frames: int = _NUM_FRAMES,
                 drop_path: float = 0.1, dropout: float = 0.5,
                 use_diff_stream: bool = False, fusion_weight: float = 0.5,
                 use_tsm: bool = True, shift_div: int = 8,
                 temporal_pos: bool = False, use_attention: bool = True):
        super().__init__()
        self.num_frames = num_frames
        self.use_diff_stream = use_diff_stream
        self.fusion_weight = fusion_weight

        self.backbone = ResNet18Backbone(
            in_channels=3, drop_path=drop_path,
            num_segments=num_frames if use_tsm else 1,
            shift_div=shift_div, temporal_pos=temporal_pos,
            use_attention=use_attention)

        self.trn = MultiScaleTRN(
            num_frames=num_frames, feat_dim=self.backbone.feat_dim,
            num_classes=num_classes, dropout=dropout)

        if use_diff_stream:
            self.diff_stream = DifferenceStream(num_frames, num_classes, drop_path, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (B, 12, H, W) depuis le pipeline rgb_stack
        B, _, H, W = x.shape
        clip = x.view(B, self.num_frames, 3, H, W)

        feats = self.backbone(clip.reshape(B * self.num_frames, 3, H, W))
        feats = feats.view(B, self.num_frames, -1)
        logits = self.trn(feats)

        if self.use_diff_stream:
            logits = logits + self.fusion_weight * self.diff_stream(clip)
        return logits


# ------------------------------------------------------------------ Factory ---

def build(num_classes: int = 33, drop_path: float = 0.1, dropout: float = 0.5,
          use_tsm: bool = True, shift_div: int = 8,
          use_diff_stream: bool = False, fusion_weight: float = 0.5,
          temporal_pos: bool = False, **_) -> nn.Module:
    return TRNTSMAttention(
        num_classes=num_classes,
        temporal_pos=temporal_pos,
        drop_path=drop_path,
        dropout=dropout,
        use_tsm=use_tsm,
        shift_div=shift_div,
        use_diff_stream=use_diff_stream,
        fusion_weight=fusion_weight,
    )
