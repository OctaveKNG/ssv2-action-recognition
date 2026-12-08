"""
Two-stream TSM + cross-modal shift, v2 : échange appris, blocs résiduels,
agrégation temporelle apprise et tête MLP.

Différences avec tsm_xshift (v1) :

  1. CrossModalShift appris : les canaux échangés passent par un adaptateur
     Conv2d 1×1 (un par direction) qui projette les features d'une modalité
     dans l'espace de l'autre avant l'échange. L'échange est symétrique sur
     la tranche [2f:3f] (f = C // n_div), disjointe des tranches TSM
     [0:f] et [f:2f] → n_div >= 3.

  2. TSMResBlock : connexions résiduelles (shortcut Conv1×1/BN), BN final
     initialisé à zéro, MaxPool2d commun aux deux chemins.

  3. TemporalAggregator : le mean-pool temporel est remplacé par une Conv1d
     depthwise-separable suivie d'un AdaptiveAvgPool1d(1) (indépendant de T,
     donc valable pour T_rgb=4 et T_flow=3).

  4. Tête : LayerNorm(2D) → Linear(2D, D) → GELU → Dropout → Linear(D, C).

Les tailles de canaux intermédiaires des adaptateurs sont dérivées des blocs
du backbone, et build() propage dropout / n_div / cross_n_div (réglables via
--model-arg ou Optuna).
"""

import torch
import torch.nn as nn


INPUT_MODE = "two_stream"


# ---------------------------------------------------------------------------
# TemporalShift — inchangé
# ---------------------------------------------------------------------------

class TemporalShift(nn.Module):
    """
    TSM bidirectionnel offline. Sans paramètre, sans FLOP.

    Entrée : (B*T, C, H, W)
    Sortie : (B*T, C, H, W)

    Canaux utilisés :
      [0     : fold]   → shift left  (t reçoit t+1)
      [fold  : 2*fold] → shift right (t reçoit t-1)
      [2*fold: ]       → inchangé
    """

    def __init__(self, num_segments: int, n_div: int = 8):
        super().__init__()
        self.num_segments = num_segments
        self.n_div = n_div

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nt, c, h, w = x.shape
        t = self.num_segments
        b = nt // t
        x = x.view(b, t, c, h, w)

        fold = c // self.n_div
        out = torch.zeros_like(x)
        out[:, :-1, :fold]       = x[:, 1:,  :fold]
        out[:, 1:,  fold:2*fold] = x[:, :-1, fold:2*fold]
        out[:, :,   2*fold:]     = x[:, :,   2*fold:]
        return out.view(nt, c, h, w)


# ---------------------------------------------------------------------------
# CrossModalShift appris
# ---------------------------------------------------------------------------

class CrossModalShift(nn.Module):
    """
    Échange appris d'une fraction des canaux entre RGB et flow, au timestep
    aligné. Deux Conv2d(fold, fold, 1×1) projettent les features de chaque
    domaine dans l'espace de l'autre avant l'échange.

    Entrées  : rgb  (B*T_rgb,  C, H, W)
               flow (B*T_flow, C, H, W)
    Sorties  : (rgb_out, flow_out) — mêmes shapes.

    Canaux échangés : [2*fold : 3*fold], disjoints des canaux TSM [0:2*fold].
    fold = channels // n_div  (connu à l'init).

    Adaptateurs :
      rgb_adapter  : projette flow[2f:3f] → espace RGB avant écriture dans RGB.
      flow_adapter : projette rgb[2f:3f]  → espace flow avant écriture dans flow.

    """

    def __init__(
        self,
        t_rgb: int,
        t_flow: int,
        channels: int,
        n_div: int = 8,
    ):
        super().__init__()
        if n_div < 3:
            raise ValueError(
                f"n_div doit être >= 3 (reçu {n_div}) : TSM utilise [0:f] et "
                f"[f:2f], cross-modal utilise [2f:3f] — trois tranches minimum."
            )
        self.t_rgb    = t_rgb
        self.t_flow   = t_flow
        self.t_common = min(t_rgb, t_flow)
        self.n_div    = n_div
        self._fold    = channels // n_div   # stocké pour validation forward

        fold = self._fold
        self.rgb_adapter  = nn.Conv2d(fold, fold, kernel_size=1, bias=False)
        self.flow_adapter = nn.Conv2d(fold, fold, kernel_size=1, bias=False)

    def forward(
        self, rgb: torch.Tensor, flow: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nt_rgb, c, h, w = rgb.shape
        nt_flow = flow.shape[0]
        assert c == flow.shape[1], "RGB et flow doivent avoir le même nb de canaux"

        fold = c // self.n_div
        assert fold == self._fold, (
            f"Canaux inattendus en forward : attendu {self._fold * self.n_div}, "
            f"reçu {c}. Vérifier que CrossModalShift est instancié avec le bon "
            f"nombre de canaux de sortie du bloc correspondant."
        )

        b       = nt_rgb // self.t_rgb
        rgb_5d  = rgb.view(b,  self.t_rgb,  c, h, w)
        flow_5d = flow.view(b, self.t_flow, c, h, w)

        tc  = self.t_common
        btc = b * tc

        out_rgb  = rgb_5d.clone()
        out_flow = flow_5d.clone()

        # Extraire les slices : (B, tc, fold, H, W) → (B*tc, fold, H, W)
        rgb_4d  = rgb_5d [:, :tc, 2*fold:3*fold].reshape(btc, fold, h, w)
        flow_4d = flow_5d[:, :tc, 2*fold:3*fold].reshape(btc, fold, h, w)

        # Projection apprenante avant échange
        adapted_flow = self.rgb_adapter (flow_4d)   # flow → espace RGB
        adapted_rgb  = self.flow_adapter(rgb_4d)    # RGB  → espace flow

        out_rgb [:, :tc, 2*fold:3*fold] = adapted_flow.view(b, tc, fold, h, w)
        out_flow[:, :tc, 2*fold:3*fold] = adapted_rgb .view(b, tc, fold, h, w)

        return out_rgb.view(nt_rgb, c, h, w), out_flow.view(nt_flow, c, h, w)


# ---------------------------------------------------------------------------
# TSMResBlock — inchangé
# ---------------------------------------------------------------------------

class TSMResBlock(nn.Module):
    """
    Bloc résiduel avec TemporalShift en tête du main path.

    Main path  : TSM → Conv3x3/BN/ReLU → Conv3x3/BN → MaxPool2d
    Shortcut   : Conv1x1/BN → MaxPool2d
    Fusion     : add → ReLU

    Zero-init du BN final : à l'init, le bloc se comporte comme son shortcut
    seul, ce qui stabilise le début de l'entraînement.
    """

    def __init__(self, in_c: int, out_c: int, num_segments: int, n_div: int = 8):
        super().__init__()

        self.main = nn.Sequential(
            TemporalShift(num_segments, n_div),
            nn.Conv2d(in_c,  out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.pool = nn.MaxPool2d(2)

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.relu = nn.ReLU(inplace=True)

        nn.init.zeros_(self.main[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out  = self.pool(self.main(x))
        skip = self.pool(self.shortcut(x))
        return self.relu(out + skip)


# ---------------------------------------------------------------------------
# TemporalAggregator — inchangé
# ---------------------------------------------------------------------------

class TemporalAggregator(nn.Module):
    """
    Agrégation temporelle apprenante sur T frames poolées spatialement.

    Pipeline :
      (B, T, D)
        → permute → (B, D, T)
        → Conv1d depthwise  (D, D, k=3, pad=1, groups=D)
        → Conv1d pointwise  (D, D, k=1)
        → ReLU
        → AdaptiveAvgPool1d(1) → (B, D, 1)
        → squeeze              → (B, D)

    AdaptiveAvgPool1d(1) : indépendant de T — fonctionne avec T=4 et T=3.
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(
                feature_dim, feature_dim,
                kernel_size=3, padding=1,
                groups=feature_dim, bias=False,
            ),
            nn.Conv1d(feature_dim, feature_dim, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = self.pool(x)
        return x.squeeze(-1)


# ---------------------------------------------------------------------------
# TSMBackbone — inchangé
# ---------------------------------------------------------------------------

class TSMBackbone(nn.Module):
    """
    Backbone 2D avec TemporalShift, connexions résiduelles et agrégation
    temporelle apprenante. Réduit (B, T, C, H, W) → (B, D).
    """

    def __init__(
        self,
        in_channels: int,
        num_segments: int,
        feature_dim: int = 256,
        n_div: int = 8,
    ):
        super().__init__()
        self.num_segments = num_segments

        self.blocks = nn.ModuleList([
            TSMResBlock(in_channels,  32,         num_segments, n_div),
            TSMResBlock(32,           64,          num_segments, n_div),
            TSMResBlock(64,           128,         num_segments, n_div),
            TSMResBlock(128,          feature_dim, num_segments, n_div),
        ])
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.temporal_agg = TemporalAggregator(feature_dim)

    def fold_time(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        b, t, c, h, w = x.shape
        assert t == self.num_segments, f"attendu T={self.num_segments}, reçu T={t}"
        return x.reshape(b * t, c, h, w), b

    def unfold_pool(self, x: torch.Tensor, b: int) -> torch.Tensor:
        x = self.spatial_pool(x).flatten(1)
        x = x.view(b, self.num_segments, -1)
        return self.temporal_agg(x)


# ---------------------------------------------------------------------------
# Modèle complet
# ---------------------------------------------------------------------------

class TwoStreamTSMXShift(nn.Module):
    """
    Two-stream TSM avec cross-modal shift appris, connexions résiduelles,
    aggregation temporelle par Conv1d et tête de classification MLP.

    Entrées :
      frames : (B, 4, 3, H, W)
      flow   : (B, 3, 2, H, W)
    Sortie :
      logits : (B, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 33,
        num_frames: int = 4,
        num_flow_pairs: int = 3,
        feature_dim: int = 256,
        n_div: int = 8,
        cross_n_div: int = 8,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.rgb_backbone = TSMBackbone(
            in_channels=3,  num_segments=num_frames,
            feature_dim=feature_dim, n_div=n_div,
        )
        self.flow_backbone = TSMBackbone(
            in_channels=2,  num_segments=num_flow_pairs,
            feature_dim=feature_dim, n_div=n_div,
        )

        # Canaux de sortie des blocs intermédiaires, lus depuis le backbone.
        # On interroge le BN final du main path de chaque TSMResBlock (main[-1]),
        # ce qui évite tout couplage avec les constantes internes du backbone.
        intermediate_channels = [
            blk.main[-1].num_features
            for blk in self.rgb_backbone.blocks[:-1]
        ]
        self.cross_shifts = nn.ModuleList([
            CrossModalShift(
                t_rgb=num_frames,
                t_flow=num_flow_pairs,
                channels=c,
                n_div=cross_n_div,
            )
            for c in intermediate_channels
        ])

        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * feature_dim),
            nn.Linear(2 * feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, frames: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        rgb, b = self.rgb_backbone.fold_time(frames)
        flw, _ = self.flow_backbone.fold_time(flow)

        rgb_blocks = self.rgb_backbone.blocks
        flw_blocks = self.flow_backbone.blocks
        last = len(rgb_blocks) - 1

        for i, (rgb_block, flw_block) in enumerate(zip(rgb_blocks, flw_blocks)):
            rgb = rgb_block(rgb)
            flw = flw_block(flw)
            if i < last:
                rgb, flw = self.cross_shifts[i](rgb, flw)

        rgb_feat = self.rgb_backbone.unfold_pool(rgb, b)
        flw_feat = self.flow_backbone.unfold_pool(flw, b)
        return self.classifier(torch.cat([rgb_feat, flw_feat], dim=1))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build(
    num_classes: int = 33,
    dropout: float = 0.5,
    n_div: int = 8,
    cross_n_div: int | None = None,
    **_,
) -> nn.Module:
    """
    Factory appelée par ssv2.models.load_model.

    Kwargs exposés (utilisables via --model-arg key=value ou Optuna) :
      dropout     : taux de dropout dans la tête de classification (défaut 0.5)
      n_div       : fraction de canaux shiftés par TSM (défaut 8 → 1/8 par sens)
      cross_n_div : fraction de canaux échangés entre modalités (suit n_div par
                    défaut — passer explicitement pour le découpler)
    """
    if cross_n_div is None:
        cross_n_div = n_div
    return TwoStreamTSMXShift(
        num_classes=num_classes,
        dropout=dropout,
        n_div=n_div,
        cross_n_div=cross_n_div,
    )
