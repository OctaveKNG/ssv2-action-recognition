"""
Ablation de tsm_xshift : CrossModalAttention à la place du CrossModalShift.

Seul changement par rapport à tsm_xshift :
  le swap de canaux fixes (zéro paramètre) est remplacé par une attention
  temporelle apprise entre les deux modalités, après chacun des 3 premiers
  blocs, avec un gain gamma initialisé à 0.

Motivation :
  Le swap fixe copie toujours les mêmes canaux peu importe le contenu.
  Pour Pretending_to_pour (flow non informatif), on ne veut pas injecter
  du flow dans RGB. Pour Pulling_left_to_right vs _right_to_left, on veut
  au contraire une fusion forte. L'attention permet au réseau d'apprendre
  cette sélectivité.

Mécanisme :
  Pour chaque niveau, on moyenne spatialement les features → vecteurs (B,T,C).
  On calcule Q/K sur ces vecteurs et V reste spatial pour préserver la
  résolution. Scores : softmax(Q_rgb @ K_flow.T / sqrt(d)) → (B,T_rgb,T_flow).
  Message ajouté : gamma * einsum(attn, V), gamma init à 0 → identité au
  départ, le réseau décide progressivement combien fusionner.
  d = C // 8 (réduit) pour les Q/K, V garde C canaux complets.
"""

import torch
import torch.nn as nn

from .tsm_xshift import TwoStreamTSMXShift


INPUT_MODE = "two_stream"


class CrossModalAttention(nn.Module):
    """
    Attention temporelle entre les deux modalités à une résolution spatiale donnée.

    Q et K sont calculés sur les features moyennées spatialement → (B, T, d).
    V reste spatial → (B*T, C, H, W) — le message échangé est donc spatial.

    scores_rf = softmax(Q_rgb @ K_flow.T / sqrt(d))  → (B, T_rgb, T_flow)
    msg_rgb   = einsum(scores_rf, V_flow)             → (B, T_rgb, C, H, W)
    rgb_out   = rgb + gamma_rgb * msg_rgb             (gamma init 0)

    Paramètres : 4 Linear(C,d) + 2 Conv1×1(C,C) + 2 scalaires gamma.
    """

    def __init__(self, t_rgb: int, t_flow: int, channels: int):
        super().__init__()
        self.t_rgb  = t_rgb
        self.t_flow = t_flow
        d = max(channels // 8, 4)
        self.scale  = d ** -0.5

        # Projections Q/K — opèrent sur vecteurs moyennés (B*T, C)
        self.q_rgb  = nn.Linear(channels, d, bias=False)
        self.k_flow = nn.Linear(channels, d, bias=False)
        self.q_flow = nn.Linear(channels, d, bias=False)
        self.k_rgb  = nn.Linear(channels, d, bias=False)

        # Projections V — restent spatiales (B*T, C, H, W)
        self.v_flow = nn.Conv2d(channels, channels, 1, bias=False)
        self.v_rgb  = nn.Conv2d(channels, channels, 1, bias=False)

        # Gates init à 0 : identité au début, réseau apprend à ouvrir la fusion
        self.gamma_rgb  = nn.Parameter(torch.zeros(1))
        self.gamma_flow = nn.Parameter(torch.zeros(1))

        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(
        self, rgb: torch.Tensor, flow: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nt_rgb, c, h, w = rgb.shape
        nt_flow          = flow.shape[0]
        b = nt_rgb // self.t_rgb

        # Vecteurs moyennés spatialement → (B, T, C)
        rgb_vec  = self.gap(rgb ).flatten(1).view(b, self.t_rgb,  c)
        flow_vec = self.gap(flow).flatten(1).view(b, self.t_flow, c)

        # Q, K → (B, T, d)
        Q_r = self.q_rgb( rgb_vec.view(nt_rgb,  c)).view(b, self.t_rgb,  -1)
        K_f = self.k_flow(flow_vec.view(nt_flow, c)).view(b, self.t_flow, -1)
        Q_f = self.q_flow(flow_vec.view(nt_flow, c)).view(b, self.t_flow, -1)
        K_r = self.k_rgb( rgb_vec.view(nt_rgb,  c)).view(b, self.t_rgb,  -1)

        # Scores d'attention : (B, T_rgb, T_flow) et (B, T_flow, T_rgb)
        attn_rf = torch.softmax(
            torch.bmm(Q_r, K_f.transpose(1, 2)) * self.scale, dim=-1
        )
        attn_fr = torch.softmax(
            torch.bmm(Q_f, K_r.transpose(1, 2)) * self.scale, dim=-1
        )

        # V spatiaux → (B, T, C, H, W)
        v_f = self.v_flow(flow).view(b, self.t_flow, c, h, w)
        v_r = self.v_rgb( rgb ).view(b, self.t_rgb,  c, h, w)

        # Messages : somme pondérée sur la dimension temporelle source
        # attn_rf: (B, T_rgb, T_flow) × v_f: (B, T_flow, C, H, W) → (B, T_rgb, C, H, W)
        msg_rgb  = torch.einsum("bif,bfchw->bichw", attn_rf, v_f)
        # attn_fr: (B, T_flow, T_rgb) × v_r: (B, T_rgb, C, H, W) → (B, T_flow, C, H, W)
        msg_flow = torch.einsum("bfi,bichw->bfchw", attn_fr, v_r)

        rgb_out  = rgb.view( b, self.t_rgb,  c, h, w) + self.gamma_rgb  * msg_rgb
        flow_out = flow.view(b, self.t_flow, c, h, w) + self.gamma_flow * msg_flow

        return rgb_out.view(nt_rgb, c, h, w), flow_out.view(nt_flow, c, h, w)


class TwoStreamTSMXShiftCrossAttn(TwoStreamTSMXShift):
    def make_cross_modules(self, num_frames: int, num_flow_pairs: int,
                           cross_n_div: int) -> nn.ModuleList:
        # Une attention par bloc intermédiaire, dimensionnée sur ses canaux
        # de sortie (32, 64, 128 pour le backbone par défaut).
        return nn.ModuleList([
            CrossModalAttention(num_frames, num_flow_pairs, c)
            for c in self.rgb_backbone.block_channels[:-1]
        ])


def build(
    num_classes: int = 33,
    dropout: float = 0.5,
    n_div: int = 8,
    **_,
) -> nn.Module:
    return TwoStreamTSMXShiftCrossAttn(
        num_classes=num_classes,
        dropout=dropout,
        n_div=n_div,
    )
