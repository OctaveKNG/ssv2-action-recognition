"""
Zoo de modèles. Convention : un fichier = un modèle, qui expose

  INPUT_MODE : "rgb_first" | "rgb_stack" | "flow" | "two_stream"
  build(num_classes, **kwargs) -> nn.Module

`load_model(name)` importe `ssv2/models/<name>.py` dynamiquement : pour ajouter
un modèle, il suffit de créer un fichier qui respecte la convention.
"""

import importlib
import pkgutil

import torch.nn as nn

# Noms utilisés pendant le projet (dans les anciens runs / checkpoints) → noms actuels.
LEGACY_NAMES = {
    "CNN_rgb": "cnn_rgb",
    "CNN_flow": "cnn_flow",
    "CNN_two_stream": "cnn_two_stream",
    "R2plus1D_two_stream": "r2plus1d_two_stream",
    "TSM_two_stream": "tsm_two_stream",
    "TSM_two_stream_interleaved": "tsm_interleaved",
    "TSM_two_stream_xshift": "tsm_xshift",
    "TSM_two_stream_xshift_1_corrected": "tsm_xshift",
    "TSM_two_stream_xshift_1_gating": "tsm_xshift_gating",
    "TSM_two_stream_xshift_1_crossattn": "tsm_xshift_crossattn",
    "TSM_two_stream_xshift_1_trn": "tsm_xshift_trn",
    "TSM_two_stream_xshift_2": "tsm_xshift_v2",
    "TSM_two_stream_xshift_2_corrected": "tsm_xshift_v2",
    "TRN_tsm_attention": "trn_tsm_attention",
}


def list_models() -> list[str]:
    """Noms de tous les modèles disponibles."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__)
                  if not m.name.startswith("_"))


def resolve_name(name: str) -> str:
    return LEGACY_NAMES.get(name, name)


def load_model(name: str, num_classes: int, **model_kwargs) -> tuple[nn.Module, str]:
    """Construit le modèle `name` ; renvoie (module, INPUT_MODE)."""
    name = resolve_name(name)
    if name not in list_models():
        raise ValueError(f"modèle inconnu : {name!r} (disponibles : {', '.join(list_models())})")
    mod = importlib.import_module(f"{__name__}.{name}")
    for attr in ("build", "INPUT_MODE"):
        if not hasattr(mod, attr):
            raise AttributeError(f"ssv2/models/{name}.py doit exposer {attr}")
    return mod.build(num_classes=num_classes, **model_kwargs), mod.INPUT_MODE
