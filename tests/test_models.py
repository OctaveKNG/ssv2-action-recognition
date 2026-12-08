"""Forward + backward de chaque modèle sur des entrées aléatoires (CPU)."""

import pytest
import torch

from ssv2.models import LEGACY_NAMES, list_models, load_model

NUM_CLASSES = 33
B, H = 2, 64


def make_inputs(mode: str) -> tuple[torch.Tensor, ...]:
    if mode == "rgb_first":
        return (torch.randn(B, 3, H, H),)
    if mode == "rgb_stack":
        return (torch.randn(B, 12, H, H),)
    if mode == "flow":
        return (torch.randn(B, 6, H, H),)
    if mode == "two_stream":
        return torch.randn(B, 4, 3, H, H), torch.randn(B, 3, 2, H, H)
    raise ValueError(mode)


@pytest.mark.parametrize("name", list_models())
def test_forward_backward(name):
    torch.manual_seed(0)
    model, mode = load_model(name, NUM_CLASSES)
    logits = model(*make_inputs(mode))
    assert logits.shape == (B, NUM_CLASSES)
    assert torch.isfinite(logits).all()
    logits.logsumexp(dim=1).mean().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_legacy_names_resolve():
    for old, new in LEGACY_NAMES.items():
        assert new in list_models(), (old, new)


def test_unknown_model():
    with pytest.raises(ValueError):
        load_model("does_not_exist", NUM_CLASSES)


@pytest.mark.parametrize("name", ["tsm_xshift", "tsm_xshift_v2", "tsm_xshift_gating"])
def test_model_kwargs(name):
    model, _ = load_model(name, NUM_CLASSES, dropout=0.3, n_div=4)
    assert model.classifier is not None
