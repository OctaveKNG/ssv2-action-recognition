"""
Briques d'entraînement partagées par train.py, tune.py et predict.py :
MixUp/CutMix, EMA des poids, schedule LR par step, boucles train/éval.
"""

import math
import platform
import random
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


class MixupCutmix:
    """
    MixUp ou CutMix sur un batch d'inputs (tuple de tenseurs).
    Mêmes coefficients λ / masque appliqués à tous les tenseurs pour préserver
    la cohérence entre modalités (two_stream). Label smoothing intégré.
    prob=0.0 désactive le mélange (label smoothing seul reste actif).
    """

    def __init__(self, mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0,
                 prob: float = 0.5, num_classes: int = 33, label_smoothing: float = 0.1):
        self.mixup_alpha   = mixup_alpha
        self.cutmix_alpha  = cutmix_alpha
        self.prob          = prob
        self.num_classes   = num_classes
        self.label_smoothing = label_smoothing

    def _smooth_one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        ls, n = self.label_smoothing, self.num_classes
        oh = torch.full((targets.size(0), n), ls / n, device=targets.device)
        oh.scatter_(1, targets.unsqueeze(1), 1.0 - ls + ls / n)
        return oh

    def __call__(self, inputs: tuple, targets: torch.Tensor):
        targets_oh = self._smooth_one_hot(targets)

        if random.random() > self.prob:
            return inputs, targets_oh

        B    = targets.size(0)
        perm = torch.randperm(B, device=targets.device)
        use_cutmix = random.random() < 0.5 and self.cutmix_alpha > 0

        if use_cutmix:
            lam_base = float(torch.distributions.Beta(
                self.cutmix_alpha, self.cutmix_alpha).sample())
            H, W = inputs[0].shape[-2], inputs[0].shape[-1]
            cut_h = int(H * math.sqrt(1 - lam_base))
            cut_w = int(W * math.sqrt(1 - lam_base))
            cy = random.randint(0, H - 1)
            cx = random.randint(0, W - 1)
            y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, H)
            x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, W)
            mixed = []
            for x in inputs:
                mx = x.clone()
                mx[..., y1:y2, x1:x2] = x[perm][..., y1:y2, x1:x2]
                mixed.append(mx)
            lam = 1.0 - (y2 - y1) * (x2 - x1) / (H * W)
        else:
            lam = float(torch.distributions.Beta(
                self.mixup_alpha, self.mixup_alpha).sample())
            mixed = [lam * x + (1 - lam) * x[perm] for x in inputs]

        targets_oh = lam * targets_oh + (1 - lam) * targets_oh[perm]
        return tuple(mixed), targets_oh


class EMA:
    """Moyennage exponentiel des poids. Le shadow model sert à valider en parallèle."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay  = decay
        self.shadow = deepcopy(model)
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.shadow.eval()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for sp, p in zip(self.shadow.parameters(), model.parameters()):
            sp.mul_(self.decay).add_(p.data, alpha=1 - self.decay)
        for sb, b in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(b)


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def get_lr_step(epoch_0idx: int, step: int, steps_per_epoch: int,
                base_lr: float, warmup_epochs: int, total_epochs: int) -> float:
    """LR calculé au niveau du step (warmup linéaire + cosine). epoch_0idx = epoch - 1."""
    total_step   = epoch_0idx * steps_per_epoch + step
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps  = total_epochs  * steps_per_epoch
    if total_step < warmup_steps:
        return base_lr * total_step / max(1, warmup_steps)
    progress = (total_step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


def parse_model_args(items: list[str] | None) -> dict:
    if not items:
        return {}
    out: dict = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--model-arg attend key=value, reçu : {raw!r}")
        k, v = raw.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k:
            raise ValueError(f"--model-arg : clé vide dans {raw!r}")
        if v.lower() in ("true", "false"):
            out[k] = (v.lower() == "true"); continue
        try:
            out[k] = int(v); continue
        except ValueError:
            pass
        try:
            out[k] = float(v); continue
        except ValueError:
            pass
        out[k] = v
    return out


def to_device(inputs, device):
    return tuple(t.to(device, non_blocking=True) for t in inputs)


def make_run_dir(save_root: Path, model_name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_root.mkdir(parents=True, exist_ok=True)
    candidate = save_root / f"{model_name}_{stamp}"
    n = 2
    while candidate.exists():
        candidate = save_root / f"{model_name}_{stamp}-{n}"
        n += 1
    candidate.mkdir()
    return candidate


def collect_system_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda"]       = torch.version.cuda
        info["cudnn"]      = torch.backends.cudnn.version()
        info["gpu_name"]   = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True).strip())
        info["git_commit"] = commit
        info["git_dirty"]  = dirty
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return info


def topk_correct(logits: torch.Tensor, y: torch.Tensor, k: int) -> int:
    _, pred = logits.topk(k, dim=1)
    return pred.eq(y.unsqueeze(1)).any(dim=1).sum().item()


def train_one_epoch(model, loader, optimizer, scaler, mixup, ema, device, use_amp,
                    lr_fn=None, epoch=1, total_epochs=1):
    """
    lr_fn : callable(epoch_0idx, step, steps_per_epoch) -> float, ou None.
    Quand fourni, le LR est mis à jour à chaque step (schedule per-step).
    Sinon, le scheduler est géré epoch par epoch dans main().
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    n_steps = len(loader)

    for step, (inputs, y) in enumerate(tqdm(loader, desc="train", leave=False)):
        if lr_fn is not None:
            lr = lr_fn(epoch - 1, step, n_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        inputs = to_device(inputs, device)
        y      = y.to(device, non_blocking=True)

        inputs_mix, y_soft = mixup(inputs, y)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(*inputs_mix)
            loss   = soft_cross_entropy(logits, y_soft)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update(model)

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct    += (logits.detach().argmax(1) == y).sum().item()
        total      += bs

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int):
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    total_loss, top1, top5, total = 0.0, 0, 0, 0
    for inputs, y in tqdm(loader, desc="val", leave=False):
        inputs = to_device(inputs, device)
        y      = y.to(device, non_blocking=True)
        logits = model(*inputs)
        loss   = F.cross_entropy(logits, y)

        preds    = logits.argmax(1)
        flat_idx = (y * num_classes + preds).cpu()
        cm.view(-1).index_add_(0, flat_idx, torch.ones(flat_idx.numel(), dtype=torch.int64))

        bs = y.size(0)
        total_loss += loss.item() * bs
        top1       += (preds == y).sum().item()
        top5       += topk_correct(logits, y, 5)
        total      += bs

    return total_loss / total, top1 / total, top5 / total, cm.tolist()


@torch.no_grad()
def final_eval(model, loader, num_classes: int, device) -> dict:
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    top1, top5, total = 0, 0, 0
    for inputs, y in tqdm(loader, desc="final-eval", leave=False):
        inputs = to_device(inputs, device)
        y      = y.to(device, non_blocking=True)
        logits = model(*inputs)
        preds  = logits.argmax(1)
        for t, p in zip(y.cpu().tolist(), preds.cpu().tolist()):
            cm[t, p] += 1
        top1  += (preds == y).sum().item()
        top5  += topk_correct(logits, y, 5)
        total += y.size(0)

    cm_list    = cm.tolist()
    per_class  = []
    for c in range(num_classes):
        tp      = cm_list[c][c]
        fp      = sum(cm_list[r][c] for r in range(num_classes)) - tp
        fn      = sum(cm_list[c]) - tp
        support = sum(cm_list[c])
        prec    = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1      = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class.append({"class": c, "support": support,
                          "precision": round(prec, 6),
                          "recall": round(rec, 6),
                          "f1": round(f1, 6)})
    return {"top1": top1 / total, "top5": top5 / total,
            "confusion_matrix": cm_list, "per_class": per_class}
