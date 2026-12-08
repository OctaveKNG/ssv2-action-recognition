"""
Entraînement d'un modèle de ssv2/models/ sur les archives tar.

    python train.py --model tsm_xshift --image-size 112

    # meilleur modèle (43,1 % val) : cf. README pour la recette complète
    python train.py --model trn_tsm_self_attention --image-size 224 --batch-size 32 \
        --epochs 80 --optimizer sgd --lr 0.05 --weight-decay 7e-4 --warmup-epochs 5 \
        --lr-schedule step --mixup-prob 0.65 --random-erase-prob 0.25 \
        --model-arg drop_path=0.15 --amp

Chaque run écrit dans runs/<model>_<YYYYMMDD-HHMMSS>/ : config.json,
history.csv (une ligne par epoch), best.pth, summary.json (métriques par classe
et matrice de confusion du meilleur checkpoint), matrices de confusion par
epoch et trois figures de rapport (cf. report.py).

Augmentation en ligne (train uniquement) :
  - RandomResizedCrop + ColorJitter + RandAugment cohérents sur toutes les frames
    d'un clip (mêmes paramètres pour chaque frame, pour préserver la cohérence
    temporelle). Pas de flip horizontal (classes gauche/droite dans SSv2).
  - MixUp / CutMix au niveau du batch (--mixup-prob 0 pour désactiver).
Régularisation : EMA des poids (--no-ema pour désactiver), gradient clipping
à 5.0, label smoothing intégré dans MixupCutmix.
Schedule LR : warmup linéaire (--warmup-epochs) puis cosine, par epoch ou par
step (--lr-schedule).
"""

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ssv2.data import SmthSmthDataset
from ssv2.models import list_models, load_model, resolve_name
from ssv2.training import (
    EMA,
    MixupCutmix,
    collect_system_info,
    evaluate,
    final_eval,
    get_lr_step,
    make_run_dir,
    parse_model_args,
    train_one_epoch,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tsm_xshift",
                        help=f"Modèle de ssv2/models/ : {', '.join(list_models())}.")
    parser.add_argument("--archives", default="data/archives")
    parser.add_argument("--num-classes", type=int, default=33,
                        help="Logits en sortie : indices de dossier 000-032 (027 absent "
                             "du dataset, sa sortie reste inutilisée).")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-min", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=0,
                        help="Epochs de warmup linéaire avant Cosine Annealing.")
    parser.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"],
                        help="Optimizer. 'sgd' utilise SGD+Nesterov avec séparation "
                             "decay/no-decay (biais et BN exclus du weight decay).")
    parser.add_argument("--momentum", type=float, default=0.9,
                        help="Momentum pour SGD (ignoré avec AdamW).")
    parser.add_argument("--lr-schedule", default="epoch", choices=["epoch", "step"],
                        help="'step' : LR recalculé à chaque batch (warmup+cosine). "
                             "'epoch' : scheduler PyTorch standard (défaut).")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--mixup-prob", type=float, default=0.5,
                        help="Probabilité d'appliquer MixUp ou CutMix. 0 = désactivé.")
    parser.add_argument("--random-erase-prob", type=float, default=0.0,
                        help="Probabilité de Random Erasing (même boîte sur toutes les "
                             "frames RGB du clip). 0 = désactivé.")
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--no-ema", action="store_true",
                        help="Désactive l'EMA des poids.")
    parser.add_argument("--amp", action="store_true",
                        help="Active l'entraînement en précision mixte (AMP).")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None,
                        help="Graine aléatoire (python, numpy, torch).")
    parser.add_argument("--save-dir", default="runs")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--model-arg", action="append", default=None, metavar="KEY=VALUE",
                        help="Kwarg passé à build() du modèle. Répétable. Ex: --model-arg dropout=0.3")
    parser.add_argument("--resume", default=None,
                        help="Reprend un run interrompu : chemin vers runs/<dir>.")
    args = parser.parse_args()

    # --- Reprise : écrase les args avec ceux du config.json sauvé.
    resume_dir: Path | None = None
    if args.resume:
        resume_dir = Path(args.resume)
        if not resume_dir.is_dir():
            raise FileNotFoundError(f"--resume : dossier introuvable : {resume_dir}")
        cfg_path = resume_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"--resume : config.json manquant dans {resume_dir}")
        if not (resume_dir / "best.pth").exists():
            raise FileNotFoundError(f"--resume : best.pth manquant dans {resume_dir}")
        with open(cfg_path) as f:
            saved_cfg = json.load(f)
        for k, v in saved_cfg.get("args", {}).items():
            if k == "resume":
                continue
            if hasattr(args, k):
                setattr(args, k, v)
        if (resume_dir / "summary.json").exists():
            print(f"[warn] {resume_dir}/summary.json existe — run déjà terminé, on reprend quand même.")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp}")

    model_kwargs = parse_model_args(args.model_arg)
    if model_kwargs:
        print(f"Model kwargs: {model_kwargs}")
    args.model = resolve_name(args.model)
    model, input_mode = load_model(args.model, args.num_classes, **model_kwargs)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} | INPUT_MODE={input_mode} | params={n_params:,}")

    train_set = SmthSmthDataset(args.archives, "train", input_mode, args.image_size,
                                random_erase_prob=args.random_erase_prob)
    val_set   = SmthSmthDataset(args.archives, "val",   input_mode, args.image_size)
    print(f"Train: {len(train_set):,} samples | Val: {len(val_set):,} samples")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0)

    # --- Optimizer
    if args.optimizer == "sgd":
        decay_p, no_decay_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or name.endswith(".bias"):
                no_decay_p.append(p)
            else:
                decay_p.append(p)
        optimizer = torch.optim.SGD(
            [{"params": decay_p,    "weight_decay": args.weight_decay},
             {"params": no_decay_p, "weight_decay": 0.0}],
            lr=args.lr, momentum=args.momentum, nesterov=True)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # --- Scheduler LR
    if args.lr_schedule == "step":
        # LR géré step par step dans train_one_epoch — pas de scheduler PyTorch.
        scheduler = None
        # train_one_epoch appelle lr_fn(epoch_0idx, step, steps_per_epoch).
        lr_fn = lambda epoch_0idx, step, n: get_lr_step(
            epoch_0idx, step, n, args.lr, args.warmup_epochs, args.epochs)
    else:
        lr_fn = None
        if args.warmup_epochs > 0:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-3, end_factor=1.0,
                total_iters=args.warmup_epochs)
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.warmup_epochs),
                eta_min=args.lr_min)
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_sched, cosine_sched],
                milestones=[args.warmup_epochs])
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs, eta_min=args.lr_min)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mixup = MixupCutmix(
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        prob=args.mixup_prob,
        num_classes=args.num_classes,
        label_smoothing=args.label_smoothing)

    ema = None if args.no_ema else EMA(model, decay=args.ema_decay)
    print(f"EMA: {'OFF' if ema is None else f'ON (decay={args.ema_decay})'} | "
          f"MixUp/CutMix prob={args.mixup_prob}")

    # --- Dossier du run
    if resume_dir is not None:
        run_dir = resume_dir
        print(f"Resume run dir: {run_dir}")
    else:
        run_dir = make_run_dir(Path(args.save_dir), args.model)
        print(f"Run dir: {run_dir}")
    ckpt_path    = run_dir / "best.pth"
    history_path = run_dir / "history.csv"
    cm_dir       = run_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)
    best_cm_path = run_dir / "confusion_best.png"

    try:
        from ssv2.report import plot_confusion, save_confusion_csv, get_class_names
        class_names = get_class_names(
            frames_root=Path("data/frames"), archives_root=Path(args.archives))
    except Exception as e:
        print(f"(plot CM désactivé : {type(e).__name__}: {e})")
        plot_confusion = save_confusion_csv = class_names = None

    def save_confusion(cm, out_path, title):
        if plot_confusion is not None:
            try:
                plot_confusion(cm, out_path, class_names, title=title)
            except Exception as e:
                print(f"(plot CM échoué pour {out_path.name}: {type(e).__name__}: {e})")
        if save_confusion_csv is not None:
            try:
                save_confusion_csv(cm, out_path.with_suffix(".csv"), class_names)
            except Exception as e:
                print(f"(CSV CM échoué pour {out_path.stem}.csv: {type(e).__name__}: {e})")

    history_fields = [
        "epoch", "train_loss", "train_acc",
        "val_loss", "val_top1_acc", "val_top5_acc",
        "ema_val_top1_acc",
        "lr", "epoch_time_s",
    ]

    if resume_dir is None:
        config = {
            "args": vars(args),
            "model": {"name": args.model, "input_mode": input_mode,
                      "trainable_params": n_params, "build_kwargs": model_kwargs},
            "dataset": {"train_size": len(train_set), "val_size": len(val_set),
                        "image_size": args.image_size, "num_classes": args.num_classes},
            "system": collect_system_info(),
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        with open(run_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        with open(history_path, "w", newline="") as f:
            csv.writer(f).writerow(history_fields)

    # --- Chargement checkpoint pour reprise
    t0 = time.time()
    best_acc, best_epoch = -1.0, 0   # -1 : la première epoch est toujours sauvegardée
    epochs_without_improvement = 0
    early_stopped = False
    start_epoch   = 0

    if resume_dir is not None:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if ema is not None and "ema_state_dict" in ckpt:
            ema.shadow.load_state_dict(ckpt["ema_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_acc    = float(ckpt.get("val_acc", 0.0))
        best_epoch  = start_epoch
        if scheduler is not None:
            for _ in range(start_epoch):
                scheduler.step()
        print(f"Reprise : epoch {start_epoch}, best val_top1 {best_acc:.4f}. "
              f"Optimizer ré-initialisé, scheduler avancé.")

    # --- Boucle d'entraînement
    epoch = start_epoch
    for epoch in range(start_epoch + 1, args.epochs + 1):
        epoch_t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scaler, mixup, ema, device, use_amp,
            lr_fn=lr_fn, epoch=epoch, total_epochs=args.epochs)

        val_loss, val_top1, val_top5, val_cm = evaluate(
            model, val_loader, device, args.num_classes)

        ema_val_top1 = val_top1
        if ema is not None:
            _, ema_val_top1, _, _ = evaluate(
                ema.shadow, val_loader, device, args.num_classes)

        if scheduler is not None:
            lr = scheduler.get_last_lr()[0]
            scheduler.step()
        else:
            lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_t0

        save_confusion(val_cm, cm_dir / f"epoch_{epoch:03d}.png",
                       title=f"Epoch {epoch} — val top1 {val_top1:.4f}")

        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch,
                f"{train_loss:.6f}", f"{train_acc:.6f}",
                f"{val_loss:.6f}", f"{val_top1:.6f}", f"{val_top5:.6f}",
                f"{ema_val_top1:.6f}",
                f"{lr:.6e}", f"{epoch_time:.2f}",
            ])

        ema_str = f" (EMA {ema_val_top1:.4f})" if ema is not None else ""
        print(
            f"Epoch {epoch:3d} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} top1 {val_top1:.4f} top5 {val_top5:.4f}"
            f"{ema_str} | lr {lr:.2e} | {epoch_time:.0f}s"
        )

        cur_best = max(val_top1, ema_val_top1)
        if cur_best > best_acc + args.min_delta:
            best_acc   = cur_best
            best_epoch = epoch
            epochs_without_improvement = 0
            ckpt = {
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "val_acc": val_top1,
                "val_top5_acc": val_top5,
                "epoch": epoch,
            }
            if ema is not None:
                ckpt["ema_state_dict"]     = ema.shadow.state_dict()
                ckpt["ema_val_top1_acc"]   = ema_val_top1
            torch.save(ckpt, ckpt_path)
            save_confusion(val_cm, best_cm_path,
                           title=f"Best (epoch {epoch}) — val top1 {val_top1:.4f}")
            print(f"  -> checkpoint sauvegardé ({ckpt_path}, best acc {cur_best:.4f})")
        else:
            epochs_without_improvement += 1
            if args.patience > 0:
                print(f"  -> pas d'amélioration ({epochs_without_improvement}/{args.patience})")
                if epochs_without_improvement >= args.patience:
                    print(f"Early stopping à l'epoch {epoch} (patience={args.patience}).")
                    early_stopped = True
                    break

    total_time = time.time() - t0

    summary = {
        "best_val_top1_acc": best_acc,
        "best_epoch": best_epoch,
        "total_time_s": round(total_time, 1),
        "n_epochs_run": epoch,
        "early_stopped": early_stopped,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }

    if ckpt_path.exists():
        print("\nÉvaluation finale avec le best checkpoint…")
        ckpt = torch.load(ckpt_path, map_location=device)
        # Évalue le meilleur modèle (EMA si disponible et meilleur, sinon modèle courant)
        eval_model = model
        if ema is not None and ckpt.get("ema_val_top1_acc", 0) >= ckpt.get("val_acc", 0):
            ema.shadow.load_state_dict(ckpt["ema_state_dict"])
            eval_model = ema.shadow
        else:
            model.load_state_dict(ckpt["model_state_dict"])
        final = final_eval(eval_model, val_loader, args.num_classes, device)
        summary["final_val_top1_acc"] = final["top1"]
        summary["final_val_top5_acc"] = final["top5"]
        summary["per_class"]          = final["per_class"]
        summary["confusion_matrix"]   = final["confusion_matrix"]

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest val acc: {best_acc:.4f} (epoch {best_epoch}) | total {total_time:.0f}s")
    print(f"Run sauvegardé : {run_dir}")

    try:
        from ssv2.report import generate_report
        generate_report(run_dir, archives_root=Path(args.archives))
    except Exception as e:
        print(f"(génération du rapport échouée: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
