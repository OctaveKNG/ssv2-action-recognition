"""
Recherche d'hyperparamètres avec Optuna pour n'importe quel modèle de
`ssv2/models/`.

Espace de recherche (3 dims d'entraînement + 2 dims d'archi si le modèle les
expose dans build()) :

    - lr               (log-uniforme, 3e-4 à 3e-3)
    - weight_decay     (log-uniforme, 1e-5 à 5e-4)
    - label_smoothing  (uniforme, 0.0 à 0.15)
    - dropout          (uniforme, 0.2 à 0.6)         ← si build(dropout=...)
    - n_div            (catégoriel [4, 8, 16])       ← si build(n_div=...)

Les dimensions d'archi ne sont proposées que si `build()` les accepte
explicitement : sinon TPE explorerait des dimensions sans effet sur la
métrique.

Hyperparams figés (choix de design, pas de tuning) : AdamW, cosine annealing,
--batch-size, --image-size, --mixup-prob. Pas d'EMA pendant les trials (trop
courts pour qu'une moyenne à 0.9999 ait un sens).

Chaque trial fait un entraînement court (--epochs-per-trial), reporte val_top1
à chaque epoch, et peut être *pruné* par MedianPruner si la trajectoire est
clairement en dessous des autres. L'étude est persistée en SQLite : relancer
la commande reprend là où on s'est arrêté (`load_if_exists=True`).

Usage :
    python tune.py --model tsm_xshift
    python tune.py --model tsm_xshift --n-trials 50 --image-size 112
    python tune.py --model cnn_rgb --timeout 7200          # 2h max

Sortie (sous `optuna_studies/<study>/`) :
    best.json       — meilleurs params + meilleure valeur
    trials.csv      — historique de tous les trials
    rerun.sh        — commande prête à lancer pour entraîner long avec ces params
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import time
from pathlib import Path

import optuna
import torch
from optuna.trial import TrialState
from torch.utils.data import DataLoader

from ssv2.data import SmthSmthDataset
from ssv2.models import list_models, load_model, resolve_name
from ssv2.training import MixupCutmix, evaluate, train_one_epoch

ARCH_PARAMS = ("dropout", "n_div")


def tunable_arch_params(model_name: str) -> set[str]:
    """Kwargs d'archi que build() accepte explicitement (pas via **_)."""
    mod = importlib.import_module(f"ssv2.models.{model_name}")
    return set(inspect.signature(mod.build).parameters) & set(ARCH_PARAMS)


def build_objective(args, device):
    """Retourne la fonction objectif paramétrée par les args CLI."""
    arch_params = tunable_arch_params(args.model)
    use_amp = args.amp and device.type == "cuda"

    def objective(trial: optuna.Trial) -> float:
        # --- Hyperparams d'entraînement (toujours)
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 5e-4, log=True)
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.15)

        # --- Hyperparams d'archi (si le modèle les expose)
        model_kwargs: dict = {}
        if "dropout" in arch_params:
            model_kwargs["dropout"] = trial.suggest_float("dropout", 0.2, 0.6)
        if "n_div" in arch_params:
            model_kwargs["n_div"] = trial.suggest_categorical("n_div", [4, 8, 16])

        model = None
        try:
            model, input_mode = load_model(args.model, args.num_classes, **model_kwargs)
            model = model.to(device)

            train_set = SmthSmthDataset(args.archives, "train", input_mode, args.image_size)
            val_set = SmthSmthDataset(args.archives, "val", input_mode, args.image_size)

            train_loader = DataLoader(
                train_set, batch_size=args.batch_size, shuffle=True,
                num_workers=args.num_workers, pin_memory=True,
                persistent_workers=args.num_workers > 0,
            )
            val_loader = DataLoader(
                val_set, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                persistent_workers=args.num_workers > 0,
            )

            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs_per_trial, eta_min=args.lr_min,
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            mixup = MixupCutmix(prob=args.mixup_prob, num_classes=args.num_classes,
                                label_smoothing=label_smoothing)

            best_val = 0.0
            for epoch in range(1, args.epochs_per_trial + 1):
                train_one_epoch(model, train_loader, optimizer, scaler, mixup,
                                None, device, use_amp)
                _, val_top1, _, _ = evaluate(model, val_loader, device, args.num_classes)
                scheduler.step()

                best_val = max(best_val, val_top1)
                trial.report(val_top1, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            return best_val

        except torch.cuda.OutOfMemoryError:
            # batch_size/image_size trop gros : on prune plutôt que crasher l'étude
            print(f"[trial {trial.number}] OOM — pruned")
            raise optuna.TrialPruned()
        finally:
            if model is not None:
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return objective


def write_rerun_script(out_path: Path, model: str, params: dict, *, batch_size: int,
                       image_size: int, lr_min: float, mixup_prob: float, epochs: int = 30):
    """Écrit un shell script qui réentraîne `epochs` epochs avec les meilleurs params."""
    cmd = [
        "python train.py",
        f"--model {model}",
        f"--epochs {epochs}",
        f"--lr {params['lr']:.6e}",
        f"--weight-decay {params['weight_decay']:.6e}",
        f"--label-smoothing {params['label_smoothing']:.4f}",
        f"--lr-min {lr_min:.6e}",
        f"--batch-size {batch_size}",
        f"--image-size {image_size}",
        f"--mixup-prob {mixup_prob}",
    ]
    for k in ARCH_PARAMS:
        if k in params:
            cmd.append(f"--model-arg {k}={params[k]}")

    body = "#!/usr/bin/env bash\nset -e\n\n"
    body += " \\\n  ".join(cmd) + "\n"
    out_path.write_text(body)
    out_path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True,
                        help=f"Modèle de ssv2/models/ : {', '.join(list_models())}.")
    parser.add_argument("--archives", default="data/archives")
    parser.add_argument("--num-classes", type=int, default=33)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--n-trials", type=int, default=30,
                        help="Budget de trials (en plus de ceux déjà dans l'étude).")
    parser.add_argument("--epochs-per-trial", type=int, default=8,
                        help="Epochs courtes pour tester un point d'hyperparams.")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Secondes max pour la recherche (None = pas de limite).")

    parser.add_argument("--study-name", default=None,
                        help="Nom de l'étude (défaut = nom du modèle). "
                             "Relancer la même commande pour reprendre.")
    parser.add_argument("--storage", default=None,
                        help="URL SQLAlchemy (défaut = sqlite:///<save-dir>/optuna.db).")
    parser.add_argument("--pruner", choices=["median", "none"], default="median")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--batch-size", type=int, default=64,
                        help="Figé pendant la recherche (interagit avec lr).")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Figé pendant la recherche.")
    parser.add_argument("--lr-min", type=float, default=0.0,
                        help="eta_min du CosineAnnealingLR de chaque trial.")
    parser.add_argument("--mixup-prob", type=float, default=0.5,
                        help="Probabilité MixUp/CutMix, figée (0 = désactivé).")
    parser.add_argument("--amp", action="store_true",
                        help="Précision mixte (GPU uniquement).")

    parser.add_argument("--save-dir", default="optuna_studies",
                        help="Racine pour la DB SQLite + artefacts par étude.")
    args = parser.parse_args()
    args.model = resolve_name(args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    save_root = Path(args.save_dir)
    save_root.mkdir(parents=True, exist_ok=True)
    if args.storage is None:
        args.storage = f"sqlite:///{save_root / 'optuna.db'}"

    study_name = args.study_name or args.model
    study_dir = save_root / study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    pruner = (
        optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
        if args.pruner == "median"
        else optuna.pruners.NopPruner()
    )
    sampler = optuna.samplers.TPESampler(seed=args.seed)

    study = optuna.create_study(
        study_name=study_name,
        storage=args.storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    print(f"Study: {study_name}  |  Storage: {args.storage}")
    print(f"Trials existants: {len(study.trials)}  |  Budget: +{args.n_trials}")

    t0 = time.time()
    try:
        study.optimize(
            build_objective(args, device),
            n_trials=args.n_trials,
            timeout=args.timeout,
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\n[interrompu] sauvegarde des résultats partiels…")
    elapsed = time.time() - t0

    n_complete = sum(1 for t in study.trials if t.state == TrialState.COMPLETE)
    n_pruned = sum(1 for t in study.trials if t.state == TrialState.PRUNED)
    n_failed = sum(1 for t in study.trials if t.state == TrialState.FAIL)

    print(f"\n=== Recherche terminée en {elapsed:.0f}s ===")
    print(f"Trials totaux : {len(study.trials)}  "
          f"(complete={n_complete}, pruned={n_pruned}, failed={n_failed})")

    if n_complete == 0:
        print("Aucun trial complet — rien à sauvegarder.")
        return

    print(f"Best val top1 : {study.best_value:.4f}  (trial #{study.best_trial.number})")
    print(f"Best params   : {json.dumps(study.best_params, indent=2)}")

    search_space = {
        "lr": "log_uniform(3e-4, 3e-3)",
        "weight_decay": "log_uniform(1e-5, 5e-4)",
        "label_smoothing": "uniform(0.0, 0.15)",
    }
    arch_params = tunable_arch_params(args.model)
    if "dropout" in arch_params:
        search_space["dropout"] = "uniform(0.2, 0.6)"
    if "n_div" in arch_params:
        search_space["n_div"] = [4, 8, 16]

    summary = {
        "study_name": study_name,
        "model": args.model,
        "n_trials": len(study.trials),
        "n_complete": n_complete,
        "n_pruned": n_pruned,
        "n_failed": n_failed,
        "best_value": study.best_value,
        "best_trial_number": study.best_trial.number,
        "best_params": study.best_params,
        "search_space": search_space,
        "fixed": {
            "optimizer": "adamw",
            "scheduler": "cosine",
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "lr_min": args.lr_min,
            "mixup_prob": args.mixup_prob,
        },
        "epochs_per_trial": args.epochs_per_trial,
        "elapsed_s": round(elapsed, 1),
    }
    with open(study_dir / "best.json", "w") as f:
        json.dump(summary, f, indent=2)

    try:
        study.trials_dataframe().to_csv(study_dir / "trials.csv", index=False)
    except Exception as e:
        print(f"(export trials.csv échoué: {type(e).__name__}: {e})")

    write_rerun_script(
        study_dir / "rerun.sh", args.model, study.best_params,
        batch_size=args.batch_size, image_size=args.image_size,
        lr_min=args.lr_min, mixup_prob=args.mixup_prob,
    )

    print(f"\nArtefacts : {study_dir}/  (best.json, trials.csv, rerun.sh)")
    print("Reprendre la recherche : relancer la même commande.")


if __name__ == "__main__":
    main()
