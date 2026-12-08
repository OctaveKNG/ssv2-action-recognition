"""
Prédictions sur le split test (fichier de soumission) ou évaluation sur val,
à partir d'un ou plusieurs runs. Avec plusieurs runs, les probabilités
softmax sont moyennées (ensemble) ; chaque modèle garde son propre
INPUT_MODE et sa propre résolution.

    python predict.py runs/tsm_xshift_20260507-110055
    python predict.py runs/tsm_xshift_* runs/trn_tsm_attention_* --out submission.csv
    python predict.py runs/tsm_xshift_20260507-110055 --split val    # accuracy val

Sortie (split test) : CSV `video_name,label`, où label est l'indice de classe
(numéro du dossier, 000-032).
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ssv2.data import SmthSmthDataset
from ssv2.models import load_model
from ssv2.training import parse_model_args, to_device


def load_run(path: Path, device: torch.device):
    """Charge le meilleur checkpoint d'un run (poids EMA s'ils étaient meilleurs)."""
    ckpt_path = path / "best.pth" if path.is_dir() else path
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt["args"]
    model, input_mode = load_model(args["model"], args["num_classes"],
                                   **parse_model_args(args.get("model_arg")))
    use_ema = ("ema_state_dict" in ckpt
               and ckpt.get("ema_val_top1_acc", 0) >= ckpt.get("val_acc", 0))
    model.load_state_dict(ckpt["ema_state_dict"] if use_ema else ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"{ckpt_path}: {args['model']} | epoch {ckpt.get('epoch')} | "
          f"val top1 {ckpt.get('val_acc', float('nan')):.4f} | "
          f"{'EMA' if use_ema else 'raw'} weights")
    return model, input_mode, args["image_size"]


@torch.no_grad()
def predict_probs(model, input_mode: str, image_size: int, args, device):
    ds = SmthSmthDataset(args.archives, args.split, input_mode, image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    probs = []
    for inputs, _ in tqdm(loader, desc=args.split, leave=False):
        probs.append(model(*to_device(inputs, device)).float().softmax(dim=1).cpu())
    return torch.cat(probs), ds.samples


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+",
                        help="Dossiers de runs (runs/<...>/) ou fichiers .pth.")
    parser.add_argument("--archives", default="data/archives")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--out", default="submission.csv",
                        help="CSV de sortie (split test uniquement).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    total, samples = None, None
    for run in args.runs:
        model, input_mode, image_size = load_run(Path(run), device)
        probs, run_samples = predict_probs(model, input_mode, image_size, args, device)
        if samples is not None and run_samples != samples:
            raise RuntimeError("les modèles ne voient pas les mêmes vidéos")
        samples = run_samples
        total = probs if total is None else total + probs
        del model

    preds = total.argmax(dim=1).tolist()

    if args.split == "val":
        labels = torch.tensor([label for _, label in samples])
        acc = (torch.tensor(preds) == labels).float().mean().item()
        print(f"val top1 ({len(args.runs)} modèle(s)) : {acc:.4f}")
        return

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_name", "label"])
        for (video, _), pred in zip(samples, preds):
            writer.writerow([video, pred])
    print(f"{len(preds)} prédictions écrites dans {args.out}")


if __name__ == "__main__":
    main()
