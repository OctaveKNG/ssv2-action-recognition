"""
Test de bout en bout sur un mini-dataset synthétique :
pack_dataset → SmthSmthDataset → train.py (1 epoch) → predict.py.
"""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from ssv2.data import SmthSmthDataset
from ssv2.training import get_lr_step

from conftest import ROOT

CLASSES = ["000_Closing_something", "003_Folding_something"]
VIDEOS_PER_CLASS = {"train": 4, "val": 2}
N_TEST = 3


def _write_video(frames_dir, flow_dir, rng):
    frames_dir.mkdir(parents=True)
    flow_dir.mkdir(parents=True)
    for i in range(4):
        img = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        Image.fromarray(img).save(frames_dir / f"frame_{i:03d}.jpg")
    for i in range(3):
        for axis in "xy":
            img = rng.integers(0, 256, (48, 64), dtype=np.uint8)
            Image.fromarray(img).save(flow_dir / f"flow_{axis}_{i:03d}.jpg")


def run(*cmd, cwd):
    result = subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    vid = 0
    for split, n in VIDEOS_PER_CLASS.items():
        for cls in CLASSES:
            for _ in range(n):
                vid += 1
                _write_video(root / "frames" / split / cls / f"video_{vid}",
                             root / "optical_flow" / split / cls / f"video_{vid}", rng)
    for _ in range(N_TEST):
        vid += 1
        _write_video(root / "frames" / "test" / f"video_{vid}",
                     root / "optical_flow" / "test" / f"video_{vid}", rng)

    run(ROOT / "scripts" / "pack_dataset.py",
        "--frames-root", root / "frames", "--flow-root", root / "optical_flow",
        "--out", root / "archives", cwd=root)
    return root / "archives"


@pytest.mark.parametrize("mode,shapes", [
    ("rgb_first", [(3, 32, 32)]),
    ("rgb_stack", [(12, 32, 32)]),
    ("flow", [(6, 32, 32)]),
    ("two_stream", [(4, 3, 32, 32), (3, 2, 32, 32)]),
])
@pytest.mark.parametrize("split", ["train", "val"])
def test_dataset_shapes(archives, mode, shapes, split):
    ds = SmthSmthDataset(archives, split, mode, image_size=32)
    assert len(ds) == VIDEOS_PER_CLASS[split] * len(CLASSES)
    inputs, label = ds[0]
    assert [tuple(t.shape) for t in inputs] == shapes
    assert label in (0, 3)  # indice = numéro du dossier de classe


def test_test_split_has_no_labels(archives):
    ds = SmthSmthDataset(archives, "test", "two_stream", image_size=32)
    assert len(ds) == N_TEST
    assert all(label == -1 for _, label in ds.samples)


def test_lr_schedule_warmup_then_cosine():
    kw = dict(steps_per_epoch=10, base_lr=0.1, warmup_epochs=2, total_epochs=10)
    lrs = [get_lr_step(e, s, **kw) for e in range(10) for s in range(10)]
    assert lrs[0] == 0.0 and min(lrs) >= 0.0
    assert lrs[19] < lrs[20] == pytest.approx(0.1)     # fin du warmup
    assert lrs[-1] < 1e-2                              # cosine → ~0


def test_train_then_predict(archives, tmp_path):
    runs = tmp_path / "runs"
    run(ROOT / "train.py", "--model", "tsm_xshift", "--archives", archives,
        "--epochs", "2", "--batch-size", "4", "--image-size", "32",
        "--num-workers", "0", "--save-dir", runs,
        "--lr-schedule", "step", "--warmup-epochs", "1", "--seed", "0", cwd=tmp_path)

    (run_dir,) = runs.iterdir()
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["n_epochs_run"] == 2
    assert (run_dir / "best.pth").exists()
    assert (run_dir / "report_curves.png").exists()

    lrs = [float(r["lr"]) for r in csv.DictReader(open(run_dir / "history.csv"))]
    assert all(lr >= 0 for lr in lrs)

    out = tmp_path / "submission.csv"
    run(ROOT / "predict.py", run_dir, run_dir, "--archives", archives,
        "--num-workers", "0", "--out", out, cwd=tmp_path)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == N_TEST
    assert all(0 <= int(r["label"]) < 33 for r in rows)

    stdout = run(ROOT / "predict.py", run_dir, "--archives", archives,
                 "--split", "val", "--num-workers", "0", cwd=tmp_path)
    assert "val top1" in stdout

    ckpt = torch.load(run_dir / "best.pth", weights_only=False)
    assert ckpt["args"]["model"] == "tsm_xshift"


def test_tune_one_trial(archives, tmp_path):
    pytest.importorskip("optuna")
    studies = tmp_path / "studies"
    run(ROOT / "tune.py", "--model", "tsm_xshift", "--archives", archives,
        "--n-trials", "1", "--epochs-per-trial", "1", "--batch-size", "4",
        "--image-size", "32", "--num-workers", "0", "--save-dir", studies,
        cwd=tmp_path)
    best = json.loads((studies / "tsm_xshift" / "best.json").read_text())
    assert set(best["best_params"]) == {"lr", "weight_decay", "label_smoothing",
                                        "dropout", "n_div"}
    assert (studies / "tsm_xshift" / "rerun.sh").read_text().startswith("#!/usr/bin/env bash")


def test_random_erasing_is_clip_consistent(archives):
    torch.manual_seed(0)
    ds = SmthSmthDataset(archives, "train", "rgb_stack", image_size=32, random_erase_prob=1.0)
    (x,), _ = ds[0]
    frames = x.view(4, 3, 32, 32)
    same_everywhere = (frames == frames[:1]).all(dim=0).all(dim=0)   # (H, W)
    assert same_everywhere.sum() >= 0.02 * 32 * 32 * 0.5             # la boîte effacée
    val = SmthSmthDataset(archives, "val", "rgb_stack", image_size=32, random_erase_prob=1.0)
    assert val.random_erase_prob == 0.0


def test_train_best_recipe(archives, tmp_path):
    runs = tmp_path / "runs"
    run(ROOT / "train.py", "--model", "trn_tsm_self_attention", "--archives", archives,
        "--epochs", "1", "--batch-size", "4", "--image-size", "32", "--num-workers", "0",
        "--save-dir", runs, "--optimizer", "sgd", "--lr", "0.05", "--weight-decay", "7e-4",
        "--warmup-epochs", "1", "--lr-schedule", "step", "--mixup-prob", "0.65",
        "--random-erase-prob", "0.25", "--model-arg", "drop_path=0.15", "--seed", "42",
        cwd=tmp_path)
    (run_dir,) = runs.iterdir()
    assert json.loads((run_dir / "summary.json").read_text())["n_epochs_run"] == 1
