# Action recognition on Something-Something v2 from 4 frames

Video action classification on a 32-class subset of
[Something-Something v2](https://developer.qualcomm.com/software/ai-datasets/something-something),
from only **4 RGB frames per clip** (plus the TVL1 optical flow between them).
Every model is trained from scratch: pretrained weights were not allowed.

Built by **Samuel Devico** and **Octave Koenig** for the applied deep learning
lab module at École Polytechnique, supervised by Vicky Kalogeiton.

- Best single model: **43.1 % top-1 on the validation set** (32 classes).
- Final submission: **0.54 on the private leaderboard, 4th out of 35**.

Something-Something is hard by design: the classes are defined by *what happens*
rather than by *what is seen* ("pulling something from left to right" vs.
"from right to left", "putting something into something" vs. "pretending to").
A model that sees a single frame reaches 14 % validation accuracy here, so the
whole project is about getting temporal information out of 4 frames.

## Approach

The project went through two phases.

### 1. Two-stream exploration with small backbones

Each clip comes as 4 RGB frames and 3 optical-flow pairs (x and y components
between consecutive frames, computed with TVL1). We first compared ways of
combining an appearance stream and a motion stream, with small 2D backbones
(1.2–2.7 M parameters) at 112 px, roughly in this order:

| Model | Idea |
|---|---|
| `cnn_rgb`, `cnn_flow` | Single-stream baselines: one frame, or the 6 stacked flow maps. |
| `cnn_two_stream` | Shared 2D CNN applied per frame / per flow pair, features concatenated. |
| `r2plus1d_two_stream` | (2+1)D convolutions: spatial then temporal ([Tran et al., 2018](https://arxiv.org/abs/1711.11248)). |
| `tsm_two_stream` | Temporal Shift Module: shift 1/8 of the channels by ±1 frame before each block, zero parameters ([Lin et al., 2019](https://arxiv.org/abs/1811.08383)). |
| **`tsm_xshift`** | **TSM + cross-modal shift**: after each block, swap a slice of channels between the RGB and flow branches at the aligned timestep. Fusion at every depth, still at zero parameters and zero FLOPs. |
| `tsm_xshift_gating` / `_crossattn` / `_trn` | Ablations of `tsm_xshift`: gated late fusion, learned cross-modal attention instead of the fixed swap, and TRN pairwise temporal relations instead of mean pooling ([Zhou et al., 2018](https://arxiv.org/abs/1711.08496)). |
| `tsm_xshift_v2` | Learned 1×1 adapters on the swapped channels, residual blocks, learned temporal aggregation, MLP head. |
| `tsm_interleaved` | A single shared backbone over the interleaved sequence RGB₀, flow₀, RGB₁, … so that every temporal shift is cross-modal; modality-specific BatchNorm. |

```mermaid
flowchart LR
    F["4 RGB frames"] --> R1["TSM block 1"] --> R2["TSM block 2"] --> R3["TSM block 3"] --> R4["TSM block 4"] --> RP["mean over time"]
    O["3 flow pairs"] --> O1["TSM block 1"] --> O2["TSM block 2"] --> O3["TSM block 3"] --> O4["TSM block 4"] --> OP["mean over time"]
    R1 <-. "channel swap" .-> O1
    R2 <-. "channel swap" .-> O2
    R3 <-. "channel swap" .-> O3
    RP --> C["concat → linear → 33 logits"]
    OP --> C
```

In `tsm_xshift`, flow pair i (frame i → i+1) is aligned with frame i. The
temporal shift moves channels `[0:C/8]` and `[C/8:2C/8]`, the cross-modal swap
uses `[2C/8:4C/8]`, so the two never overwrite each other.

### 2. A larger RGB model with heavy regularization

The small models overfit early (see the results below). The second phase scaled
up the RGB stream and leaned on regularization instead of the optical flow:

| Model | Idea |
|---|---|
| `trn_tsm` | ResNet-18 at 224 px with TSM in every residual block and stochastic depth, then a multi-scale TRN head over all subsets of 2, 3 and 4 frames ([Zhou et al., 2018](https://arxiv.org/abs/1711.08496)). |
| `trn_tsm_attention` | Adds temporal self-attention at each spatial position of the last feature map, before pooling: each location attends to the same location in the other frames. |
| **`trn_tsm_self_attention`** | **Adds a learned temporal position embedding to that attention.** Without it, self-attention is invariant to the order of the frames, which is exactly what defines classes such as "pushing" vs. "pulling". |

```mermaid
flowchart LR
    F["4 RGB frames<br/>224 × 224"] --> B["ResNet-18<br/>+ TSM in every block"]
    B --> A["self-attention over time<br/>at each of the 7 × 7 positions<br/>+ temporal position embedding"]
    A --> P["average pool<br/>→ 4 frame features"]
    P --> T2["relations on frame pairs"]
    P --> T3["relations on triplets"]
    P --> T4["relation on all 4 frames"]
    T2 --> L["average → logits"]
    T3 --> L
    T4 --> L
```

## Results

### Phase 2: up to 43.1 % validation top-1

| Model | Params | Recipe | Val top-1 |
|---|---:|---|---:|
| `trn_tsm` | 12.6 M | base | 36.1 % |
| `trn_tsm_attention` | 13.6 M | base | 41.85 % |
| **`trn_tsm_self_attention`** | 13.6 M | stronger regularization | **43.1 %** |

The base recipe, shared by all three runs:

| | |
|---|---|
| Input | 4 frames, 224 × 224 |
| Optimizer | SGD, Nesterov momentum 0.9, batch 32, 80 epochs |
| Learning rate | 0.05, 5 epochs of linear warmup then cosine decay (per step) |
| Weight decay | 5e-4 (not on biases and norm parameters) |
| Augmentation | random resized crop, color jitter and RandAugment shared across the 4 frames; MixUp/CutMix (p = 0.5) |
| Regularization | label smoothing 0.1, stochastic depth 0.1, dropout 0.5 in the TRN heads, gradient clipping at 5 |
| Evaluation | weight EMA (decay 0.9999), the better of raw and EMA weights is kept |

The stronger regularization of the best run raises weight decay to 7e-4,
MixUp/CutMix to p = 0.65 and stochastic depth to 0.15, and adds random erasing
of the same box in all 4 frames (p = 0.25):

```bash
python train.py --model trn_tsm_self_attention --image-size 224 --batch-size 32 --epochs 80 \
    --optimizer sgd --lr 0.05 --weight-decay 7e-4 --warmup-epochs 5 --lr-schedule step \
    --label-smoothing 0.1 --mixup-prob 0.65 --random-erase-prob 0.25 \
    --model-arg drop_path=0.15 --amp
```

With the recipe fixed, attending across frames at each spatial position adds
5.75 points over pooling each frame independently. The last 1.25 points come from
the temporal position embedding and the stronger regularization together; we
did not separate the two.

These runs were trained with standalone versions of the recipe that read the
raw frame folders, and their training logs were not kept. `train.py`
implements the same procedure on the packed archives, with the same models
(checked to produce identical outputs from the same weights).

### Two-stream exploration (validation set)

21 complete runs were logged during the first phase: 112 px inputs, AdamW and
cosine annealing, without online data augmentation (a few runs used offline
crop/rotation augmentation). The best run per model:

![Best validation top-1 per model](assets/model_comparison.png)

| Model | Val top-1 | Val top-5 | Params |
|---|---:|---:|---:|
| `tsm_xshift` | **29.7 %** | 62.2 % | 2.4 M |
| `tsm_xshift_gating` | 27.9 % | 60.9 % | 2.6 M |
| `tsm_xshift_crossattn` | 27.9 % | 62.3 % | 2.4 M |
| `tsm_two_stream` | 27.4 % | 59.5 % | 2.4 M |
| `tsm_xshift_trn` | 27.1 % | 60.5 % | 2.6 M |
| `cnn_two_stream` | 26.2 % | 58.4 % | 2.4 M |
| `tsm_xshift_v2` | 22.9 % | 55.1 % | 2.7 M |
| `r2plus1d_two_stream` | 22.5 % | 52.4 % | 1.3 M |
| `tsm_interleaved` | 22.4 % | 54.1 % | 1.2 M |
| `cnn_flow` | 16.0 % | 42.9 % | 1.2 M |
| `cnn_rgb` | 14.1 % | 42.0 % | 1.2 M |

All runs with their hyperparameters are in
[`results/validation_runs.csv`](results/validation_runs.csv).

What we took away from it:

- **Temporal information matters more than appearance.** Flow alone beats a
  single RGB frame, and fusing both streams adds more than 10 points over
  either one.
- **Fusing early helps.** The zero-cost cross-modal swap (`tsm_xshift`) improves
  on two isolated TSM branches: +1.5 points at the same hyperparameters
  (28.9 % vs. 27.4 %), +2.3 for the best run. Making that fusion learnable or
  more expressive (gating, cross-attention, TRN, `v2` adapters) did not help at
  this scale.
- **Overfitting is the limit.** Train loss keeps falling while validation loss
  flattens after about 10 epochs (curves below). Phase 2 combined a larger
  backbone at 224 px with much stronger regularization; together, they took
  validation accuracy from 29.7 % to 43.1 %, without the optical flow.

![Training curves of the best two-stream run](assets/training_curves.png)

The per-class breakdown of `tsm_xshift` shows the same picture: directional
motions ("pulling left → right", "moving down") are the easiest classes. The
hardest are the "pretending to…" classes, which differ from their real
counterpart only in the outcome, along with "spilling", "picking up" and
"putting behind".

<p align="center"><img src="assets/per_class_f1.png" width="560" alt="Per-class F1 of the best two-stream run"></p>

## Repository layout

```
├── train.py                 training CLI (one run → runs/<model>_<timestamp>/)
├── predict.py               test-set predictions / ensembles → submission CSV
├── tune.py                  Optuna hyperparameter search with median pruning
├── report.py                regenerate a run's figures and console summary
├── ssv2/
│   ├── data.py              tar-backed dataset, clip-consistent augmentation
│   ├── training.py          MixUp/CutMix, EMA, LR schedules, train/eval loops
│   ├── report.py            curves, per-class F1, confusion matrices
│   └── models/              one file per model, loaded by name
├── scripts/
│   ├── compute_optical_flow.py   TVL1 flow for every pair of consecutive frames
│   ├── clean_dataset.py          drop incomplete videos and misplaced flow files
│   └── pack_dataset.py           pack ~587k JPEGs into indexed tar archives
├── tests/                   unit tests + end-to-end test on a synthetic dataset
├── results/                 metrics of the logged validation runs
└── assets/                  figures used in this README
```

## Usage

```bash
pip install -r requirements.txt
```

### Data

The dataset is not included. The scripts expect:

```
data/frames/{train,val}/<NNN_ClassName>/<video_id>/frame_000.jpg … frame_003.jpg
data/frames/test/<video_id>/frame_000.jpg …
```

```bash
python scripts/compute_optical_flow.py     # data/frames → data/optical_flow (TVL1)
python scripts/clean_dataset.py --apply    # remove incomplete videos
python scripts/pack_dataset.py             # → data/archives/*.tar + .index.json
```

The 4 frames and 6 flow maps per video add up to ~587k small JPEGs, which made
copies between machines and data loading slow. They are packed into one
uncompressed tar per split and modality, plus a JSON index of each member's byte
offset: the dataset reads images with a single `seek` + `read`, and each
DataLoader worker opens its own file handle after forking.

### Training

```bash
python train.py --model tsm_xshift --image-size 112 --epochs 20   # best two-stream model
```

The command for the best model is in [Results](#phase-2-up-to-431--validation-top-1).
Model hyperparameters are passed with `--model-arg key=value` (e.g.
`--model-arg dropout=0.3 --model-arg n_div=4`). `python train.py --help` lists
all options, including the MixUp/CutMix probability, EMA decay, label smoothing
and early stopping.

Training augmentations are sampled once per clip and applied identically to all
its frames and flow maps (random resized crop, color jitter and RandAugment on
RGB only). Horizontal flips and time reversal are deliberately excluded: they
would turn "left to right" into "right to left" and "opening" into "closing".

The models output 33 logits indexed by class-folder number (`000`–`032`);
folder `027` does not exist in this subset, so that output is never a target.

### Prediction, tuning, reports

```bash
python predict.py runs/<run>                                      # → submission.csv
python predict.py runs/<run_a> runs/<run_b> --out ensemble.csv    # softmax averaging
python predict.py runs/<run> --split val                          # val accuracy
python tune.py --model tsm_xshift --n-trials 30 --image-size 112
python report.py runs/<run>
```

### Tests

```bash
pytest tests/
```

Runs a forward/backward pass of every model and an end-to-end
pack → train → predict → tune pipeline on a tiny synthetic dataset, on CPU.

## Authors

- Samuel Devico ([@Squeeel](https://github.com/Squeeel))
- Octave Koenig ([@OctaveKNG](https://github.com/OctaveKNG))

Supervised by Vicky Kalogeiton, École Polytechnique.
