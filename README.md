# Mutual Scaffold Learning

This repository is a research-oriented implementation that runs multiple deterministic “modes” (multi-mode forward passes) on the same input and trains them with cross-mode matching/monitoring (forced assignment + InfoNCE). The goal is to encourage the emergence of reusable internal “computational modes” (think: prefix-like operators / procedures) rather than brittle memorization.


## Quickstart

### Setup

Prepare a Python environment and install dependencies:

```bash
pip install matplotlib "datasets<4.0.0"
```

On the first run, the DeepMind Math dataset will be downloaded via HuggingFace Datasets.

### Run examples

Outputs (metrics and checkpoints) are saved under `--results_dir`.

Dataset can be specified via CLI (defaults are used if omitted):

- `--module`: DeepMind Math module (e.g. `arithmetic__add_or_sub`, `algebra__linear_1d`, `algebra__linear_2d`)
- `--train_samples`: number of samples from the train split
- `--val_samples`: number of samples from the test split

The loss regime is determined by `--n_modes`:

- `n_modes=1`: task loss only (`L_task`)
- `n_modes>1`: `L_task + λ_nce * L_NCE` (forced assignment + swap-CE InfoNCE; Monte-Carlo negatives)

When `n_modes>1`, the depth range used by forced assignment / InfoNCE can be adjusted via `Config.nce_exclude_first` and `Config.nce_exclude_last` in `train.py` (exclude a number of blocks from the beginning/end).

#### Single mode (`n_modes=1`: `L_task` only)

```bash
python train.py \
  --module algebra__linear_1d \
  --train_samples 100000 \
  --val_samples 10000 \
  --n_modes 1 \
  --steps 100000 \
  --val_every 5000 \
  --results_dir results_base
```

`--load` is optional; when provided, the script loads the checkpoint strictly (shape/keys must match).

#### Multi-mode (`n_modes>1`: `L_task + L_NCE`)

```bash
python train.py \
  --module algebra__linear_1d \
  --train_samples 100000 \
  --val_samples 10000 \
  --n_modes 8 \
  --steps 100000 \
  --val_every 5000 \
  --results_dir results_m8
```


## Outputs (`results_dir`)

- `train.csv` / `val.csv`: training/validation logs (losses, validation scores, etc.)
  - For `n_modes>1`, validation includes per-mode accuracies, the best mode id/score, and voting accuracy.
- `config.csv`: experiment settings (CLI args + `Config`) as `scope,key,value`
- `model.pt`: checkpoint
- `assignments_stepXXXXXX.json`: only when `n_modes > 1` (assignment + depth-alignment diagnostics)
- `depth_alignment_stepXXXXXX.png`: only when `n_modes > 1` (per-mode depth alignment maps)


## Motivation

Deep models’ internal procedures are hard to inspect and difficult to decompose/reuse as operators. When procedural constraints are weak, models can drift toward shortcut memorization.  
This project introduces cross-mode monitoring on internal representations (forced assignment + InfoNCE) to nudge learning toward reproducible, reusable internal procedures (“computational modes”).


## Method highlights

- Multi-mode execution: run multiple deterministic forward passes for the same input
- Forced assignment: create an explicit correspondence structure every step via external anchors
- Swap-CE InfoNCE with a contracted/shared denominator: the NCE score is computed from functional swap performance (token CE), with a detached native-CE baseline; negatives are sampled via Monte-Carlo and evaluated under `no_grad` (source-fixed / target-trained)

Note: we intentionally keep training directional (source-fixed / target-trained); making it bidirectional (training both sides) tends to reduce generalization.


## Contracted-denominator InfoNCE (swap-CE)

Anchors are meant to become shared logical junctions that all modes can pass through. At the same time, mode diversity (independent connection rules around those junctions) is essential, so we need to create local competition rather than globally separating modes by ID.

We therefore restrict the InfoNCE denominator to the candidate partner-mode set associated with each anchor (a contracted/shared denominator over that set). This keeps anchors reusable across modes while making the model discriminate and specialize only the connections around the anchor. For efficiency, the denominator is Monte-Carlo approximated by sampling a small number of negative (mode, depth) pairs each step.

The goal is not global separation of mode IDs, but the emergence of diverse, junction-conditioned connection rules.


## Forced assignment (cosine argmax)

In multi-mode training, forced assignment uses cosine similarity (graph-free) to match each anchor to a target (mode, depth) by argmax. For `K=2` anchors, assignment is without-replacement across anchors within each source mode (the two anchors must pick different target modes).


## Anchor selection

Anchors are chosen from a restricted set of candidate depths (`anchor_candidates`). Instead of re-sampling anchor depths randomly at every step, we form fixed depth pairs once at the start of training (independently per mode) and then select one pair deterministically each step (cycling over pairs). If `anchor_candidates` has an odd length, one depth is dropped to form pairs.

This prevents a single anchor depth from co-occurring with many different depths across steps, which would otherwise couple many anchor candidates within a mode via the contracted-denominator constraints. Fixing the within-mode pairing keeps anchor co-occurrence local and better matches the goal that junction representations remain broadly reusable across modes.


## Swap-CE score

We use a swap-based score inside InfoNCE. For one source (mode, anchor) query, define:

- `CE_swap`: task CE after swapping the source anchor hidden into a target (mode, depth) stream (with RMS norm matching) and continuing decoding
- `CE_native`: teacher-forced task CE of the target mode (detached baseline; per-sample and per-mode)

Score (computed per candidate target; `CE_native` uses that candidate’s mode):
`s = -log((CE_swap+eps)/(CE_native.detach()+eps))`

Cosine-augmented score:
`score = s + abs(s.detach) * cos(q_src, k_tgt)`

where `q_src` is the pooled representation at the source (mode, anchor depth) and is detached (source-fixed), and `k_tgt` is the pooled representation at the candidate target (mode, depth). For negatives, the cosine term is treated as a constant (evaluated under `no_grad`).


## Files

- `train.py`: training/evaluation entry point
- `model.py`: `MultiModeModel` (decoder-only Transformer; per-mode blocks are fully independent)
- `losses.py`: task loss / swap-CE InfoNCE / forced assignment
- `utils.py`: diagnostics aggregation and visualization
