import argparse
import csv
import json
import math
import os
import random
import time
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from model import MultiModeModel
from losses import ce_per_sample, forced_assignment_cosine, swap_ce_nce_loss, task_ce_loss
from utils import (
    aggregate_transition_counts_by_m,
    merge_transition_counts_by_mn,
    save_config_csv,
    save_depth_alignment_maps,
    stringify_transition_counts_by_m,
    stringify_transition_counts_by_mn,
)


# --- Configuration ---

class Config:
    # model
    d_model = 256
    n_heads = 8
    depth = 13                 # number of depth steps (L)
    max_seq_len = 256
    recurrent = False          # if True, repeat the same TransformerBlock `depth` times

    ### multi-mode settings ###
    n_anchors = 2              # >=2
    anchor_candidates = [1, 3, 5, 7, 9, 11]  # None -> sample from all allowed depths; or list of allowed anchor depths (0-indexed)

    # NCE (used only when n_modes > 1)
    lambda_nce = 0.1           # NCE loss weight
    tau = 0.1                  # temperature for NCE logits (score / tau)
    fa_pos_topk = 4            # top-k candidate modes per anchor (for extra positive sampling)
    
    nce_exclude_first = 0      # NCE/assignment depth range: exclude first blocks
    nce_exclude_last = 1       # NCE/assignment depth range: exclude last blocks
    nce_batch_frac = 0.5       # target NCE batch fraction after the initial 1.0 -> decay over the first 10% of training
    nce_sources_per_step = 2   # number of (source mode, anchor) queries per step for NCE
    nce_n_neg_per_source = 2   # number of negative (mode,depth) pairs per sample (per source query)
    nce_eps = 1e-6             # epsilon for score log-ratio: log((CE_native+eps)/(CE_swap+eps))
    ###########################

    # optimization
    batch_size = 128
    lr = 2e-4
    warmup_steps = 1000        # linear warmup steps, then cosine decay to 10% of lr
    weight_decay = 0.1
    betas = (0.9, 0.98)
    clip_norm = 1.0
    label_smoothing = 0.05
    seed = 42

    # mixed precision (bf16 AMP; CUDA only)
    amp = True

    # eval / generation
    max_new_tokens = 32

    # device
    device = "cuda" if torch.cuda.is_available() else "cpu"

# global constants
IGNORE_INDEX = -100  # standard ignore index for CrossEntropyLoss


# --- Char-level Tokenizer ---

class CharTokenizer:
    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    SEP_TOKEN = "<SEP>"
    UNK_TOKEN = "<UNK>"
    SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, SEP_TOKEN, UNK_TOKEN]

    def __init__(self, texts):
        chars = sorted(set(c for text in texts for c in text))
        self.itos = self.SPECIAL_TOKENS + chars
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

        self.pad_id = self.stoi[self.PAD_TOKEN]
        self.bos_id = self.stoi[self.BOS_TOKEN]
        self.eos_id = self.stoi[self.EOS_TOKEN]
        self.sep_id = self.stoi[self.SEP_TOKEN]
        self.unk_id = self.stoi[self.UNK_TOKEN]

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text, add_bos=False, add_eos=False):
        text = str(text).strip()
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            ids.append(self.stoi.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        chars = []
        for idx in ids:
            if idx in (self.pad_id, self.bos_id):
                continue
            if idx == self.eos_id:
                break
            if idx == self.sep_id:
                # skip SEP in normal decoding
                continue
            if 0 <= idx < len(self.itos):
                chars.append(self.itos[idx])
        return "".join(chars)


# --- Dataset wrapper ---

class MathQADataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


# --- Collate function (decoder-only) ---

def create_collate_fn(tokenizer, max_seq_len):
    """
    Builds a single sequence:
      [BOS] + question + [SEP] + answer + [EOS]
    Then creates:
      input_ids = tokens[:-1]
      labels    = tokens[1:]
    Labels are masked so only answer tokens and EOS contribute to the loss.
    """
    def collate_fn(batch):
        input_seqs = []
        label_seqs = []
        questions = []
        answers = []

        for question, answer in batch:
            questions.append(question)
            answers.append(answer)

            q_ids = tokenizer.encode(question, add_bos=False, add_eos=False)
            a_ids = tokenizer.encode(answer, add_bos=False, add_eos=False)

            tokens = [tokenizer.bos_id] + q_ids + [tokenizer.sep_id] + a_ids + [tokenizer.eos_id]

            if len(tokens) > max_seq_len:
                # Truncate conservatively to fit. Keep BOS, SEP, and EOS.
                tokens = tokens[:max_seq_len]
                # Ensure last token is EOS if possible
                tokens[-1] = tokenizer.eos_id

            # Find SEP position in tokens (should exist)
            try:
                sep_pos = tokens.index(tokenizer.sep_id)
            except ValueError:
                # Fallback (should not happen)
                sep_pos = len(tokens) // 2

            input_ids = tokens[:-1]
            labels = tokens[1:]

            # Mask labels so only targets that are in the answer segment (and EOS) contribute.
            # labels[k] corresponds to tokens[k+1].
            # Answer begins at tokens[sep_pos + 1] -> labels index sep_pos.
            masked_labels = [IGNORE_INDEX] * len(labels)
            for k in range(sep_pos, len(labels)):
                masked_labels[k] = labels[k]

            input_seqs.append(input_ids)
            label_seqs.append(masked_labels)

        max_len = max(len(x) for x in input_seqs)

        def pad_inputs(seqs, pad_value):
            padded = [seq + [pad_value] * (max_len - len(seq)) for seq in seqs]
            return torch.tensor(padded, dtype=torch.long)

        input_batch = pad_inputs(input_seqs, tokenizer.pad_id)         # [B, L]
        labels_batch = pad_inputs(label_seqs, IGNORE_INDEX)            # [B, L]

        key_padding_mask = input_batch.eq(tokenizer.pad_id)            # [B, L] True = pad

        return input_batch, labels_batch, key_padding_mask, questions, answers

    return collate_fn


# --- Greedy generation (decoder-only) ---

@torch.no_grad()
def greedy_generate_answer(model, tokenizer, questions, device, mode_id=0, max_new_tokens=32, use_amp=False):
    model.eval()
    B = len(questions)
    if B == 0:
        return []

    # Build right-padded prefixes: [BOS] + question + [SEP]
    prefix_ids = [
        [tokenizer.bos_id] + tokenizer.encode(q, add_bos=False, add_eos=False) + [tokenizer.sep_id]
        for q in questions
    ]
    # Track each sample's current effective length (next write position).
    seq_lens = torch.tensor([len(ids) for ids in prefix_ids], dtype=torch.long, device=device)
    
    max_prefix_len = seq_lens.max().item()
    pad_id = tokenizer.pad_id
    eos_id = tokenizer.eos_id
    
    padded_input = []
    for ids in prefix_ids:
        padded_input.append(ids + [pad_id] * (max_prefix_len - len(ids)))
    
    input_ids = torch.tensor(padded_input, dtype=torch.long, device=device) # [B, L]
    
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        if input_ids.size(1) >= model.max_seq_len:
            break

        # Ensure we have room to write at index seq_lens[b].
        if seq_lens.max().item() >= input_ids.size(1):
             pad_col = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
             input_ids = torch.cat([input_ids, pad_col], dim=1)

        key_padding_mask = input_ids.eq(pad_id)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=bool(use_amp) and device.type == "cuda",
        ):
            logits = model.forward_mode(
                input_ids=input_ids,
                mode_id=mode_id,
                key_padding_mask=key_padding_mask,
            ) # [B, L, V]

        # IMPORTANT: use each sample's last non-pad token (seq_lens - 1), not logits[:, -1].
        target_indices = (seq_lens - 1).view(B, 1, 1).expand(B, 1, logits.size(2))
        last_token_logits = logits.gather(1, target_indices).squeeze(1) # [B, V]
        
        next_ids = last_token_logits.argmax(dim=-1) # [B]
        
        # Keep finished samples emitting EOS (so they stop changing).
        next_ids = next_ids.masked_fill(finished, eos_id)
        
        finished = finished | (next_ids == eos_id)

        # Write the next token at the per-sample next position.
        input_ids.scatter_(1, seq_lens.view(B, 1), next_ids.view(B, 1))
        
        # Only advance lengths for unfinished samples (saves compute).
        seq_lens = seq_lens + (~finished).long()
        
        if finished.all():
            break

    # Decode only answer tokens (after SEP until EOS/pad).
    sep_id = tokenizer.sep_id
    preds = []
    input_ids_list = input_ids.cpu().tolist()
    
    for b, ids in enumerate(input_ids_list):
        try:
            sep_pos = ids.index(sep_id)
        except ValueError:
            sep_pos = -1
        
        ans_ids = []
        if sep_pos != -1:
            for tid in ids[sep_pos + 1 :]:
                if tid == eos_id or tid == pad_id:
                    break
                ans_ids.append(tid)
        
        preds.append(tokenizer.decode(ans_ids).strip())
        
    return preds


# --- Evaluation ---

@torch.no_grad()
def evaluate_exact_match(model, dataloader, tokenizer, device, mode_id=0, max_batches=-1, max_new_tokens=32, use_amp=False):
    """
    Exact match on decoded answer strings (batched generation).
    """
    model.eval()
    correct = 0
    total = 0

    for b_idx, (_, _, _, questions, answers) in enumerate(dataloader):
        if max_batches is not None and max_batches > 0 and b_idx >= max_batches:
            break

        questions = list(questions)
        answers = list(answers)
        preds = greedy_generate_answer(
            model=model,
            tokenizer=tokenizer,
            questions=questions,
            device=device,
            mode_id=mode_id,
            max_new_tokens=max_new_tokens,
            use_amp=use_amp,
        )
        for pred, gold in zip(preds, answers):
            if pred == str(gold).strip():
                correct += 1
            total += 1

    return correct / max(total, 1)


@torch.no_grad()
def evaluate_exact_match_all_modes(
    model,
    dataloader,
    tokenizer,
    device,
    *,
    n_modes: int,
    max_batches=-1,
    max_new_tokens=32,
    use_amp=False,
):
    """
    Exact match for all modes + majority voting (string-level).
    Returns:
      - acc_by_mode: list[float] length n_modes
      - best_mode_id: int (argmax acc; tie -> smaller id)
      - best_acc: float
      - vote_acc: float (majority vote over predicted answer strings; tie -> smaller mode id)
    """
    model.eval()
    n_modes = int(n_modes)
    if n_modes <= 0:
        return [], 0, 0.0, 0.0

    correct_by_mode = [0 for _ in range(n_modes)]
    vote_correct = 0
    total = 0

    for b_idx, (_, _, _, questions, answers) in enumerate(dataloader):
        if max_batches is not None and max_batches > 0 and b_idx >= max_batches:
            break

        questions = list(questions)
        answers = [str(a).strip() for a in list(answers)]
        B = len(questions)
        if B == 0:
            continue

        preds_by_mode = []
        for m in range(n_modes):
            preds_m = greedy_generate_answer(
                model=model,
                tokenizer=tokenizer,
                questions=questions,
                device=device,
                mode_id=m,
                max_new_tokens=max_new_tokens,
                use_amp=use_amp,
            )
            preds_m = [str(p).strip() for p in preds_m]
            preds_by_mode.append(preds_m)

            for pred, gold in zip(preds_m, answers):
                if pred == gold:
                    correct_by_mode[m] += 1

        # Majority voting per-sample over answer strings (tie-break: choose the smallest mode_id).
        for i in range(B):
            counts = {}
            first_mode = {}
            for m in range(n_modes):
                p = preds_by_mode[m][i]
                counts[p] = counts.get(p, 0) + 1
                if p not in first_mode:
                    first_mode[p] = m
            voted_pred = min(counts.keys(), key=lambda p: (-counts[p], first_mode[p]))
            if voted_pred == answers[i]:
                vote_correct += 1

        total += B

    denom = max(total, 1)
    acc_by_mode = [c / denom for c in correct_by_mode]
    best_mode_id = 0
    best_acc = acc_by_mode[0] if len(acc_by_mode) > 0 else 0.0
    for m, acc in enumerate(acc_by_mode):
        if (acc > best_acc) or (acc == best_acc and m < best_mode_id):
            best_mode_id = m
            best_acc = acc
    vote_acc = vote_correct / denom
    return acc_by_mode, best_mode_id, best_acc, vote_acc


# --- Data loading (DeepMind Math) ---

def load_deepmind_math_pairs(module_name, train_samples, val_samples, seed=42):
    ds = load_dataset("deepmind/math_dataset", module_name)
    train_split = ds["train"]   # combines train-easy/medium/hard
    val_split = ds["test"]      # interpolate

    rng = np.random.default_rng(seed)

    def subsample(split, n):
        n = min(n, len(split))
        indices = rng.permutation(len(split))[:n]
        subset = split.select(indices.tolist())
        pairs = []
        for ex in subset:
            q = str(ex["question"]).strip()
            a = str(ex["answer"]).strip()
            pairs.append((q, a))
        return pairs

    train_pairs = subsample(train_split, train_samples)
    val_pairs = subsample(val_split, val_samples)
    return train_pairs, val_pairs


# --- Main ---

def parse_args():
    p = argparse.ArgumentParser()
    # dataset
    p.add_argument("--module", type=str, default="algebra__linear_1d", help="DeepMind Math module (e.g. algebra__linear_1d/2d, arithmetic__add_or_sub).")
    p.add_argument("--train_samples", type=int, default=100000, help="Samples from train split (max ~2,000,000).")
    p.add_argument("--val_samples", type=int, default=10000, help="Samples from test split (interpolate: max 10,000).")
    # training regime
    p.add_argument("--n_modes", type=int, default=8, help="1=single-mode (no NCE). >1=multi-mode (w/ NCE).")
    p.add_argument("--load", type=str, default=None, help="Checkpoint path to load before training")
    # training settings
    p.add_argument("--steps", type=int, required=True, help="Number of training steps to run")
    p.add_argument("--val_every", type=int, default=5000, help="Run validation every N steps")
    p.add_argument("--results_dir", type=str, default="results", help="Directory for logs/metrics/checkpoints")
    return p.parse_args()


def save_checkpoint(path, *, model):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)


def load_checkpoint(path, *, model, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    print("[load_checkpoint] strict load OK")


def _normalize_anchor_candidates(anchor_candidates, *, depth: int, exclude_first: int, exclude_last: int) -> np.ndarray:
    """
    Returns a 1D numpy array of unique, sorted candidate depths (0-indexed).
    Candidates are validated to be within [exclude_first, depth - exclude_last).
    If anchor_candidates is None, returns the full allowed range.
    """
    start = exclude_first
    end = depth - exclude_last
    if start < 0 or exclude_last < 0 or end <= start:
        raise ValueError(f"Invalid depth range for anchors: start={start}, end={end} (depth={depth})")

    if anchor_candidates is None:
        return np.arange(start, end, dtype=np.int64)

    # Accept any iterable of ints.
    try:
        raw = [int(x) for x in list(anchor_candidates)]
    except Exception as e:
        raise ValueError(f"anchor_candidates must be None or an iterable of ints. got {type(anchor_candidates)}") from e

    uniq = sorted(set(raw))
    bad = [x for x in uniq if not (start <= x < end)]
    if bad:
        raise ValueError(f"anchor_candidates contains out-of-range depths {bad[:10]} (allowed: [{start},{end}))")
    return np.array(uniq, dtype=np.int64)


def _prepare_multimode(cfg, *, n_modes: int) -> np.ndarray:
    """
    Validate the minimal requirements for multi-mode (NCE + forced assignment) and
    return the allowed anchor candidate depths as a 1D numpy array.
    """
    K = int(cfg.n_anchors)
    if K != 2:
        raise ValueError(f"Currently only n_anchors=2 is supported. got n_anchors={K}")
    if int(n_modes) < 3:
        raise ValueError(f"Multi-mode requires n_modes>=3 (need >=2 partner modes). got n_modes={int(n_modes)}")

    if float(cfg.tau) <= 0.0:
        raise ValueError("tau must be > 0")

    candidates = _normalize_anchor_candidates(
        cfg.anchor_candidates,
        depth=int(cfg.depth),
        exclude_first=int(cfg.nce_exclude_first),
        exclude_last=int(cfg.nce_exclude_last),
    )
    if int(candidates.size) < K:
        raise ValueError(f"Not enough anchor_candidates for n_anchors={K}. have={int(candidates.size)}")
    return candidates


def _build_fixed_anchor_pairs_by_mode(*, candidates: np.ndarray, n_modes: int, seed: int):
    """
    Build fixed anchor depth pairs per mode.
    - candidates: 1D array of allowed depths (0-indexed). If odd, the last element is dropped.
    - For each mode, we create a random permutation and pair consecutive depths.
    """
    cand = np.asarray(candidates, dtype=np.int64)
    n_pairs = int(cand.size) // 2
    if n_pairs < 1:
        raise ValueError("Need at least 2 anchor_candidates to form one fixed pair.")

    pairs_by_mode = []
    base_seed = int(seed)
    for m in range(int(n_modes)):
        rng_m = np.random.default_rng(base_seed + 10007 * (m + 1))
        perm = rng_m.permutation(cand)[: 2 * n_pairs]
        pairs = perm.reshape(n_pairs, 2)
        pairs_by_mode.append([(int(a), int(b)) for (a, b) in pairs])
    return pairs_by_mode, n_pairs

    
def main():
    args = parse_args()
    cfg = Config()
    n_modes = int(args.n_modes)
    if n_modes < 1:
        raise ValueError(f"--n_modes must be >= 1. got {n_modes}")

    # reproducibility
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # device
    device = torch.device(cfg.device)
    print(f"Device: {device}")
    amp_enabled = bool(cfg.amp) and device.type == "cuda"

    def time_sync():
        if device.type == "cuda": torch.cuda.synchronize()
        return time.perf_counter()

    # Multi-mode (n_modes>1) uses L_task + L_NCE with forced assignment.
    use_multimode = (n_modes > 1)
    
    if use_multimode:
        anchor_candidates_arr = _prepare_multimode(cfg, n_modes=n_modes)
    else:
        anchor_candidates_arr = None

    # 1) Load data
    print(f"Loading DeepMind Math module: {args.module}")
    train_pairs, val_pairs = load_deepmind_math_pairs(args.module, args.train_samples, args.val_samples, seed=cfg.seed)
    print(f"Train samples: {len(train_pairs)}, Val samples: {len(val_pairs)}")
    print(f"Example: Q='{train_pairs[0][0]}' -> A='{train_pairs[0][1]}'")

    # 2) Build tokenizer from Q/A texts
    all_texts = [q for q, a in train_pairs + val_pairs] + [a for q, a in train_pairs + val_pairs]
    tokenizer = CharTokenizer(all_texts)
    print(f"Vocab size: {tokenizer.vocab_size}")

    # 3) Dataset / DataLoader
    train_ds = MathQADataset(train_pairs)
    val_ds = MathQADataset(val_pairs)

    collate_fn = create_collate_fn(tokenizer, max_seq_len=cfg.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=4, collate_fn=collate_fn)

    # 4) Model
    model = MultiModeModel(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        depth=cfg.depth,
        max_seq_len=cfg.max_seq_len,
        pad_id=tokenizer.pad_id,
        n_modes=n_modes,
        recurrent=bool(cfg.recurrent),
    ).to(device)

    print(f"Regime: n_modes={n_modes} use_multimode={bool(use_multimode)}")

    # Optional checkpoint load
    if args.load:
        print(f"Loading checkpoint: {args.load}")
        load_checkpoint(args.load, model=model, device=device)

    # 5) Fixed anchor pairing per mode (multi-mode only)
    fixed_anchor_pairs_by_mode = None
    n_anchor_pairs = 0
    if use_multimode:
        fixed_anchor_pairs_by_mode, n_anchor_pairs = _build_fixed_anchor_pairs_by_mode(
            candidates=anchor_candidates_arr,
            n_modes=n_modes,
            seed=int(cfg.seed),
        )

    # 6) Training loop
    print("\n--- Training ---")
    steps = int(args.steps)
    step = 0  # 1-based step index is stored as step after each update

    # optimizer
    params_wd = []
    params_no_wd = []  # no weight decay for 1D params (bias, LayerNorm)
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            params_no_wd.append(p)
        else:
            params_wd.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": params_wd, "weight_decay": cfg.weight_decay}, {"params": params_no_wd, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=cfg.betas,
    )

    # cosine decay scheduler
    total_steps = int(steps)
    warmup_steps = int(min(max(int(cfg.warmup_steps or 0), 0), total_steps))
    min_lr_factor = 0.1  # decay to 10% of max lr

    def nce_batch_frac_schedule(step_idx_1based: int, target_value: float) -> float:
        """
        Linearly decay from 1.0 to target_value between 0% and 10% of training steps,
        then stay at target_value.
        """
        tgt = float(target_value)
        if not (0.0 < tgt <= 1.0):
            raise ValueError(f"nce_batch_frac must satisfy 0 < nce_batch_frac <= 1.0. got {tgt}")
        s = int(step_idx_1based)
        t1 = int(0.10 * float(total_steps))
        if total_steps <= 0:
            return tgt
        if s <= 1:
            return 1.0
        if s >= t1:
            return tgt
        denom = float(max(t1 - 1, 1))
        frac = float(s - 1) / denom
        return 1.0 + frac * (tgt - 1.0)

    def lr_lambda(step_idx: int) -> float:
        # step_idx is scheduler step count starting at 0
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(warmup_steps, 1))
        if total_steps <= warmup_steps:
            return 1.0
        denom = max(total_steps - warmup_steps - 1, 1)
        progress = float(step_idx - warmup_steps) / float(denom)  # 0..1
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_factor + (1.0 - min_lr_factor) * cosine)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # metrics files
    os.makedirs(args.results_dir, exist_ok=True)
    train_metrics_path = os.path.join(args.results_dir, f"train.csv")
    val_metrics_path = os.path.join(args.results_dir, f"val.csv")
    config_path = os.path.join(args.results_dir, f"config.csv")
    save_config_csv(config_path, args=args, cfg=cfg)

    with (open(train_metrics_path, "w", newline="") as f_train, open(val_metrics_path, "w", newline="") as f_val):
        train_writer = csv.DictWriter(
            f_train,
            fieldnames=["step", "loss_total", "loss_task", "loss_nce", "pos_ce", "pos2_ce", "neg_ce", "score_pos", "score_neg", "pair_cos", "lr"],
        )
        if use_multimode:
            val_fieldnames = (
                ["step", "loss_total", "loss_task", "loss_nce", "pos_ce", "pos2_ce", "neg_ce", "score_pos", "score_neg", "pair_cos"]
                + ["val_best_mode", "val_best_acc", "val_vote_acc", "val_avg_acc"]
                + [f"val_acc_m{m}" for m in range(n_modes)]
            )
        else:
            val_fieldnames = ["step", "loss_total", "loss_task", "loss_nce", "pos_ce", "pos2_ce", "neg_ce", "score_pos", "score_neg", "pair_cos", "val_acc"]
        val_writer = csv.DictWriter(f_val, fieldnames=val_fieldnames)
        train_writer.writeheader()
        val_writer.writeheader()

        # interval aggregates (reset after each validation)
        sum_total = 0.0
        sum_task = 0.0
        sum_nce = 0.0
        sum_pos_ce = 0.0
        sum_pos2_ce = 0.0
        sum_neg_ce = 0.0
        sum_score_pos = 0.0
        sum_score_neg = 0.0
        sum_pair_cos = 0.0
        interval_count = 0

        # interval diagnostics (saved on validation steps)
        tuple_counts = {}
        depth_hist = {}
        transition_counts_by_mn = {}

        # Training loop
        t_interval0 = time_sync()
        train_iter = iter(train_loader)
        while step < steps:
            try:
                input_ids, labels, key_padding_mask, _, _ = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                input_ids, labels, key_padding_mask, _, _ = next(train_iter)

            cur_step = step + 1
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            key_padding_mask = key_padding_mask.to(device)
            answer_mask = labels.ne(IGNORE_INDEX)  # [B,T]

            optimizer.zero_grad()

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                if not use_multimode:
                    logits = model.forward_mode(
                        input_ids=input_ids,
                        mode_id=0,
                        key_padding_mask=key_padding_mask,
                    )
                    loss_task = task_ce_loss(
                        logits,
                        labels,
                        ignore_index=IGNORE_INDEX,
                        label_smoothing=cfg.label_smoothing,
                    )
                    loss_nce = logits.new_tensor(0.0)
                    pos_ce = 0.0
                    pos2_ce = 0.0
                    neg_ce = 0.0
                    score_pos = 0.0
                    score_neg = 0.0
                    pair_cos = 0.0
                    loss = loss_task
                else:
                    logits_by_mode, h_answer_by_mode, answer_token_mask = model.forward_multi(
                        input_ids=input_ids,
                        key_padding_mask=key_padding_mask,
                        answer_mask=answer_mask,
                    )  # logits:[M,B,T,V], h_answer:[M,L,B,Ta,D], answer_token_mask:[B,Ta]

                    loss_task = task_ce_loss(
                        logits_by_mode,
                        labels,
                        ignore_index=IGNORE_INDEX,
                        label_smoothing=cfg.label_smoothing,
                    )

                    anchor_pos = []
                    for m in range(int(n_modes)):
                        pi = (int(cur_step) + int(m)) % int(n_anchor_pairs)
                        a, b = fixed_anchor_pairs_by_mode[m][pi]
                        anchor_pos.append([int(a), int(b)])

                    stats, assignments = forced_assignment_cosine(
                        h_answer_by_mode=h_answer_by_mode,
                        answer_token_mask=answer_token_mask,
                        anchor_pos=anchor_pos,
                        exclude_first=int(cfg.nce_exclude_first),
                        exclude_last=int(cfg.nce_exclude_last),
                        fa_pos_topk=int(cfg.fa_pos_topk),
                    )
                    pair_cos = float(stats.get("pair_cos", 0.0))

                    for k, v in stats.get("partner_tuple_counts", {}).items():
                        tuple_counts[str(k)] = tuple_counts.get(str(k), 0) + int(v)
                    for k, v in stats.get("depth_hist", {}).items():
                        depth_hist[str(k)] = depth_hist.get(str(k), 0) + int(v)
                    merge_transition_counts_by_mn(transition_counts_by_mn, stats.get("transition_counts_by_mn", {}))

                    w_nce = float(cfg.lambda_nce)
                    nce_batch_frac_eff = nce_batch_frac_schedule(cur_step, float(cfg.nce_batch_frac))
                    loss_nce = logits_by_mode.new_tensor(0.0)
                    pos_ce = 0.0
                    pos2_ce = 0.0
                    neg_ce = 0.0
                    score_pos = 0.0
                    score_neg = 0.0
                    if float(w_nce) > 0.0:
                        # native CE baselines are indexed by each candidate target mode and used detached inside the loss
                        ce_native_by_mode = ce_per_sample(
                            logits_by_mode,
                            labels,
                            ignore_index=IGNORE_INDEX,
                            label_smoothing=0.0,
                        )  # [M,B]
                        loss_nce, nce_stats = swap_ce_nce_loss(
                            model=model,
                            input_ids=input_ids,
                            labels=labels,
                            key_padding_mask=key_padding_mask,
                            n_modes=n_modes,
                            anchor_pos=anchor_pos,
                            h_answer_by_mode=h_answer_by_mode,
                            answer_token_mask=answer_token_mask,
                            assignments=assignments,
                            ce_native_by_mode=ce_native_by_mode,
                            n_anchors=int(cfg.n_anchors),
                            nce_batch_frac=float(nce_batch_frac_eff),
                            nce_sources_per_step=int(cfg.nce_sources_per_step),
                            nce_n_neg_per_source=int(cfg.nce_n_neg_per_source),
                            tau=float(cfg.tau),
                            eps=float(cfg.nce_eps),
                            ignore_index=IGNORE_INDEX,
                            label_smoothing=0.0,
                            ref_tensor=logits_by_mode,
                        )
                        pos_ce = float(nce_stats.get("pos_ce", 0.0))
                        pos2_ce = float(nce_stats.get("pos2_ce", 0.0))
                        neg_ce = float(nce_stats.get("neg_ce", 0.0))
                        score_pos = float(nce_stats.get("score_pos", 0.0))
                        score_neg = float(nce_stats.get("score_neg", 0.0))

                    loss = (
                        loss_task
                        + float(w_nce) * loss_nce
                    )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            optimizer.step()
            scheduler.step()

            step = cur_step

            sum_total += float(loss.item())
            sum_task += float(loss_task.item())
            sum_nce += float(loss_nce.item())
            sum_pos_ce += float(pos_ce)
            sum_pos2_ce += float(pos2_ce)
            sum_neg_ce += float(neg_ce)
            sum_score_pos += float(score_pos)
            sum_score_neg += float(score_neg)
            sum_pair_cos += float(pair_cos)
            interval_count += 1

            train_writer.writerow(
                {
                    "step": step,
                    "loss_total": float(loss.item()),
                    "loss_task": float(loss_task.item()),
                    "loss_nce": float(loss_nce.item()),
                    "pos_ce": float(pos_ce),
                    "pos2_ce": float(pos2_ce),
                    "neg_ce": float(neg_ce),
                    "score_pos": float(score_pos),
                    "score_neg": float(score_neg),
                    "pair_cos": float(pair_cos),
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            if int(args.val_every) > 0 and (step % int(args.val_every) == 0):
                mean_total = sum_total / float(max(interval_count, 1))
                mean_task = sum_task / float(max(interval_count, 1))
                mean_nce = sum_nce / float(max(interval_count, 1))
                mean_pos_ce = sum_pos_ce / float(max(interval_count, 1))
                mean_pos2_ce = sum_pos2_ce / float(max(interval_count, 1))
                mean_neg_ce = sum_neg_ce / float(max(interval_count, 1))
                mean_score_pos = sum_score_pos / float(max(interval_count, 1))
                mean_score_neg = sum_score_neg / float(max(interval_count, 1))
                mean_pair_cos = sum_pair_cos / float(max(interval_count, 1))

                t_val0 = time_sync()
                if use_multimode:
                    acc_by_mode, best_mode_id, best_acc, vote_acc = evaluate_exact_match_all_modes(
                        model=model,
                        dataloader=val_loader,
                        tokenizer=tokenizer,
                        device=device,
                        n_modes=n_modes,
                        max_batches=None,
                        max_new_tokens=cfg.max_new_tokens,
                        use_amp=amp_enabled,
                    )
                else:
                    val_acc = evaluate_exact_match(
                        model=model,
                        dataloader=val_loader,
                        tokenizer=tokenizer,
                        device=device,
                        mode_id=0,
                        max_batches=None,
                        max_new_tokens=cfg.max_new_tokens,
                        use_amp=amp_enabled,
                    )
                t_val1 = time_sync()

                if use_multimode:
                    row = {
                        "step": step,
                        "loss_total": round(mean_total, 4),
                        "loss_task": round(mean_task, 4),
                        "loss_nce": round(mean_nce, 4),
                        "pos_ce": round(mean_pos_ce, 4),
                        "pos2_ce": round(mean_pos2_ce, 4),
                        "neg_ce": round(mean_neg_ce, 4),
                        "score_pos": round(mean_score_pos, 4),
                        "score_neg": round(mean_score_neg, 4),
                        "pair_cos": round(mean_pair_cos, 4),
                        "val_best_mode": int(best_mode_id),
                        "val_best_acc": float(best_acc),
                        "val_vote_acc": float(vote_acc),
                        "val_avg_acc": round(float(sum(acc_by_mode) / float(max(len(acc_by_mode), 1))), 4),
                    }
                    for m in range(n_modes):
                        row[f"val_acc_m{m}"] = float(acc_by_mode[m])
                    val_writer.writerow(row)
                else:
                    val_writer.writerow(
                        {
                            "step": step,
                            "loss_total": round(mean_total, 4),
                            "loss_task": round(mean_task, 4),
                            "loss_nce": round(mean_nce, 4),
                            "pos_ce": round(mean_pos_ce, 4),
                            "pos2_ce": round(mean_pos2_ce, 4),
                            "neg_ce": round(mean_neg_ce, 4),
                            "score_pos": round(mean_score_pos, 4),
                            "score_neg": round(mean_score_neg, 4),
                            "pair_cos": round(mean_pair_cos, 4),
                            "val_acc": val_acc,
                        }
                    )
                f_train.flush()
                f_val.flush()

                if use_multimode:
                    transition_counts_by_m = aggregate_transition_counts_by_m(transition_counts_by_mn)
                    save_depth_alignment_maps(
                        transition_counts_by_m,
                        depth=int(cfg.depth),
                        out_dir=args.results_dir,
                        step_idx=step,
                        log1p=True,
                    )

                    diag_path = os.path.join(args.results_dir, f"assignments_step{step:06d}.json")
                    with open(diag_path, "w") as jf:
                        json.dump(
                            {
                                "partner_tuple_counts": tuple_counts,
                                "depth_hist": depth_hist,
                                "transition_counts_by_mn": stringify_transition_counts_by_mn(transition_counts_by_mn),
                                "transition_counts_by_m": stringify_transition_counts_by_m(transition_counts_by_m),
                                "pair_cos": mean_pair_cos,
                            },
                            jf,
                            indent=2,
                            sort_keys=True,
                        )

                t_interval1 = time_sync()
                if use_multimode:
                    print(
                        f"[step={step} n_modes={n_modes}] "
                        f"loss_total={mean_total:.4f} "
                        f"(task={mean_task:.4f}, nce={mean_nce:.4f}) "
                        f"pair_cos={mean_pair_cos:.4f} "
                        f"best_mode={int(best_mode_id)} best_acc={best_acc:.4f} vote_acc={vote_acc:.4f} "
                        f"lr={optimizer.param_groups[0]['lr']:.2e} "
                        f"time_interval={t_interval1 - t_interval0:.1f}s "
                        f"time_val={t_val1 - t_val0:.1f}s "
                    )
                else:
                    print(
                        f"[step={step} n_modes={n_modes}] "
                        f"loss_total={mean_total:.4f} "
                        f"(task={mean_task:.4f}, nce={mean_nce:.4f}) "
                        f"pair_cos={mean_pair_cos:.4f} "
                        f"val_acc={val_acc:.4f} "
                        f"lr={optimizer.param_groups[0]['lr']:.2e} "
                        f"time_interval={t_interval1 - t_interval0:.1f}s "
                        f"time_val={t_val1 - t_val0:.1f}s "
                    )
                t_interval0 = t_interval1

                sum_total = 0.0
                sum_task = 0.0
                sum_nce = 0.0
                sum_pos_ce = 0.0
                sum_pos2_ce = 0.0
                sum_neg_ce = 0.0
                sum_score_pos = 0.0
                sum_score_neg = 0.0
                sum_pair_cos = 0.0
                interval_count = 0
                tuple_counts = {}
                depth_hist = {}
                transition_counts_by_mn = {}

    # Save checkpoint after training
    save_path = os.path.join(args.results_dir, "model.pt")
    save_checkpoint(save_path, model=model)


if __name__ == "__main__":
    main()
