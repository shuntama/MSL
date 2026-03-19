import torch
import torch.nn.functional as F
import math
from collections import Counter


def task_ce_loss(
    logits,
    labels,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
):
    """
    Task loss (token-level cross entropy) with optional label smoothing.

    Supports:
      - logits: [B, T, V]
      - logits: [M, B, T, V] (returns mean over modes)
    labels: [B, T] with ignore_index used for padding / non-answer tokens.
    """
    if logits.dim() == 3:
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=int(ignore_index),
            label_smoothing=float(label_smoothing),
        )
    if logits.dim() == 4:
        losses = []
        for m in range(logits.size(0)):
            lm = F.cross_entropy(
                logits[m].reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
            )
            losses.append(lm)
        return torch.stack(losses).mean()
    raise ValueError(f"unexpected logits shape: {tuple(logits.shape)}")


def ce_per_sample(
    logits,
    labels,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
):
    """
    Per-sample token CE averaged over non-ignored tokens.

    Supports:
      - logits: [B,T,V] -> returns [B]
      - logits: [M,B,T,V] -> returns [M,B]
    """
    if logits.dim() == 3:
        B, T, V = logits.shape
        tok = F.cross_entropy(
            logits.reshape(B * T, V),
            labels.reshape(B * T),
            ignore_index=int(ignore_index),
            reduction="none",
            label_smoothing=float(label_smoothing),
        ).view(B, T)
        mask = labels.ne(int(ignore_index))
        tok = tok * mask.to(dtype=tok.dtype)
        denom = mask.sum(dim=-1).clamp_min(1).to(dtype=tok.dtype)
        return tok.sum(dim=-1) / denom
    if logits.dim() == 4:
        M = int(logits.size(0))
        outs = []
        for m in range(M):
            outs.append(
                ce_per_sample(
                    logits[m],
                    labels,
                    ignore_index=int(ignore_index),
                    label_smoothing=float(label_smoothing),
                )
            )
        return torch.stack(outs, dim=0)
    raise ValueError(f"unexpected logits shape: {tuple(logits.shape)}")


def _masked_token_mean(x, token_mask):
    # x: [...,Ta], token_mask: [B,Ta] or None
    if token_mask is None:
        return x.mean(dim=-1)
    w = token_mask.to(dtype=x.dtype)
    # Broadcast the per-sample token mask across any leading mode/depth/negative axes.
    while w.dim() < x.dim():
        w = w.unsqueeze(1)
    denom = w.sum(dim=-1).clamp_min(1.0)
    return (x * w).sum(dim=-1) / denom


def _masked_token_cosine(q_tokens, k_tokens, token_mask, eps: float = 1e-8):
    q = F.normalize(q_tokens, dim=-1, eps=float(eps))
    k = F.normalize(k_tokens, dim=-1, eps=float(eps))
    cos_tok = (q * k).sum(dim=-1)
    return _masked_token_mean(cos_tok, token_mask)


def _pairwise_masked_token_cosine(q_tokens, k_tokens, token_mask, eps: float = 1e-8):
    q = F.normalize(q_tokens, dim=-1, eps=float(eps))
    k = F.normalize(k_tokens, dim=-1, eps=float(eps))
    cos_tok = torch.einsum("bmksd,bnjsd->bmknjs", q, k)
    return _masked_token_mean(cos_tok, token_mask)


def forced_assignment_cosine(
    *,
    h_answer_by_mode,   # [M, L, B, Ta, D]
    answer_token_mask,  # [B, Ta]
    anchor_pos,  # list[list[int]] length M, each length K (=2)
    exclude_first: int = 0,
    exclude_last: int = 1,
    fa_pos_topk: int = 1,
    eps: float = 1e-8,
):
    """
    Token-level cosine forced assignment (graph-free), with without-replacement across 2 anchors:
      for each (b,m): n_assign[b,m,0] != n_assign[b,m,1]

    Top-k candidate saving (for extra-positive sampling in NCE):
      - fa_pos_topk=1: do not save top-k candidates (reverts to single-positive behavior)
      - fa_pos_topk>1: save top-k candidate modes per (b,m,k), along with their best depths
        (depth = argmax_j masked-mean token cosine for that candidate mode). For k=1, the best
        mode from k=0 is excluded (without-replacement), so
        topk_modes[...,1,0] != topk_modes[...,0,0].

    Returns:
      - stats: dict (partner_tuple_counts, depth_hist, transition_counts_by_mn, pair_cos)
      - assignments: dict with n_assign/j_assign/depth_start/L_keys
    """
    device = h_answer_by_mode.device
    M, L, B, Ta, D = h_answer_by_mode.shape
    depth_start = int(exclude_first)
    depth_end = int(L) - int(exclude_last)
    L_keys = int(depth_end - depth_start)
    K = len(anchor_pos[0]) if M > 0 and len(anchor_pos) > 0 else 0
    if K <= 0 or L_keys <= 0:
        return {}, None
    if int(K) != 2:
        raise NotImplementedError("forced_assignment_cosine currently supports K=2 only")

    # ph: [B,M,L,Ta,D]
    ph = h_answer_by_mode.permute(2, 0, 1, 3, 4).contiguous()

    keys_raw = ph[:, :, depth_start:depth_end, :, :]  # [B,M,L_keys,Ta,D]
    keys = F.normalize(keys_raw.detach(), dim=-1, eps=float(eps))

    anchor_idx = torch.tensor(anchor_pos, dtype=torch.long, device=device)  # [M,K]
    q_raw = ph.gather(2, anchor_idx.view(1, M, K, 1, 1).expand(B, M, K, Ta, D))  # [B,M,K,Ta,D]
    q = F.normalize(q_raw.detach(), dim=-1, eps=float(eps))

    # sim[b,m,k,n,j] where n=mode, j in [0..L_keys-1]
    sim = _pairwise_masked_token_cosine(q, keys, answer_token_mask, eps=float(eps))
    diag = torch.eye(M, dtype=torch.bool, device=device).view(1, M, 1, M, 1)
    sim = sim.masked_fill(diag, float("-inf"))

    n_assign = torch.full((B, M, K), -1, dtype=torch.long, device=device)
    j_assign = torch.full((B, M, K), -1, dtype=torch.long, device=device)

    topk = int(fa_pos_topk)
    if topk < 1:
        raise ValueError(f"fa_pos_topk must be >= 1. got {topk}")
    if topk > int(M) - 1:
        raise ValueError(f"fa_pos_topk must be <= n_modes-1 (= {int(M) - 1}). got {topk}")
    topk_modes = None
    topk_depths = None  # absolute depths (0-indexed)
    if topk > 1:
        topk_modes = torch.empty((B, M, K, topk), dtype=torch.long, device=device)
        topk_depths = torch.empty((B, M, K, topk), dtype=torch.long, device=device)

    # Assign per mode (vectorized over batch).
    for m in range(M):
        # --- anchor 0 ---
        # global argmax over (n,j)
        sim0_full = sim[:, m, 0, :, :]  # [B,M,L_keys]
        sim0 = sim0_full.reshape(B, M * L_keys)  # [B, M*L_keys]
        idx0 = sim0.argmax(dim=-1)  # [B]
        n0 = idx0 // L_keys
        j0 = idx0 % L_keys
        n_assign[:, m, 0] = n0
        j_assign[:, m, 0] = j0

        if topk_modes is not None:
            S0 = sim0_full.max(dim=-1).values  # [B,M]
            jbest0 = sim0_full.argmax(dim=-1)  # [B,M] in [0..L_keys-1]
            cand0 = torch.topk(S0, k=topk, dim=-1).indices  # [B,topk]
            depth0 = (depth_start + jbest0.gather(1, cand0)).to(torch.long)  # [B,topk] absolute
            topk_modes[:, m, 0, :] = cand0
            topk_depths[:, m, 0, :] = depth0

        # --- anchor 1 ---
        # argmax over (n,j) with n != n0 (without-replacement across anchors)
        sim1_full = sim[:, m, 1, :, :].clone()  # [B,M,L_keys]
        ar = torch.arange(M, device=device).view(1, M, 1)
        mask_n0 = ar.eq(n0.view(B, 1, 1))
        sim1_full = sim1_full.masked_fill(mask_n0, float("-inf"))
        sim1_flat = sim1_full.reshape(B, M * L_keys)
        idx1 = sim1_flat.argmax(dim=-1)
        n1 = idx1 // L_keys
        j1 = idx1 % L_keys
        n_assign[:, m, 1] = n1
        j_assign[:, m, 1] = j1

        if topk_modes is not None:
            S1 = sim1_full.max(dim=-1).values  # [B,M]
            jbest1 = sim1_full.argmax(dim=-1)  # [B,M]
            cand1 = torch.topk(S1, k=topk, dim=-1).indices
            depth1 = (depth_start + jbest1.gather(1, cand1)).to(torch.long)
            topk_modes[:, m, 1, :] = cand1
            topk_depths[:, m, 1, :] = depth1

    # Pair cosine similarity for chosen pairs.
    keys_flat = keys.reshape(B, M * L_keys, Ta, D)  # [B,M*L_keys,Ta,D]
    idx_flat = (n_assign * L_keys + j_assign).reshape(B, M * K)  # [B,M*K]
    key_sel = keys_flat.gather(1, idx_flat.view(B, M * K, 1, 1).expand(B, M * K, Ta, D))  # [B,M*K,Ta,D]
    q_flat = q.reshape(B, M * K, Ta, D)  # [B,M*K,Ta,D]
    pair_cos = _masked_token_cosine(q_flat, key_sel, answer_token_mask, eps=float(eps)).mean()

    # Diagnostics.
    depth_hist = {}
    transition_counts_by_mn = {}
    tuple_counts = {}
    for m in range(M):
        partners = n_assign[:, m, :].detach().cpu().tolist()
        for tup in partners:
            t = tuple(int(x) for x in tup)
            tuple_counts[t] = tuple_counts.get(t, 0) + 1

        for k in range(K):
            pos_mk = int(anchor_pos[m][k])
            n_k = n_assign[:, m, k]
            js_abs_1 = (depth_start + j_assign[:, m, k] + 1).detach().cpu().tolist()
            for jj in js_abs_1:
                depth_hist[int(jj)] = depth_hist.get(int(jj), 0) + 1

            ns = n_k.detach().cpu().tolist()
            js2 = js_abs_1
            cnt_nj = Counter((int(nv), int(jv)) for nv, jv in zip(ns, js2))
            for (nv, jv), c in cnt_nj.items():
                key = (int(m), int(nv))
                by_i = transition_counts_by_mn.get(key)
                if by_i is None:
                    by_i = {}
                    transition_counts_by_mn[key] = by_i
                i_key = int(pos_mk) + 1
                by_j = by_i.get(i_key)
                if by_j is None:
                    by_j = {}
                    by_i[i_key] = by_j
                by_j[int(jv)] = by_j.get(int(jv), 0) + int(c)

    stats = {
        "partner_tuple_counts": tuple_counts,
        "depth_hist": depth_hist,
        "transition_counts_by_mn": transition_counts_by_mn,
        "pair_cos": float(pair_cos.detach().cpu().item()),
    }
    assignments = {
        "n_assign": n_assign.detach(),
        "j_assign": j_assign.detach(),
        "depth_start": int(depth_start),
        "L_keys": int(L_keys),
    }
    if topk_modes is not None and topk_depths is not None:
        assignments["topk_modes"] = topk_modes.detach()
        assignments["topk_depths"] = topk_depths.detach()
    return stats, assignments


def _masked_rms_per_sample(h, key_padding_mask, eps: float = 1e-8):
    # h: [B,T,D], key_padding_mask: [B,T] True=pad
    keep = (~key_padding_mask).to(dtype=h.dtype)  # [B,T]
    denom_tok = keep.sum(dim=1).clamp_min(1.0)  # [B]
    denom = denom_tok * float(h.size(-1))  # [B]
    ss = (h.pow(2) * keep.unsqueeze(-1)).sum(dim=(1, 2))  # [B]
    return torch.sqrt(ss / denom + float(eps))  # [B]


def _swap_ce_to_targets(
    *,
    model,
    input_ids,
    labels,
    key_padding_mask,
    h_src,                 # [B,T,D] (graph-free)
    tgt_modes,             # [B]
    tgt_depths,            # [B] absolute depth indices (0-indexed)
    ignore_index: int,
    label_smoothing: float,
    ref_tensor,
):
    """
    Compute CE_swap per sample for specified (tgt_mode, tgt_depth) pairs.
    Returns: ce_swap [B]
    """
    B = int(input_ids.size(0))
    ce_out = ref_tensor.new_empty((B,), dtype=torch.float32, device=input_ids.device)

    pairs = torch.stack([tgt_modes.to(torch.long), tgt_depths.to(torch.long)], dim=1)  # [B,2]
    uniq, inv = torch.unique(pairs, dim=0, return_inverse=True)
    for gi in range(int(uniq.size(0))):
        mask = inv.eq(gi)
        if not bool(mask.any()):
            continue
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        n_g = int(idxs.numel())
        if n_g <= 0:
            continue

        h_g = h_src.index_select(0, idxs).detach()
        y_g = labels.index_select(0, idxs)
        kpm_g = key_padding_mask.index_select(0, idxs)
        tm = int(uniq[gi, 0].item())
        td = int(uniq[gi, 1].item())

        h_tgt = model.hidden_at_depth(
            input_ids.index_select(0, idxs),
            mode_id=tm,
            depth_idx=td,
            key_padding_mask=kpm_g,
        )  # graph-free

        rms_src = _masked_rms_per_sample(h_g, kpm_g)
        rms_tgt = _masked_rms_per_sample(h_tgt.detach(), kpm_g)
        scale = (rms_tgt / (rms_src + 1e-8)).view(n_g, 1, 1)
        h_g = h_g * scale

        logits_swap = model.forward_from_hidden(
            h_g,
            mode_id=tm,
            start_depth_idx=td + 1,
            key_padding_mask=kpm_g,
        )
        ce_g = ce_per_sample(
            logits_swap,
            y_g,
            ignore_index=int(ignore_index),
            label_smoothing=float(label_smoothing),
        ).to(dtype=torch.float32)
        ce_out.index_copy_(0, idxs, ce_g)
    return ce_out


def swap_ce_nce_loss(
    *,
    model,
    input_ids,
    labels,
    key_padding_mask,
    n_modes: int,
    anchor_pos,
    h_answer_by_mode,      # [M,L,B,Ta,D] packed answer-token hidden states (for cosine term)
    answer_token_mask,     # [B,Ta]
    assignments: dict,
    ce_native_by_mode,     # [M,B]
    n_anchors: int,
    nce_batch_frac: float,
    nce_sources_per_step: int,
    nce_n_neg_per_source: int,
    tau: float,
    eps: float,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    ref_tensor=None,
):
    """
    Contracted-denominator NCE with a swap-CE score plus a cosine term.

    For each candidate target (mode, depth), define:

      s_raw = log(CE_native.detach + eps) - log(CE_swap + eps)
      s     = clamp(s_raw, max=0)                     # s <= 0
      w     = (-s).detach * exp(s.detach)             # gate (detached); 0 <= w <= 1/e and w <= |s|

    Scores:

      score_pos = s + w * cos(q_src, k_tgt)
      score_neg = s_used + w_used * ReLU(cos(q_src, k_tgt))

    Here cos averages cosine similarities over answer-token positions in the
    packed answer-token hidden states (mean answer token cosine). q_src is detached (source-fixed); k_tgt follows the current
    gradient policy for pos / pos2 / neg.

    Extra positive (optional):
      - If assignments include topk_modes/topk_depths with topk>=2, sample one alternative from
        the top-k list after excluding all contracted-denominator partner modes N_m = n_assign[m_src,:].
        (Some samples may have no remaining candidate; those fall back to single-positive.)
      - For this extra positive, q_src remains detached (source-fixed) while k_tgt keeps gradients.
      - When pos2 exists, the NCE numerator uses a soft-min aggregation over (pos1, pos2)
        so the weaker positive continues to receive gradient.

    Confusing negatives:
      - First evaluate negatives graph-free to detect confusion: s_neg > s_pos - tau.
      - Only confusing negatives recompute CE_swap with gradients.
      - Apply a hinge so pushing below the boundary does not help:
          s_used = max(s_neg, s_pos.detach - tau)
        and compute w_used from s_used.
    """
    if ref_tensor is None:
        ref_tensor = input_ids

    n_assign = assignments["n_assign"]  # [B,M,K]
    j_assign = assignments["j_assign"]  # [B,M,K]
    depth_start = int(assignments["depth_start"])
    L_keys = int(assignments["L_keys"])
    topk_modes_all = assignments.get("topk_modes", None)    # [B,M,K,topk] or None
    topk_depths_all = assignments.get("topk_depths", None)  # [B,M,K,topk] or None

    Bcur = int(input_ids.size(0))
    n_sub = int(max(1, int(float(nce_batch_frac) * float(Bcur))))
    device = input_ids.device
    perm = torch.randperm(Bcur, device=device)[:n_sub]

    input_sub = input_ids.index_select(0, perm)
    labels_sub = labels.index_select(0, perm)
    kpm_sub = key_padding_mask.index_select(0, perm)

    n_modes = int(n_modes)
    n_anchors = int(n_anchors)
    n_sources = int(max(1, int(nce_sources_per_step)))
    n_neg = int(max(1, int(nce_n_neg_per_source)))
    tau = float(tau)
    eps = float(eps)
    # Baseline CE is detached (per mode, per sample) to prevent score hacking.
    ce_native_sub = ce_native_by_mode.index_select(1, perm).detach()  # [M,n_sub]

    # Packed answer-token hidden states for the cosine term, restricted to the NCE sub-batch.
    # h_answer_sub: [M,L,n_sub,Ta,D]
    h_answer_sub = h_answer_by_mode.index_select(2, perm)
    answer_token_mask_sub = answer_token_mask.index_select(0, perm)
    Mh, Lh, _Bs, Ta, Dh = h_answer_sub.shape
    if int(Mh) != int(n_modes):
        raise ValueError(f"h_answer_by_mode first dim mismatch: got {int(Mh)} expected {int(n_modes)}")
    # h_answer_flat[b, m*L + d] -> [Ta,D]
    h_answer_flat = h_answer_sub.permute(2, 0, 1, 3, 4).contiguous().view(
        n_sub,
        int(n_modes) * int(Lh),
        int(Ta),
        int(Dh),
    )  # [n_sub,M*L,Ta,D]

    # Sample (source mode, anchor index) queries without replacement within this step.
    mk_count = int(n_modes) * int(n_anchors)
    if n_sources > mk_count:
        raise ValueError(f"nce_sources_per_step ({n_sources}) exceeds n_modes*n_anchors ({mk_count})")
    mk_all = torch.cartesian_prod(
        torch.arange(n_modes, device=device, dtype=torch.long),
        torch.arange(n_anchors, device=device, dtype=torch.long),
    )  # [n_modes*n_anchors, 2]
    mk_perm = mk_all[torch.randperm(int(mk_all.size(0)), device=device)]
    mk_sel = mk_perm[:n_sources]  # [n_sources, 2]

    total = ref_tensor.new_tensor(0.0)
    sum_score_pos = ref_tensor.new_tensor(0.0)
    sum_score_neg = ref_tensor.new_tensor(0.0)
    sum_pos_ce = ref_tensor.new_tensor(0.0)
    sum_pos2_ce = ref_tensor.new_tensor(0.0)
    sum_neg_ce = ref_tensor.new_tensor(0.0)
    cnt_pos = 0
    cnt_neg = 0
    cnt_pos2 = 0
    for si in range(n_sources):
        m_src = int(mk_sel[si, 0].item())
        k_idx = int(mk_sel[si, 1].item())
        src_depth = int(anchor_pos[m_src][k_idx])

        # source hidden at depth (graph-free; directional)
        h_src = model.hidden_at_depth(input_sub, mode_id=m_src, depth_idx=src_depth, key_padding_mask=kpm_sub)

        pos_modes = n_assign.index_select(0, perm)[:, m_src, k_idx]  # [n_sub]
        pos_depths = (depth_start + j_assign.index_select(0, perm)[:, m_src, k_idx]).to(torch.long)  # [n_sub]

        ce_pos = _swap_ce_to_targets(
            model=model,
            input_ids=input_sub,
            labels=labels_sub,
            key_padding_mask=kpm_sub,
            h_src=h_src,
            tgt_modes=pos_modes,
            tgt_depths=pos_depths,
            ignore_index=int(ignore_index),
            label_smoothing=float(label_smoothing),
            ref_tensor=ref_tensor,
        )  # [n_sub]
        sum_pos_ce = sum_pos_ce + ce_pos.mean().detach()

        # Target-mode baseline (detached): base_pos[b] = CE_native[target_mode_pos[b], b]
        base_pos = ce_native_sub.gather(0, pos_modes.view(1, n_sub)).squeeze(0).to(dtype=torch.float32)  # [n_sub]
        s_raw_pos = torch.log(base_pos + eps) - torch.log(ce_pos + eps)  # [n_sub]
        s_pos = torch.clamp(s_raw_pos, max=0.0)  # s_pos <= 0
        w_pos = (-s_pos).detach() * torch.exp(s_pos.detach())  # w(s) = (-s)*exp(s) for s<=0; bounded in [0, 1/e] and also <= |s|
        # Token-level cosine term: q is source-fixed (detach), k is target-trained.
        q_src = h_answer_sub[int(m_src), int(src_depth), :, :, :].detach().to(dtype=torch.float32)  # [n_sub,Ta,D]
        pos_idx_flat = (pos_modes.to(torch.long) * int(Lh) + pos_depths.to(torch.long)).view(n_sub, 1, 1, 1)
        k_pos = h_answer_flat.gather(1, pos_idx_flat.expand(n_sub, 1, int(Ta), int(Dh))).squeeze(1).to(dtype=torch.float32)  # [n_sub,Ta,D]
        cos_pos = _masked_token_cosine(q_src, k_pos, answer_token_mask_sub, eps=1e-8)  # [n_sub]
        score_pos = s_pos + w_pos * cos_pos
        pos_logit = score_pos / tau
        sum_score_pos = sum_score_pos + score_pos.mean().detach()
        cnt_pos += 1

        # Extra positive: sample one alternative from stored top-k candidates, excluding
        # all partner modes in the contracted denominator set N_m = n_assign[:, m_src, :].
        pos2_logit = None
        if topk_modes_all is not None and topk_depths_all is not None:
            topk_modes_sub = topk_modes_all.index_select(0, perm)[:, m_src, k_idx, :]    # [n_sub,topk]
            topk_depths_sub = topk_depths_all.index_select(0, perm)[:, m_src, k_idx, :]  # [n_sub,topk] absolute
            topk_size = int(topk_modes_sub.size(1))
            if topk_size >= 2:
                # Partner modes for this source mode (per sample): [n_sub,K]
                N_m_pos = n_assign.index_select(0, perm)[:, m_src, :]
                # Allowed indices among top-k: exclude any mode in N_m_pos (including the best pos mode).
                is_partner = topk_modes_sub.unsqueeze(-1).eq(N_m_pos.unsqueeze(1)).any(dim=-1)  # [n_sub,topk]
                allowed = (~is_partner).to(dtype=torch.float32)  # [n_sub,topk]
                has_any = allowed.sum(dim=1).gt(0)
                if bool(has_any.any()):
                    has_idx = torch.nonzero(has_any, as_tuple=False).squeeze(1)  # [n_has]
                    # Sample one allowed index per row (without replacement is implicit since we pick one).
                    sampled = torch.multinomial(allowed[has_any], num_samples=1, replacement=False).squeeze(1)  # [n_has]
                    pos2_modes = topk_modes_sub[has_any].gather(1, sampled.view(-1, 1)).squeeze(1)   # [n_has]
                    pos2_depths = topk_depths_sub[has_any].gather(1, sampled.view(-1, 1)).squeeze(1) # [n_has]

                    # Compute CE/scores only for rows where an extra positive exists.
                    ce_pos2 = _swap_ce_to_targets(
                        model=model,
                        input_ids=input_sub.index_select(0, has_idx),
                        labels=labels_sub.index_select(0, has_idx),
                        key_padding_mask=kpm_sub.index_select(0, has_idx),
                        h_src=h_src.index_select(0, has_idx),
                        tgt_modes=pos2_modes,
                        tgt_depths=pos2_depths,
                        ignore_index=int(ignore_index),
                        label_smoothing=float(label_smoothing),
                        ref_tensor=ref_tensor,
                    )  # [n_has]
                    sum_pos2_ce = sum_pos2_ce + ce_pos2.mean().detach()
                    cnt_pos2 += 1

                    ce_native_sub2 = ce_native_sub[:, has_any]  # [M,n_has]
                    n_has = int(pos2_modes.size(0))
                    base_pos2 = ce_native_sub2.gather(0, pos2_modes.view(1, n_has)).squeeze(0).to(dtype=torch.float32)  # [n_has]
                    s_raw_pos2 = torch.log(base_pos2 + eps) - torch.log(ce_pos2 + eps)  # [n_has]
                    s_pos2 = torch.clamp(s_raw_pos2, max=0.0)  # s_pos2 <= 0
                    w_pos2 = (-s_pos2).detach() * torch.exp(s_pos2.detach())
                    # Extra pos cosine: source-fixed, target-trained.
                    q_src2 = q_src.index_select(0, has_idx)
                    h_answer_flat2 = h_answer_flat.index_select(0, has_idx)
                    answer_token_mask_sub2 = answer_token_mask_sub.index_select(0, has_idx)
                    pos2_idx_flat = (pos2_modes.to(torch.long) * int(Lh) + pos2_depths.to(torch.long)).view(n_has, 1, 1, 1)
                    k_pos2 = h_answer_flat2.gather(1, pos2_idx_flat.expand(n_has, 1, int(Ta), int(Dh))).squeeze(1).to(dtype=torch.float32)
                    cos_pos2 = _masked_token_cosine(q_src2, k_pos2, answer_token_mask_sub2, eps=1e-8)  # [n_has]
                    score_pos2 = s_pos2 + w_pos2 * cos_pos2
                    pos2_logit_full = pos_logit.new_full((n_sub,), float("-inf"))
                    pos2_logit_full.index_copy_(0, has_idx, score_pos2 / tau)
                    pos2_logit = pos2_logit_full

        # Contracted denominator modes (two partner modes for the source mode, per sample)
        N_m = n_assign.index_select(0, perm)[:, m_src, :]  # [n_sub,K]
        Kc = int(N_m.size(1))
        # Sample negative pairs WITHOUT replacement over (mode, depth) positions.
        # Mode can repeat across negatives as long as depth differs, i.e., no duplicate (mode, depth).
        if int(L_keys) <= 0:
            raise ValueError("L_keys must be > 0")
        all_depths = (depth_start + torch.arange(int(L_keys), device=device, dtype=torch.long))  # [L_keys]
        pair_modes = N_m.unsqueeze(-1).expand(n_sub, Kc, int(L_keys)).reshape(n_sub, Kc * int(L_keys))  # [n_sub,Kc*L_keys]
        pair_depths = all_depths.view(1, 1, int(L_keys)).expand(n_sub, Kc, int(L_keys)).reshape(n_sub, Kc * int(L_keys))  # [n_sub,Kc*L_keys]

        # Exclude the positive pair from negatives.
        mask_pos = pair_modes.eq(pos_modes.view(-1, 1)) & pair_depths.eq(pos_depths.view(-1, 1))
        n_pairs = int(pair_modes.size(1))
        avail = n_pairs - mask_pos.sum(dim=1)
        if bool((avail < int(n_neg)).any()):
            raise ValueError(f"nce_n_neg_per_source ({n_neg}) exceeds available unique (mode, depth) negatives in contracted denominator")

        scores = torch.rand((n_sub, n_pairs), device=device)
        scores = scores.masked_fill(mask_pos, -1.0)
        sel_idx = torch.topk(scores, k=int(n_neg), dim=1).indices  # [n_sub,n_neg]
        neg_modes = pair_modes.gather(1, sel_idx)    # [n_sub,n_neg]
        neg_depths = pair_depths.gather(1, sel_idx)  # [n_sub,n_neg]

        flat_idx = torch.arange(n_sub, device=device).repeat_interleave(n_neg)  # [n_sub*n_neg]
        neg_modes_flat = neg_modes.reshape(-1)
        neg_depths_flat = neg_depths.reshape(-1)

        input_flat = input_sub.index_select(0, flat_idx)
        labels_flat = labels_sub.index_select(0, flat_idx)
        kpm_flat = kpm_sub.index_select(0, flat_idx)
        h_src_flat = h_src.index_select(0, flat_idx)

        with torch.no_grad():
            ce_neg_flat = _swap_ce_to_targets(
                model=model,
                input_ids=input_flat,
                labels=labels_flat,
                key_padding_mask=kpm_flat,
                h_src=h_src_flat,
                tgt_modes=neg_modes_flat,
                tgt_depths=neg_depths_flat,
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
                ref_tensor=ref_tensor,
            )
        ce_neg = ce_neg_flat.view(n_sub, n_neg)  # [n_sub,n_neg]
        # Target-mode baseline (detached): base_neg[b,i] = CE_native[neg_mode[b,i], b]
        base_neg = (
            ce_native_sub.unsqueeze(-1)
            .expand(int(ce_native_sub.size(0)), n_sub, n_neg)
            .gather(0, neg_modes.unsqueeze(0))
            .squeeze(0)
            .to(dtype=torch.float32)
        )  # [n_sub,n_neg]

        # Neg: allow swap-CE gradients only for "confusing" negatives, defined by:
        #   s_neg > s_pos - tau
        # Confusion detection uses a graph-free (no_grad) estimate.
        s_raw_neg_const = (torch.log(base_neg + eps) - torch.log(ce_neg + eps)).detach()  # [n_sub,n_neg]
        s_neg_const = torch.clamp(s_raw_neg_const, max=0.0)  # <= 0
        conf = s_neg_const > (s_pos.detach().view(n_sub, 1) - float(tau))  # [n_sub,n_neg] boolean

        # Recompute CE_swap with gradients ONLY for confusing negatives and scatter-update.
        ce_neg_const_flat = ce_neg.reshape(-1)  # [n_sub*n_neg] constant
        if bool(conf.any()):
            conf_idx = torch.nonzero(conf.reshape(-1), as_tuple=False).squeeze(1)  # [Nc]
            # select confusing instances from the already-built flat tensors
            input_conf = input_flat.index_select(0, conf_idx)
            labels_conf = labels_flat.index_select(0, conf_idx)
            kpm_conf = kpm_flat.index_select(0, conf_idx)
            h_src_conf = h_src_flat.index_select(0, conf_idx)
            tgt_modes_conf = neg_modes_flat.index_select(0, conf_idx)
            tgt_depths_conf = neg_depths_flat.index_select(0, conf_idx)

            ce_neg_conf = _swap_ce_to_targets(
                model=model,
                input_ids=input_conf,
                labels=labels_conf,
                key_padding_mask=kpm_conf,
                h_src=h_src_conf,
                tgt_modes=tgt_modes_conf,
                tgt_depths=tgt_depths_conf,
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
                ref_tensor=ref_tensor,
            )  # [Nc] (grad-enabled)

            ce_base = ce_neg_const_flat.index_select(0, conf_idx)  # [Nc] constant
            delta = ce_neg_conf - ce_base
            update = torch.zeros_like(ce_neg_const_flat)
            update.index_add_(0, conf_idx, delta)
            ce_neg_all_flat = ce_neg_const_flat + update
        else:
            ce_neg_all_flat = ce_neg_const_flat

        ce_neg_all = ce_neg_all_flat.view(n_sub, n_neg)  # [n_sub,n_neg]
        sum_neg_ce = sum_neg_ce + ce_neg_all.mean().detach()
        s_raw_neg = torch.log(base_neg + eps) - torch.log(ce_neg_all + eps)  # grad only for confusing negs
        s_neg = torch.clamp(s_raw_neg, max=0.0)  # s_neg <= 0
        # Hinge so pushing s_neg below the boundary does not help: s_used = max(s_neg, s_pos - tau)
        boundary = (s_pos.detach().view(n_sub, 1) - float(tau))  # [n_sub,1]
        s_used = torch.maximum(s_neg, boundary)                  # [n_sub,n_neg]
        w_neg = (-s_used).detach() * torch.exp(s_used.detach())
        neg_idx_flat = (neg_modes.to(torch.long) * int(Lh) + neg_depths.to(torch.long)).view(n_sub, n_neg, 1, 1)
        k_neg = h_answer_flat.gather(1, neg_idx_flat.expand(n_sub, n_neg, int(Ta), int(Dh))).to(dtype=torch.float32)  # [n_sub,n_neg,Ta,D]
        q_rep = q_src.view(n_sub, 1, int(Ta), int(Dh)).expand(n_sub, n_neg, int(Ta), int(Dh))  # q_src is detached
        cos_neg = _masked_token_cosine(q_rep, k_neg, answer_token_mask_sub, eps=1e-8)  # [n_sub,n_neg]
        cos_neg_relu = cos_neg.clamp_min(0.0)
        score_neg = s_used + w_neg * cos_neg_relu
        neg_logits = score_neg / tau
        sum_score_neg = sum_score_neg + score_neg.mean().detach()
        cnt_neg += 1

        den_neg = torch.logsumexp(neg_logits, dim=-1)
        if pos2_logit is None:
            pos_num = pos_logit
        else:
            # Numerator uses a soft-min over positives so the weaker positive still trains.
            # (If pos2 is missing for some samples, it is -inf and we fall back to pos1.)
            pos1g = pos_logit
            pos2g = pos2_logit
            pos2_exists = torch.isfinite(pos2_logit)  # [n_sub]
            pos_num = pos1g
            if bool(pos2_exists.any()):
                idx = torch.nonzero(pos2_exists, as_tuple=False).squeeze(1)
                a = pos1g.index_select(0, idx)
                b = pos2g.index_select(0, idx)
                # LogSumExp soft-min with beta=1: softmin(a,b) = -logsumexp(-a, -b)
                softmin = -torch.logsumexp(torch.stack([-a, -b], dim=-1), dim=-1)  # [n]
                pos_num = pos1g.clone()
                pos_num.index_copy_(0, idx, softmin)

        # Decoupled NCE: do not include positives in the denominator.
        den = den_neg
        loss = den - pos_num
        total = total + loss.mean()

    loss_nce = total / float(n_sources)
    stats = {
        "score_pos": float((sum_score_pos / float(max(cnt_pos, 1))).detach().cpu().item()),
        "score_neg": float((sum_score_neg / float(max(cnt_neg, 1))).detach().cpu().item()),
        "pos_ce": float((sum_pos_ce / float(max(cnt_pos, 1))).detach().cpu().item()),
        "pos2_ce": float((sum_pos2_ce / float(max(cnt_pos2, 1))).detach().cpu().item()) if cnt_pos2 > 0 else 0.0,
        "neg_ce": float((sum_neg_ce / float(max(cnt_neg, 1))).detach().cpu().item()),
    }
    return loss_nce, stats
