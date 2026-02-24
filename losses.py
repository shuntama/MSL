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


def forced_assignment_cosine(
    *,
    z_by_mode,   # [M, L, B, D]
    anchor_pos,  # list[list[int]] length M, each length K (=2)
    exclude_first: int = 0,
    exclude_last: int = 1,
    eps: float = 1e-8,
):
    """
    Cosine-similarity forced assignment (graph-free), with without-replacement across 2 anchors:
      for each (b,m): n_assign[b,m,0] != n_assign[b,m,1]

    Returns:
      - stats: dict (partner_tuple_counts, depth_hist, transition_counts_by_mn, pair_cos)
      - assignments: dict with n_assign/j_assign/depth_start/L_keys
    """
    device = z_by_mode.device
    M, L, B, _D = z_by_mode.shape
    depth_start = int(exclude_first)
    depth_end = int(L) - int(exclude_last)
    L_keys = int(depth_end - depth_start)
    K = len(anchor_pos[0]) if M > 0 and len(anchor_pos) > 0 else 0
    if K <= 0 or L_keys <= 0:
        return {}, None
    if int(K) != 2:
        raise NotImplementedError("forced_assignment_cosine currently supports K=2 only")

    # pz: [B,M,L,D]
    pz = z_by_mode.permute(2, 0, 1, 3).contiguous()

    keys_raw = pz[:, :, depth_start:depth_end, :]  # [B,M,L_keys,D]
    keys = F.normalize(keys_raw.detach(), dim=-1, eps=float(eps))

    anchor_idx = torch.tensor(anchor_pos, dtype=torch.long, device=device)  # [M,K]
    D = int(pz.size(-1))
    q_raw = pz.gather(2, anchor_idx.view(1, M, K, 1).expand(B, M, K, D))  # [B,M,K,D]
    q = F.normalize(q_raw.detach(), dim=-1, eps=float(eps))

    # sim[b,m,k,n,j] where n=mode, j in [0..L_keys-1]
    sim = torch.einsum("bmkd,bnjd->bmknj", q, keys)  # cosine similarity
    diag = torch.eye(M, dtype=torch.bool, device=device).view(1, M, 1, M, 1)
    sim = sim.masked_fill(diag, float("-inf"))

    n_assign = torch.full((B, M, K), -1, dtype=torch.long, device=device)
    j_assign = torch.full((B, M, K), -1, dtype=torch.long, device=device)

    # Assign per mode (vectorized over batch).
    for m in range(M):
        # anchor 0: global argmax over (n,j)
        sim0 = sim[:, m, 0, :, :].reshape(B, M * L_keys)  # [B, M*L_keys]
        idx0 = sim0.argmax(dim=-1)  # [B]
        n0 = idx0 // L_keys
        j0 = idx0 % L_keys
        n_assign[:, m, 0] = n0
        j_assign[:, m, 0] = j0

        # anchor 1: argmax over (n,j) with n != n0 (without-replacement across anchors)
        sim1 = sim[:, m, 1, :, :].clone()  # [B,M,L_keys]
        ar = torch.arange(M, device=device).view(1, M, 1)
        mask_n0 = ar.eq(n0.view(B, 1, 1))
        sim1 = sim1.masked_fill(mask_n0, float("-inf"))
        sim1_flat = sim1.reshape(B, M * L_keys)
        idx1 = sim1_flat.argmax(dim=-1)
        n1 = idx1 // L_keys
        j1 = idx1 % L_keys
        n_assign[:, m, 1] = n1
        j_assign[:, m, 1] = j1

    # Pair cosine similarity for chosen pairs.
    keys_flat = keys.reshape(B, M * L_keys, D)  # [B,M*L_keys,D]
    idx_flat = (n_assign * L_keys + j_assign).reshape(B, M * K)  # [B,M*K]
    key_sel = keys_flat.gather(1, idx_flat.unsqueeze(-1).expand(B, M * K, D))  # [B,M*K,D]
    q_flat = q.reshape(B, M * K, D)  # [B,M*K,D]
    pair_cos = (q_flat * key_sel).sum(dim=-1).mean()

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
        "pair_cos_mean": float(pair_cos.detach().cpu().item()),
    }
    assignments = {
        "n_assign": n_assign.detach(),
        "j_assign": j_assign.detach(),
        "depth_start": int(depth_start),
        "L_keys": int(L_keys),
    }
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
    z_by_mode,            # [M,L,B,D] pooled representations (for cosine term)
    assignments: dict,
    ce_native_by_mode,     # [M,B]
    n_anchors: int,
    nce_batch_frac: float,
    nce_sources_per_step: int,
    nce_mc_neg: int,
    tau: float,
    eps: float,
    pos_gain: float,
    pos_denom_weight: float,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    ref_tensor=None,
):
    """
    Contracted-denominator NCE where the score is defined by swap functionality (+ cosine term):
      CE_swap  : CE after swapping a source anchor hidden into a target stream and decoding
      CE_native: native CE of the candidate target mode (teacher-forced), used as a detached baseline

      s = -log((CE_swap+eps)/(CE_native.detach()+eps))
        =  log(CE_native.detach()+eps) - log(CE_swap+eps)

      score = s + |s.detach()| * cos(q_src, k_tgt)

    In this implementation, CE_native is conditioned on the candidate mode:
      - for pos, CE_native uses the paired target mode
      - for neg, CE_native uses the sampled negative's mode

    Cosine term:
      - q_src: pooled z at (m_src, anchor_depth), detached (source-fixed)
      - k_tgt: pooled z at (mode, depth) candidate; for pos it keeps grad (target-trained)
      - for neg, cosine is evaluated under no_grad to keep neg scores constant

    Negatives are Monte-Carlo approximations (nce_mc_neg) sampled from the contracted
    denominator set and evaluated under no_grad (constant scores/logits).
    """
    if ref_tensor is None:
        ref_tensor = input_ids

    n_assign = assignments["n_assign"]  # [B,M,K]
    j_assign = assignments["j_assign"]  # [B,M,K]
    depth_start = int(assignments["depth_start"])
    L_keys = int(assignments["L_keys"])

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
    n_neg = int(max(1, int(nce_mc_neg)))
    tau = float(tau)
    eps = float(eps)
    pos_gain = float(pos_gain)
    pos_denom_weight = float(pos_denom_weight)

    # Baseline CE is detached (per mode, per sample) to prevent score hacking.
    ce_native_sub = ce_native_by_mode.index_select(1, perm).detach()  # [M,n_sub]

    # Pooled representations for cosine term, restricted to the NCE sub-batch.
    # z_sub: [M,L,n_sub,D]
    z_sub = z_by_mode.index_select(2, perm)
    Mz, Lz, _Bs, Dz = z_sub.shape
    if int(Mz) != int(n_modes):
        raise ValueError(f"z_by_mode first dim mismatch: got {int(Mz)} expected {int(n_modes)}")
    # z_flat[b, m*L + d] -> [D]
    z_flat = z_sub.permute(2, 0, 1, 3).contiguous().view(n_sub, int(n_modes) * int(Lz), int(Dz))  # [n_sub,M*L,D]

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
    cnt_pos = 0
    cnt_neg = 0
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
        sum_pos_ce = sum_pos_ce + ce_pos.mean()

        # Target-mode baseline (detached): base_pos[b] = CE_native[target_mode_pos[b], b]
        base_pos = ce_native_sub.gather(0, pos_modes.view(1, n_sub)).squeeze(0).to(dtype=torch.float32)  # [n_sub]
        score_pos = torch.log(base_pos + eps) - torch.log(ce_pos + eps)  # [n_sub]
        # Cosine term: q is source-fixed (detach), k is target-trained.
        q_src = z_sub[int(m_src), int(src_depth), :, :].detach().to(dtype=torch.float32)  # [n_sub,D]
        pos_idx_flat = (pos_modes.to(torch.long) * int(Lz) + pos_depths.to(torch.long)).view(n_sub, 1, 1)
        k_pos = z_flat.gather(1, pos_idx_flat.expand(n_sub, 1, int(Dz))).squeeze(1).to(dtype=torch.float32)  # [n_sub,D]
        cos_pos = F.cosine_similarity(q_src, k_pos, dim=-1, eps=1e-8)  # [n_sub]
        score_pos = score_pos + score_pos.detach().abs() * cos_pos
        pos_logit = score_pos / tau
        sum_score_pos = sum_score_pos + score_pos.mean()
        cnt_pos += 1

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
            raise ValueError(f"nce_mc_neg ({n_neg}) exceeds available unique (mode, depth) negatives in contracted denominator")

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
        score_neg = torch.log(base_neg + eps) - torch.log(ce_neg + eps)
        # Cosine term for negatives is treated as constant (no_grad) to match "neg score no_grad".
        with torch.no_grad():
            neg_idx_flat = (neg_modes.to(torch.long) * int(Lz) + neg_depths.to(torch.long)).view(n_sub, n_neg, 1)
            k_neg = z_flat.gather(1, neg_idx_flat.expand(n_sub, n_neg, int(Dz))).to(dtype=torch.float32)  # [n_sub,n_neg,D]
            q_rep = q_src.view(n_sub, 1, int(Dz)).expand(n_sub, n_neg, int(Dz))
            cos_neg = F.cosine_similarity(q_rep, k_neg, dim=-1, eps=1e-8)  # [n_sub,n_neg]
        score_neg = score_neg + score_neg.detach().abs() * cos_neg
        neg_logits = score_neg / tau
        sum_score_neg = sum_score_neg + score_neg.mean()
        cnt_neg += 1

        den_neg = torch.logsumexp(neg_logits, dim=-1)
        if pos_denom_weight <= 0.0:
            den = den_neg
        else:
            den = torch.logaddexp(den_neg, pos_logit + math.log(pos_denom_weight))
        loss = den - pos_logit * pos_gain
        total = total + loss.mean()

    loss_nce = total / float(n_sources)
    stats = {
        "score_pos": float((sum_score_pos / float(max(cnt_pos, 1))).detach().cpu().item()),
        "score_neg": float((sum_score_neg / float(max(cnt_neg, 1))).detach().cpu().item()),
        "pos_ce": float((sum_pos_ce / float(max(cnt_pos, 1))).detach().cpu().item()),
    }
    return loss_nce, stats
