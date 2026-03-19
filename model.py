import torch
import torch.nn as nn
import torch.nn.functional as F


class ModeLinear(nn.Module):
    """
    Per-mode independent linear layer.
    Parameters are fully mode-specific:
      weight: [M, out, in]
      bias:   [M, out] (optional)
    """
    def __init__(self, in_features, out_features, n_modes, bias=True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_modes = int(n_modes)
        self.weight = nn.Parameter(torch.empty(self.n_modes, self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.zeros(self.n_modes, self.out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward_mode(self, x, *, mode_id: int):
        mid = int(mode_id)
        b = None if self.bias is None else self.bias[mid]
        return F.linear(x, self.weight[mid], b)

    def forward_all_modes(self, x):
        """
        Vectorized forward for all modes at once.
        x: [M, ..., in_features]
        returns: [M, ..., out_features]
        """
        y = torch.einsum("m...i,moi->m...o", x, self.weight)
        if self.bias is None:
            return y
        bias_view = self.bias.view(self.n_modes, *([1] * (y.dim() - 2)), self.out_features)
        return y + bias_view


class ModeLayerNorm(nn.Module):
    """
    Per-mode independent LayerNorm over the last dimension.
    weight: [M, D]
    bias:   [M, D]
    """
    def __init__(self, d_model: int, n_modes: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = int(d_model)
        self.n_modes = int(n_modes)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(self.n_modes, self.d_model))
        self.bias = nn.Parameter(torch.empty(self.n_modes, self.d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)

    def forward_mode(self, x, *, mode_id: int):
        mid = int(mode_id)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        return y * self.weight[mid] + self.bias[mid]

    def forward_all_modes(self, x):
        """
        Vectorized forward for all modes at once.
        x: [M, B, T, D]
        returns: [M, B, T, D]
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        w = self.weight.view(self.n_modes, *([1] * (x.dim() - 2)), self.d_model)
        b = self.bias.view(self.n_modes, *([1] * (x.dim() - 2)), self.d_model)
        return y * w + b


class CausalSelfAttention(nn.Module):
    """
    Per-mode independent attention parameters, with:
      - forward_mode: [B,T,D] for a single mode
      - forward_all_modes: [M,B,T,D] for all modes (vectorized)
    """
    def __init__(self, d_model, n_heads, n_modes):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_modes = int(n_modes)

        self.q_proj = ModeLinear(d_model, d_model, n_modes=n_modes, bias=False)
        self.k_proj = ModeLinear(d_model, d_model, n_modes=n_modes, bias=False)
        self.v_proj = ModeLinear(d_model, d_model, n_modes=n_modes, bias=False)
        self.out_proj = ModeLinear(d_model, d_model, n_modes=n_modes, bias=False)

    def forward_mode(self, x, *, key_padding_mask=None, mode_id=0):
        # x: [B, T, D]
        B, T, D = x.shape
        q = self.q_proj.forward_mode(x, mode_id=int(mode_id))
        k = self.k_proj.forward_mode(x, mode_id=int(mode_id))
        v = self.v_proj.forward_mode(x, mode_id=int(mode_id))

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, Hd]
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # SDPA (uses FlashAttention / mem-efficient kernels when available)
        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: [B, T] True = pad (mask out keys)
            # Use additive mask to avoid any boolean mask semantics ambiguity.
            attn_mask = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(key_padding_mask.view(B, 1, 1, T), float("-inf"))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=True,
        )  # [B,H,T,Hd]
        out = out.transpose(1, 2).contiguous().view(B, T, D)  # [B,T,D]
        out = self.out_proj.forward_mode(out, mode_id=int(mode_id))
        return out

    def forward_all_modes(self, x, *, key_padding_mask=None):
        """
        Vectorized forward for all modes at once.
        x: [M, B, T, D]
        key_padding_mask: [B, T] (True = pad), shared across modes
        returns: [M, B, T, D]
        """
        M, B, T, D = x.shape

        q = self.q_proj.forward_all_modes(x)
        k = self.k_proj.forward_all_modes(x)
        v = self.v_proj.forward_all_modes(x)

        q = q.view(M, B, T, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)  # [M,B,H,T,Hd]
        k = k.view(M, B, T, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = v.view(M, B, T, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        q = q.reshape(M * B, self.n_heads, T, self.head_dim)
        k = k.reshape(M * B, self.n_heads, T, self.head_dim)
        v = v.reshape(M * B, self.n_heads, T, self.head_dim)

        # SDPA (uses FlashAttention / mem-efficient kernels when available)
        attn_mask = None
        if key_padding_mask is not None:
            # Build additive mask: [B,1,1,T] -> [M*B,1,1,T]
            base = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
            base = base.masked_fill(key_padding_mask.view(B, 1, 1, T), float("-inf"))
            attn_mask = base.unsqueeze(0).expand(M, B, 1, 1, T).reshape(M * B, 1, 1, T)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=True,
        )  # [M*B,H,T,Hd]
        out = out.reshape(M, B, self.n_heads, T, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()  # [M,B,T,H,Hd]
        out = out.view(M, B, T, D)  # [M,B,T,D]
        out = self.out_proj.forward_all_modes(out)
        return out


class TransformerBlock(nn.Module):
    """
    Decoder-only transformer block.
    - Pre-LN
    - Causal self-attention + MLP
    - ReLU
    - No dropout
    All parameters inside this block are mode-specific (fully independent per mode).
    """
    def __init__(self, d_model, n_heads, n_modes, d_ff=None):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model

        self.n_modes = int(n_modes)
        self.d_model = int(d_model)
        self.ln1 = ModeLayerNorm(d_model, n_modes=self.n_modes)
        self.ln2 = ModeLayerNorm(d_model, n_modes=self.n_modes)

        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_modes=self.n_modes,
        )
        self.fc1 = ModeLinear(d_model, d_ff, n_modes=self.n_modes, bias=True)
        self.fc2 = ModeLinear(d_ff, d_model, n_modes=self.n_modes, bias=True)
        self.act = nn.ReLU()

    def forward_mode(self, x, *, key_padding_mask=None, mode_id=0):
        h = self.ln1.forward_mode(x, mode_id=int(mode_id))
        x = x + self.attn.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))

        h2 = self.ln2.forward_mode(x, mode_id=int(mode_id))
        ff = self.fc2.forward_mode(self.act(self.fc1.forward_mode(h2, mode_id=int(mode_id))), mode_id=int(mode_id))
        x = x + ff
        return x

    def forward_all_modes(self, x, *, key_padding_mask=None):
        """
        Vectorized forward for all modes at once.
        x: [M, B, T, D]
        key_padding_mask: [B, T] (shared across modes)
        returns: [M, B, T, D]
        """
        h = self.ln1.forward_all_modes(x)
        x = x + self.attn.forward_all_modes(h, key_padding_mask=key_padding_mask)

        h2 = self.ln2.forward_all_modes(x)
        ff = self.fc2.forward_all_modes(self.act(self.fc1.forward_all_modes(h2)))
        x = x + ff
        return x


class MultiModeModel(nn.Module):
    """
    Multi-mode decoder-only LM with fully independent per-mode blocks.
    - embeddings / pos embed / final LN / head are shared across modes
    - Transformer blocks are fully mode-specific
    - multi-mode forward returns per-mode logits and per-depth packed answer-token hidden states
    """
    def __init__(
        self,
        vocab_size,
        d_model=128,
        n_heads=4,
        depth=10,
        max_seq_len=256,
        pad_id=0,
        n_modes=4,
        recurrent: bool = False,
    ):
        super().__init__()
        self.max_seq_len = int(max_seq_len)
        self.pad_id = pad_id
        self.depth = int(depth)
        self.n_modes = int(n_modes)
        self.recurrent = bool(recurrent)

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_embed = nn.Parameter(torch.empty(1, self.max_seq_len, d_model))

        # Blocks:
        # - recurrent=False: independent parameters per depth step
        # - recurrent=True: repeat the same block `depth` times
        if self.recurrent:
            self.block = TransformerBlock(d_model=d_model, n_heads=n_heads, n_modes=self.n_modes)
            self.blocks = None
        else:
            self.block = None
            self.blocks = nn.ModuleList(
                [TransformerBlock(d_model=d_model, n_heads=n_heads, n_modes=self.n_modes) for _ in range(self.depth)]
            )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.token_embed.weight  # weight tying

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)  # tied with head.weight
        if self.pad_id is not None and 0 <= int(self.pad_id) < int(self.token_embed.weight.size(0)):
            with torch.no_grad():
                self.token_embed.weight[int(self.pad_id)].zero_()

    def _embed(self, input_ids):
        B, T = input_ids.size()
        tok = self.token_embed(input_ids)  # [B,T,D]
        pos = self.pos_embed[:, :T, :]     # [1,T,D]
        return tok + pos

    @staticmethod
    def pack_answer_hidden_all_modes(h, answer_mask):
        """
        h: [M,B,T,D]
        answer_mask: [B,T] True at answer-token positions
        returns:
          packed_h: [M,B,Ta,D]
          packed_mask: [B,Ta]
        where Ta is the maximum number of answer tokens in the batch.
        Answer tokens are packed left-to-right per sample; original token indices are not kept.
        """
        M, B, T, D = h.shape
        if answer_mask is None:
            packed_mask = torch.ones((B, T), dtype=torch.bool, device=h.device)
            return h, packed_mask
        if answer_mask.shape != (B, T):
            raise ValueError(f"answer_mask shape mismatch: got {tuple(answer_mask.shape)} expected {(B, T)}")

        counts = answer_mask.to(torch.long).sum(dim=1)  # [B]
        Ta = max(int(counts.max().item()), 1)
        packed_h = h.new_zeros((M, B, Ta, D))

        slot_idx = (answer_mask.to(torch.long).cumsum(dim=1) - 1).clamp_min(0)  # [B,T]
        src = h * answer_mask.to(dtype=h.dtype).unsqueeze(0).unsqueeze(-1)
        packed_h.scatter_add_(
            2,
            slot_idx.view(1, B, T, 1).expand(M, B, T, D),
            src,
        )
        packed_mask = torch.arange(Ta, device=h.device).view(1, Ta) < counts.view(B, 1)
        return packed_h, packed_mask

    def forward_mode(
        self,
        input_ids,
        mode_id=0,
        key_padding_mask=None,
    ):
        if key_padding_mask is None and self.pad_id is not None:
            key_padding_mask = input_ids.eq(self.pad_id)  # [B,T]

        h = self._embed(input_ids)

        if self.recurrent:
            blk = self.block
            for _ in range(self.depth):
                h = blk.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))
        else:
            for blk in self.blocks:
                h = blk.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))

        logits = self.head(self.ln_f(h))
        return logits

    def forward_multi(
        self,
        input_ids,
        key_padding_mask=None,
        answer_mask=None,
    ):
        """
        Vectorized multi-mode forward (no Python loop over modes).
        Returns:
          logits_by_mode: [M,B,T,V]
          h_answer_by_mode: [M,L,B,Ta,D]
          answer_token_mask: [B,Ta]
        """
        if key_padding_mask is None and self.pad_id is not None:
            key_padding_mask = input_ids.eq(self.pad_id)  # [B,T]

        B, T = input_ids.size()
        M = int(self.n_modes)

        h0 = self._embed(input_ids)  # [B,T,D]
        h = h0.unsqueeze(0).expand(M, B, T, h0.size(-1))  # [M,B,T,D]

        h_answer_by_depth = []
        answer_token_mask = None
        if self.recurrent:
            blk = self.block
            for _ in range(self.depth):
                h = blk.forward_all_modes(h, key_padding_mask=key_padding_mask)
                packed_h, answer_token_mask = self.pack_answer_hidden_all_modes(h, answer_mask)
                h_answer_by_depth.append(packed_h)  # [M,B,Ta,D]
        else:
            for blk in self.blocks:
                h = blk.forward_all_modes(h, key_padding_mask=key_padding_mask)
                packed_h, answer_token_mask = self.pack_answer_hidden_all_modes(h, answer_mask)
                h_answer_by_depth.append(packed_h)  # [M,B,Ta,D]

        logits_by_mode = self.head(self.ln_f(h))  # [M,B,T,V]
        h_answer_stack = torch.stack(h_answer_by_depth, dim=0)  # [L,M,B,Ta,D]
        h_answer_by_mode = h_answer_stack.permute(1, 0, 2, 3, 4).contiguous()  # [M,L,B,Ta,D]
        return logits_by_mode, h_answer_by_mode, answer_token_mask

    # --- Swap training helpers ---

    @torch.no_grad()
    def hidden_at_depth(
        self,
        input_ids,
        *,
        mode_id: int,
        depth_idx: int,
        key_padding_mask=None,
    ):
        """
        Returns token-level hidden state after block `depth_idx` (0-indexed): [B,T,D].
        Intended for swap training; output is graph-free.
        """
        if key_padding_mask is None and self.pad_id is not None:
            key_padding_mask = input_ids.eq(self.pad_id)
        h = self._embed(input_ids)
        d = int(depth_idx)
        if self.recurrent:
            blk = self.block
            for _ in range(d + 1):
                h = blk.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))
        else:
            for blk in self.blocks[: d + 1]:
                h = blk.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))
        return h

    def forward_from_hidden(
        self,
        h,
        *,
        mode_id: int,
        start_depth_idx: int,
        key_padding_mask=None,
    ):
        """
        Runs blocks from `start_depth_idx` to the end, starting from a provided hidden state.
        Returns logits: [B,T,V].
        """
        s = int(start_depth_idx)
        if s < 0:
            s = 0
        if self.recurrent:
            blk = self.block
            for _ in range(s, self.depth):
                h = blk.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))
        else:
            for blk in self.blocks[s:]:
                h = blk.forward_mode(h, key_padding_mask=key_padding_mask, mode_id=int(mode_id))
        return self.head(self.ln_f(h))
