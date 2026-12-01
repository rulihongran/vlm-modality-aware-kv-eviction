import math

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from utils.kv_attention import factorized_visual_attention

from .base import ALL_LAYERS, BaseKVCache

EPS = 1e-6


def _masked_mean(x, mask):
    mask = mask.to(x.dtype)
    return (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)


class LowRankVisualLayer(DynamicLayer):
    """One layer's cache: visual KV stored as low-rank factors, text KV stored as usual.

    `keys` / `values` hold only the text tokens [B, Hkv, Tt, D]. Visual keys are stored as
    coef [B, Tv, Rk] @ basis [B, Rk, Hkv * D] (likewise for values), shared by all KV heads
    (multi-head compression, AttentionPack Sec. 3.1). Patched eager attention consumes factors
    directly; other callers reconstruct the [visual | text | new] keys.
    """

    def __init__(self, keys, values, vis_k=None, vis_v=None, factor_attention=True):
        super().__init__()
        self.lazy_initialization(keys)
        self.keys, self.values = keys, values
        self.num_kv_heads, self.head_dim = keys.shape[1], keys.shape[-1]
        self.vis_k, self.vis_v = vis_k, vis_v  # (coef, basis) or None
        self.factor_attention = factor_attention

    @property
    def num_visual(self):
        return 0 if self.vis_k is None else self.vis_k[0].shape[1]

    def _expand(self, factors):
        coef, basis = factors
        bsz, num_vis, _ = coef.shape
        full = torch.bmm(coef, basis).view(bsz, num_vis, self.num_kv_heads, self.head_dim)
        return full.transpose(1, 2)

    def visual_states(self):
        return self._expand(self.vis_k), self._expand(self.vis_v)

    def update(self, key_states, value_states, cache_kwargs=None):
        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
        if self.vis_k is None or (cache_kwargs or {}).get("factor_attention", False):
            return self.keys, self.values
        vis_k, vis_v = self.visual_states()
        return torch.cat([vis_k, self.keys], dim=-2), torch.cat([vis_v, self.values], dim=-2)

    def attention_forward(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        return factorized_visual_attention(query, key, value, self.vis_k, self.vis_v,
                                           attention_mask, scaling, dropout, module.training)

    def get_seq_length(self):
        return self.num_visual + self.keys.shape[-2]

    def stored_elements(self):
        """Number of stored K + V elements, for memory accounting."""
        total = self.keys.numel() + self.values.numel()
        for factors in (self.vis_k, self.vis_v):
            if factors is not None:
                total += sum(t.numel() for t in factors)
        return total


class CompressEvictKVCache(BaseKVCache):
    """Visual compression + textual eviction.

    Visual KV: a mixture of text-query relevance and uniform coverage selects visual tokens.
    After prefill, the selected visual keys are merged across KV heads into a [Tv, Hkv * D]
    matrix and replaced by a rank-Rk
    truncated SVD (values likewise with Rv). Text tokens are not compressed.

    Text KV: per-head top-k eviction (with sinks and a recent window). Each text key's score mixes the
    mean attention it receives from text queries and from visual queries; each is averaged over the
    queries that can see the key and mean-normalized over text keys, then mixed with `cross_ratio`.
    Generated tokens are text queries.

    Budget: the memory stays equal to an eviction method's budget of int(N * (1 - ratio)) tokens. Visual
    factors cost (Tv + Hkv * D) * (Rk + Rv) / (2 * Hkv * D) token-equivalents; text gets the rest.
    Automatic ranks start from proportional compression, then shrink to reserve text slots.
    The text reservation is capped at half the total budget so visuals retain a useful share.
    """

    def __init__(self, rank_k=None, rank_v=None, cross_ratio=0.5, recent_size=8,
                 svd="lowrank", svd_oversample=10, svd_niter=2,
                 text_min=32, recent_first=True, visual_keep_ratio=0.5,
                 visual_coverage=0.25, factor_attention=True, **kwargs):
        super().__init__(**kwargs)
        if svd not in ("exact", "lowrank"):
            raise ValueError("svd must be 'exact' or 'lowrank'")
        if svd_oversample < 0 or svd_niter < 0:
            raise ValueError("svd_oversample and svd_niter must be nonnegative")
        if text_min < 0 or recent_size < 0:
            raise ValueError("text_min and recent_size must be nonnegative")
        if not 0 < visual_keep_ratio <= 1 or not 0 <= visual_coverage <= 1:
            raise ValueError("visual_keep_ratio must be in (0, 1]; visual_coverage must be in [0, 1]")
        self.rank_k, self.rank_v = rank_k, rank_v
        self.cross_ratio = cross_ratio
        self.recent_size = recent_size
        self.svd = svd
        self.svd_oversample = svd_oversample
        self.svd_niter = svd_niter
        self.text_min = text_min
        self.recent_first = recent_first
        self.visual_keep_ratio = visual_keep_ratio
        self.visual_coverage = visual_coverage
        self.factor_attention = factor_attention

        layers = [None] * self.layer_num
        self.txt_sum, self.txt_cnt, self.vis_sum, self.vis_cnt = (list(layers) for _ in range(4))
        self.vis_pos, self.vis_valid = list(layers), list(layers)  # [B, Hkv, Tv]
        self.visual_cost = [0] * self.layer_num  # token-equivalents
        self.aligned_state = BaseKVCache.aligned_state + self.text_state
        self.stacked_extra = ("vis_pos", "vis_valid")

    text_state = ("txt_sum", "txt_cnt", "vis_sum", "vis_cnt")

    def _can_stack(self):
        # Equal visual costs give every layer the same text budget, so the layers stay the same length.
        return len(set(self.visual_cost)) == 1

    def recent_window(self, budget):
        return self.recent_size

    def retention_counts(self, budget):
        if not self.recent_first:
            return super().retention_counts(budget)
        recent = min(max(self.recent_size, 1), budget)
        return min(self.start_size, budget - recent), recent

    def reserved_text(self, num_text, budget):
        # Reserve one future decode slot even for an image-only prompt.
        return max(1, min(num_text, self.text_min, budget // 2))

    # ---------------------------------------------------------------- scoring

    def prefill_scores(self, attn, query_mask=None):
        """[B, Hq, N, N] -> [B, Hq, N, 2]: attention each key receives from visual / text queries."""
        if self.is_visual is None:
            self.is_visual = torch.zeros(attn.shape[0], attn.shape[-1], dtype=torch.bool, device=attn.device)
        q_vis = self.is_visual.to(device=attn.device, dtype=attn.dtype)
        q_txt = 1 - q_vis
        if query_mask is not None:
            q_vis, q_txt = q_vis * query_mask, q_txt * query_mask
        from_vis = torch.einsum("bhqk,bq->bhk", attn, q_vis)
        from_txt = torch.einsum("bhqk,bq->bhk", attn, q_txt)
        return torch.stack([from_vis, from_txt], dim=-1)

    def text_scores(self, idx):
        valid = self.token_valid[idx]
        has_txt, has_vis = self.txt_cnt[idx] > 0, self.vis_cnt[idx] > 0
        from_txt = self.txt_sum[idx] / self.txt_cnt[idx].clamp(min=1)
        from_vis = self.vis_sum[idx] / self.vis_cnt[idx].clamp(min=1)
        from_txt = from_txt / (_masked_mean(from_txt, valid & has_txt) + EPS)
        from_vis = from_vis / (_masked_mean(from_vis, valid & has_vis) + EPS)
        w_txt = (1 - self.cross_ratio) * has_txt.float()
        w_vis = self.cross_ratio * has_vis.float()
        return (w_txt * from_txt + w_vis * from_vis) / (w_txt + w_vis).clamp(min=EPS)

    # ---------------------------------------------------------------- visual compression

    def _ranks(self, num_vis, width):
        if self.rank_k is None or self.rank_v is None:
            auto = math.floor((1 - self.ratio) * num_vis * width / (num_vis + width))
        rank_k = auto if self.rank_k is None else self.rank_k
        rank_v = auto if self.rank_v is None else self.rank_v
        limit = min(num_vis, width)
        return max(1, min(rank_k, limit)), max(1, min(rank_v, limit))

    def _fit_ranks(self, num_vis, width, visual_budget):
        """Fit both factors to the remaining byte budget, including explicit rank requests."""
        rank_k, rank_v = self._ranks(num_vis, width)
        max_sum = (2 * width * visual_budget) // (num_vis + width)
        if max_sum < 2:
            return 0, 0
        if self.visual_keep_ratio < 1 and self.ratio > 0:
            # Fewer visual positions allow a stronger representation at the same byte budget.
            auto = max(1, min(num_vis, width, max_sum // 2))
            rank_k = auto if self.rank_k is None else rank_k
            rank_v = auto if self.rank_v is None else rank_v
        if rank_k + rank_v > max_sum:
            rank_k = max(1, min(rank_k, math.floor(max_sum * rank_k / (rank_k + rank_v))))
            rank_v = min(rank_v, max_sum - rank_k)
        return rank_k, rank_v

    def _select_visual(self, indices, valid, reduced, original_valid, is_visual):
        """Head-shared relevance selection plus stratified coverage in original visual order."""
        count = indices.shape[-1]
        if not count or self.visual_keep_ratio == 1 or self.ratio <= 0:
            return indices, valid
        target = max(1, math.ceil(count * self.visual_keep_ratio))
        coverage = target if reduced is None else math.ceil(target * self.visual_coverage)
        selected = torch.zeros_like(valid)
        if coverage:
            ordinal = torch.arange(coverage, device=indices.device) + 0.5
            spread = (ordinal[None, :] * valid.sum(-1, keepdim=True) / coverage).long().clamp(max=count - 1)
            selected.scatter_(-1, spread, valid.gather(-1, spread))
        if reduced is not None:
            query_counts = (~is_visual & original_valid).float().flip(-1).cumsum(-1).flip(-1)
            relevance = reduced[..., 1].mean(1).gather(-1, indices)
            relevance = relevance / query_counts.gather(-1, indices).clamp(min=1)
        else:
            relevance = torch.zeros_like(indices, dtype=torch.float32)
        remaining = target - selected.sum(-1, keepdim=True)
        selected |= self._top_mask(relevance, valid & ~selected, remaining)
        # Fill rectangular rows only after all their valid visual candidates have been selected.
        remaining = target - selected.sum(-1, keepdim=True)
        selected |= ~valid & ((~valid).long().cumsum(-1) <= remaining)
        order = torch.arange(count, device=indices.device).expand_as(indices)
        keep = order.masked_fill(~selected, count).topk(target, largest=False, sorted=True).values
        return indices.gather(-1, keep), valid.gather(-1, keep)

    def _low_rank(self, x, rank):
        """x [B, Tv, W] -> (coef [B, Tv, R] scaled by singular values, basis [B, R, W])."""
        dtype = x.dtype
        x = x.float()
        if self.svd == "lowrank":
            # AttentionPack uses randomized SVD with two power iterations. Extra
            # sampled directions improve the approximation without increasing the
            # stored rank; set oversample=0 for its original q=rank setting.
            u, s, v = torch.svd_lowrank(
                x, q=min(rank + self.svd_oversample, *x.shape[-2:]), niter=self.svd_niter
            )
            vh = v.transpose(-1, -2)
        else:
            u, s, vh = torch.linalg.svd(x, full_matrices=False)
        coef = u[..., :rank] * s[..., None, :rank]
        return coef.to(dtype), vh[..., :rank, :].contiguous().to(dtype)

    @staticmethod
    def _padded_indices(mask):
        """Per-row indices where mask [B, N] is set, padded to a rectangle. Returns (idx, valid) [B, M]."""
        counts = mask.sum(-1)
        width = int(counts.max().item()) if mask.numel() else 0
        order = (~mask).long().argsort(dim=-1, stable=True)[:, :width]  # set positions first, in order
        valid = torch.arange(width, device=mask.device)[None, :] < counts[:, None]
        return order, valid

    # ---------------------------------------------------------------- main loop

    def _prefill(self, past_key_values, budget, attentions, input_ids, attention_mask=None):
        if input_ids is not None:  # before reducing attention, which splits queries by modality
            self.is_visual = input_ids == self.image_token_id
        online = isinstance(attentions, dict) and attentions.get("online_prefill", False)
        if online:
            reduced = self._online_scores
            self._online_scores = None
            self._online_query_mask = None
        elif attentions is None:
            reduced = [None] * self.layer_num
        else:
            reduced = [self._reduce_prefill(a, attention_mask) if a is not None else None for a in attentions]

        layers = []
        layouts = {}  # Modality indices and padding are shared by layers on the same device.
        for idx, (k, v) in enumerate(past_key_values):
            bsz, num_kv_heads, seq_len, head_dim = k.shape
            device = k.device
            if self.is_visual is None:
                self.is_visual = torch.zeros(bsz, seq_len, dtype=torch.bool, device=device)
            layout_key = (device, bsz, seq_len)
            if layout_key not in layouts:
                is_visual = self.is_visual.to(device)
                all_pos = torch.arange(seq_len, device=device).expand(bsz, 1, -1)
                valid = self._valid_at_positions(attention_mask, all_pos)[:, 0]  # [B, N]
                vis_idx, vis_ok = self._padded_indices(is_visual & valid)
                txt_idx, txt_ok = self._padded_indices(~is_visual)
                layouts[layout_key] = (is_visual, valid, vis_idx, vis_ok, txt_idx, txt_ok)
            is_visual, valid, vis_idx, vis_ok, txt_idx, txt_ok = layouts[layout_key]
            width = num_kv_heads * head_dim

            # Visual: select once per layer (shared across KV heads), then compress.
            vis_idx, vis_ok = self._select_visual(
                vis_idx, vis_ok, None if reduced[idx] is None else reduced[idx].to(device), valid, is_visual
            )
            num_vis = vis_idx.shape[-1]
            vis_k = vis_v = None
            reserve = self.reserved_text(txt_idx.shape[-1], budget)
            min_visual_cost = math.ceil((num_vis + width) / width)
            if num_vis and min_visual_cost < budget:
                reserve = min(reserve, budget - min_visual_cost)
            rank_k, rank_v = self._fit_ranks(num_vis, width, budget - reserve) if num_vis else (0, 0)
            if num_vis and rank_k == 0:
                # Even rank one cannot fit: keep text rather than silently exceed the budget.
                vis_idx, vis_ok = vis_idx[:, :0], vis_ok[:, :0]
                num_vis = 0
            if num_vis > 0:
                rows = vis_idx[:, None, :, None].expand(-1, num_kv_heads, -1, head_dim)
                keep = vis_ok[:, None, :, None]

                def merged(x):
                    return (x.gather(-2, rows) * keep).transpose(1, 2).reshape(bsz, num_vis, width)

                vis_k, vis_v = self._low_rank(merged(k), rank_k), self._low_rank(merged(v), rank_v)
                self.visual_cost[idx] = math.ceil((num_vis + width) * (rank_k + rank_v) / (2 * width))
            self.vis_pos[idx] = vis_idx[:, None, :].expand(-1, num_kv_heads, -1)
            self.vis_valid[idx] = vis_ok[:, None, :].expand(-1, num_kv_heads, -1)

            # Text: gather the non-visual tokens, then evict by cross-modal attention.
            txt_idx3 = txt_idx[:, None, :].expand(-1, num_kv_heads, -1)
            self.token_pos[idx] = txt_idx3
            self.token_valid[idx] = txt_ok[:, None, :] & valid.gather(-1, txt_idx)[:, None, :].expand_as(txt_idx3)
            self._init_text_state(idx, reduced[idx], txt_idx3, valid, is_visual, num_kv_heads)
            gather = txt_idx3[..., None].expand(-1, -1, -1, head_dim)
            txt_k, txt_v = k.gather(-2, gather), v.gather(-2, gather)
            txt_k, txt_v = self._evict_text(idx, txt_k, txt_v, budget)
            layers.append(LowRankVisualLayer(txt_k, txt_v, vis_k, vis_v, self.factor_attention))
        self._stack_states()
        return self._build_cache(layers)

    def _init_text_state(self, idx, reduced, txt_idx3, valid, is_visual, num_kv_heads):
        bsz = txt_idx3.shape[0]
        device = txt_idx3.device
        if reduced is None:
            from_vis = from_txt = torch.zeros(txt_idx3.shape, device=device)
        else:
            reduced = self._group_heads(reduced, num_kv_heads).to(device)
            from_vis = reduced[..., 0].gather(-1, txt_idx3)
            from_txt = reduced[..., 1].gather(-1, txt_idx3)
        # Causal: key j is seen by the valid queries at positions >= j.
        q_vis = (is_visual & valid).float()
        q_txt = (~is_visual & valid).float()
        cnt_vis = q_vis.flip(-1).cumsum(-1).flip(-1)[:, None, :].expand(bsz, num_kv_heads, -1).gather(-1, txt_idx3)
        cnt_txt = q_txt.flip(-1).cumsum(-1).flip(-1)[:, None, :].expand(bsz, num_kv_heads, -1).gather(-1, txt_idx3)
        self.vis_sum[idx], self.vis_cnt[idx] = from_vis, cnt_vis
        self.txt_sum[idx], self.txt_cnt[idx] = from_txt, cnt_txt
        self.scores[idx] = torch.zeros(txt_idx3.shape, device=device)

    def text_budget(self, idx, budget):
        return max(budget - self.visual_cost[idx], 1)

    def _evict_text(self, idx, k, v, budget):
        self.scores[idx] = self.text_scores(idx)
        return self._evict(idx, k, v, self.text_budget(idx, budget))

    def _decode(self, past_key_values, budget, num_of_token, attentions, attention_mask=None):
        if not self.stacked:
            return self._decode_layerwise(past_key_values, budget, num_of_token, attentions, attention_mask)
        layers = past_key_values.layers
        seq_len = layers[0].keys.shape[-2]  # text tokens, including the new ones
        if any(layer.keys.shape[-2] != seq_len or layer.num_visual != layers[0].num_visual for layer in layers):
            raise RuntimeError("stacked KV states require every layer to hold the same number of tokens")
        self._append_new_tokens(seq_len, num_of_token, attention_mask, fill_names=self.text_state)
        attn = self._stack_attentions(attentions)
        if attn is not None:
            # Keys are laid out [visual | text]; generated tokens are text queries.
            received = self._group_heads(attn[..., layers[0].num_visual:].sum(dim=-2), self.txt_sum.shape[-2], dim=-2)
            self.txt_sum = self.txt_sum + received
            self.txt_cnt = self.txt_cnt + attn.shape[-2]
        self.scores = self.text_scores(ALL_LAYERS)
        text_budget = self.text_budget(0, budget)  # equal for every layer when stacked
        if seq_len > text_budget:
            keep = self._select(self.scores, text_budget, self.token_valid, layer_idx=ALL_LAYERS)
            self._gather_states(ALL_LAYERS, keep)
            for i, layer in enumerate(layers):
                layer.keys, layer.values = self._gather_kv(layer.keys, layer.values, keep[i])
        return self._build_cache(layers)

    def _decode_layerwise(self, past_key_values, budget, num_of_token, attentions, attention_mask=None):
        for idx, layer in enumerate(past_key_values.layers):
            k, v = layer.keys, layer.values  # text tokens, including the new ones
            bsz, num_kv_heads, seq_len, _ = k.shape
            num_new = seq_len - self.scores[idx].shape[-1]
            new_pos = torch.arange(num_of_token - num_new, num_of_token, device=k.device).expand(bsz, num_kv_heads, -1)
            zeros = torch.zeros(bsz, num_kv_heads, num_new, device=k.device)
            self.token_pos[idx] = torch.cat([self.token_pos[idx], new_pos], dim=-1)
            self.token_valid[idx] = torch.cat(
                [self.token_valid[idx], self._valid_at_positions(attention_mask, new_pos)], dim=-1
            )
            for name in ("scores", "txt_sum", "txt_cnt", "vis_sum", "vis_cnt"):
                state = getattr(self, name)
                state[idx] = torch.cat([state[idx], zeros], dim=-1)

            attn = None if attentions is None or attentions[idx] is None else attentions[idx].float()
            if attn is not None:
                # Keys are laid out [visual | text]; generated tokens are text queries.
                received = self._group_heads(attn[..., layer.num_visual:].sum(dim=-2), num_kv_heads)
                self.txt_sum[idx] = self.txt_sum[idx] + received
                self.txt_cnt[idx] = self.txt_cnt[idx] + attn.shape[-2]
            layer.keys, layer.values = self._evict_text(idx, k, v, budget)
        return self._build_cache(past_key_values.layers)

    def _build_cache(self, layers):
        cache = DynamicCache()
        cache.layers = list(layers)
        if self.stacked:
            cache.kv_token_pos = list(torch.cat([self.vis_pos, self.token_pos], dim=-1))
            cache.kv_token_valid = list(torch.cat([self.vis_valid, self.token_valid], dim=-1))
            return cache
        cache.kv_token_pos = [torch.cat([vp, tp], dim=-1) for vp, tp in zip(self.vis_pos, self.token_pos)]
        cache.kv_token_valid = [torch.cat([vv, tv], dim=-1) for vv, tv in zip(self.vis_valid, self.token_valid)]
        return cache

    def retained_visual_count(self, layer_idx):
        return self.vis_valid[layer_idx].sum(-1)
