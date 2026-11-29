"""Modality-blind, all-token compression ablation of Compress-Evict."""

import torch
from transformers.cache_utils import DynamicCache

from .base import BaseKVCache
from .compress_evict import CompressEvictKVCache, LowRankVisualLayer


class CompressOnlyKVCache(BaseKVCache):
    """Keep every valid position and compress all K/V, including generated tokens.

    LowRankVisualLayer's historical `vis_k` / `vis_v` fields store ALL modalities
    here. Its dense tail holds only tokens appended during the current forward;
    after each cache hook that tail is included in a new joint factorization.
    No image IDs, attention scores, sinks, recent windows or token selection are
    used. Recompression introduces extra work and potentially cumulative error.
    """

    # Reuse the same decomposition as the full method, including dtype handling.
    _low_rank = CompressEvictKVCache._low_rank

    def __init__(self, rank_k=None, rank_v=None, svd="lowrank", svd_oversample=10,
                 svd_niter=2, factor_attention=True, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= self.ratio < 1:
            raise ValueError("compress-only requires 0 <= prune_ratio < 1")
        if svd not in ("exact", "lowrank"):
            raise ValueError("svd must be 'exact' or 'lowrank'")
        if svd_oversample < 0 or svd_niter < 0:
            raise ValueError("SVD oversampling and iterations must be nonnegative")
        if any(r is not None and r < 1 for r in (rank_k, rank_v)):
            raise ValueError("Explicit compression ranks must be positive")
        self.rank_k, self.rank_v = rank_k, rank_v
        self.svd, self.svd_oversample, self.svd_niter = svd, svd_oversample, svd_niter
        self.factor_attention = factor_attention

    def begin_online_prefill(self, input_ids, attention_mask=None):
        # Let patched forwards discard full attention maps without collecting scores.
        return True

    def collect_online_prefill_attention(self, layer_idx, attention):
        pass

    def _fit_ranks(self, length, width, budget):
        max_sum = (2 * width * budget) // (length + width)
        if max_sum < 2:
            raise ValueError(
                f"Cannot store all {length} positions at rank one within a {budget}-token "
                "budget. Use a smaller PRUNE_RATIO; compress-only never evicts positions."
            )
        limit = min(length, width)
        auto = min(limit, max_sum // 2)
        rk = auto if self.rank_k is None else min(self.rank_k, limit)
        rv = auto if self.rank_v is None else min(self.rank_v, limit)
        if rk + rv > max_sum:
            rk = max(1, min(rk, (max_sum * rk) // (rk + rv)))
            rv = min(rv, max_sum - rk)
        return rk, rv

    def _compress(self, k, v, budget, valid):
        if self.ratio == 0 or k.shape[-2] == 0:
            # Lossless full-cache control, without factor-storage overhead.
            return LowRankVisualLayer(k, v, factor_attention=self.factor_attention)
        batch, heads, length, dim = k.shape
        width = heads * dim
        rk, rv = self._fit_ranks(length, width, budget)

        def merged(x):
            return (x * valid[..., None]).transpose(1, 2).reshape(batch, length, width)

        fk, fv = self._low_rank(merged(k), rk), self._low_rank(merged(v), rv)
        # Allocate genuinely empty tensors: a zero-length view would retain dense storage.
        empty_k = k.new_empty(batch, heads, 0, dim)
        empty_v = v.new_empty(batch, heads, 0, dim)
        return LowRankVisualLayer(empty_k, empty_v, fk, fv, self.factor_attention)

    def _prefill(self, past_key_values, budget, attentions, input_ids, attention_mask=None):
        layers = []
        for idx, (k, v) in enumerate(past_key_values):
            batch, heads, length, dim = k.shape
            pos = torch.arange(length, device=k.device).expand(batch, heads, -1)
            valid = self._valid_at_positions(attention_mask, pos)
            # Remove batch padding, never a valid token; pad rows only to a common width.
            indices, ok = CompressEvictKVCache._padded_indices(valid[:, 0])
            indices = indices[:, None, :].expand(batch, heads, -1)
            self.token_pos[idx] = pos.gather(-1, indices)
            self.token_valid[idx] = ok[:, None, :].expand_as(indices)
            gather = indices[..., None].expand(-1, -1, -1, dim)
            layers.append(self._compress(k.gather(-2, gather), v.gather(-2, gather),
                                         budget, self.token_valid[idx]))
        return self._build_cache(layers)

    def _decode(self, past_key_values, budget, num_of_token, attentions, attention_mask=None):
        layers = []
        for idx, layer in enumerate(past_key_values.layers):
            k, v = layer.keys, layer.values
            if layer.vis_k is not None:
                old_k, old_v = layer.visual_states()
                k, v = torch.cat([old_k, k], -2), torch.cat([old_v, v], -2)
            batch, heads, length, _ = k.shape
            num_new = length - self.token_pos[idx].shape[-1]
            new_pos = torch.arange(num_of_token - num_new, num_of_token,
                                   device=k.device).expand(batch, heads, -1)
            self.token_pos[idx] = torch.cat([self.token_pos[idx], new_pos], -1)
            self.token_valid[idx] = torch.cat([
                self.token_valid[idx], self._valid_at_positions(attention_mask, new_pos)
            ], -1)
            layers.append(self._compress(k, v, budget, self.token_valid[idx]))
        return self._build_cache(layers)

    def _build_cache(self, layers):
        cache = DynamicCache()
        cache.layers = layers
        cache.kv_token_pos = list(self.token_pos)
        cache.kv_token_valid = list(self.token_valid)
        return cache
