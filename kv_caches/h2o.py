import torch

from .base import BaseKVCache


class H2OCache(BaseKVCache):
    """H2O (Zhang et al., 2023): heavy hitters by accumulated attention + a recent window.

    Each KV head keeps the tokens with the largest attention accumulated over all queries seen so far
    (prefill queries, then every decode query). `recent_ratio` of the budget goes to the recent window.
    """

    def __init__(self, recent_ratio=0.5, **kwargs):
        super().__init__(**kwargs)
        self.recent_ratio = recent_ratio

    def prefill_scores(self, attn, query_mask=None):
        if query_mask is None:
            return attn.sum(dim=-2)
        return torch.einsum("bhqk,bq->bhk", attn, query_mask)

    def update_scores(self, scores, attn):
        # attn [..., Hq, q, n] -> attention received per key [..., Hkv, n]; [...] is [B] or [L, B].
        return scores + self._group_heads(attn.sum(dim=-2), scores.shape[-2], dim=-2)

    def recent_window(self, budget):
        return int(budget * self.recent_ratio)
