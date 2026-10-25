import torch
import torch.nn.functional as F

from .base import BaseKVCache


class SnapKVCache(BaseKVCache):
    """SnapKV (Li et al., 2024): score prompt tokens by the attention they receive from an observation
    window (the last `window_size` prompt queries), smoothed by 1D pooling, and keep the window itself.

    SnapKV only compresses the prompt. To hold every method to the same budget during decoding, generated
    tokens are given an infinite score: they are never preferred for eviction, so the lowest-scoring prompt
    tokens are dropped first.
    """

    new_token_score = float("inf")

    def __init__(self, window_size=32, kernel_size=7, pooling="avgpool", **kwargs):
        super().__init__(**kwargs)
        self.window_size = window_size
        self.kernel_size = kernel_size
        self.pooling = pooling

    def prefill_scores(self, attn, query_mask=None):
        bsz, num_heads, seq_len, _ = attn.shape
        observation = attn[..., -self.window_size :, :]
        if query_mask is None:
            scores = observation.sum(dim=-2)
        else:
            scores = torch.einsum("bhqk,bq->bhk", observation, query_mask[..., -self.window_size :])
        pool = F.avg_pool1d if self.pooling == "avgpool" else F.max_pool1d
        scores = pool(scores.view(bsz * num_heads, 1, seq_len), self.kernel_size, stride=1, padding=self.kernel_size // 2)
        return scores.view(bsz, num_heads, seq_len)

    def recent_window(self, budget):
        return self.window_size
