"""All-layer (stacked) decode must match the per-layer loop exactly. Run: python -m unittest tests.test_stacked_decode"""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("MODEL_TYPE", "qwen-8B")

import torch
from transformers.cache_utils import DynamicCache

from kv_caches import METHODS, _method_kwargs
from kv_caches.base import BaseKVCache

LAYERS, Q_HEADS, KV_HEADS, HEAD_DIM, IMAGE_TOKEN = 3, 8, 2, 16, 99


def run(method, ratio, bsz, seq_len, visual, pad, steps, stacked):
    """Prefill on random attention, then `steps` decode steps; returns the method and per-step cache tensors."""
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 50, (bsz, seq_len), generator=gen)
    ids[:, visual[0]:visual[1]] = IMAGE_TOKEN
    mask = torch.ones(bsz, seq_len, dtype=torch.long)
    mask[0, :pad] = 0
    kv = [[torch.randn(bsz, KV_HEADS, seq_len, HEAD_DIM, generator=gen) for _ in range(2)] for _ in range(LAYERS)]
    allowed = torch.ones(seq_len, seq_len).tril().bool() & mask.bool()[:, None, None, :]
    attn = [torch.randn(bsz, Q_HEADS, seq_len, seq_len, generator=gen).masked_fill(~allowed, -1e9).softmax(-1)
            for _ in range(LAYERS)]

    cache_method = METHODS[method](layer_num=LAYERS, image_token_id=IMAGE_TOKEN, ratio=ratio, **_method_kwargs(method))
    can_stack = type(cache_method)._can_stack
    with patch.object(type(cache_method), "_can_stack", lambda self: stacked and can_stack(self)):
        torch.manual_seed(0)  # randomized SVD
        cache = cache_method(DynamicCache(kv), seq_len, attn, ids, attention_mask=mask)
    snapshots, total = [], seq_len
    for _ in range(steps):
        snapshots.append([t for i, layer in enumerate(cache.layers)
                          for t in (layer.keys, layer.values, cache.kv_token_pos[i], cache.kv_token_valid[i])])
        total += 1
        mask = torch.cat([mask, mask.new_ones(bsz, 1)], dim=-1)
        decode_attn = []
        for i in range(LAYERS):
            new = [torch.randn(bsz, KV_HEADS, 1, HEAD_DIM, generator=gen) for _ in range(2)]
            cache.update(*new, i, {"factor_attention": True})
            length = cache.layers[i].get_seq_length()
            decode_attn.append(torch.randn(bsz, Q_HEADS, 1, length, generator=gen).softmax(-1))
        cache = cache_method(cache, total, tuple(decode_attn), ids, attention_mask=mask)
    return cache_method, snapshots


class StackedDecodeTest(unittest.TestCase):
    def test_matches_layerwise(self):
        for method in METHODS:
            for ratio in (0.5, 0.9):
                for bsz, seq_len, visual, pad in ((1, 80, (6, 42), 0), (2, 70, (4, 29), 3)):
                    with self.subTest(method=method, ratio=ratio, bsz=bsz):
                        stacked, fast = run(method, ratio, bsz, seq_len, visual, pad, steps=12, stacked=True)
                        layerwise, slow = run(method, ratio, bsz, seq_len, visual, pad, steps=12, stacked=False)
                        self.assertTrue(stacked.stacked)
                        self.assertFalse(layerwise.stacked)
                        for step, (a, b) in enumerate(zip(fast, slow)):
                            for x, y in zip(a, b):
                                self.assertTrue(torch.equal(x, y), f"cache differs at decode step {step}")
                        for i in range(LAYERS):
                            self.assertTrue(torch.equal(stacked.scores[i], layerwise.scores[i]))

    def test_group_heads_dim(self):
        x = torch.randn(3, 2, 8, 5)  # [L, B, Hq, n]
        per_layer = torch.stack([BaseKVCache._group_heads(t, 2) for t in x])
        self.assertTrue(torch.equal(BaseKVCache._group_heads(x, 2, dim=-2), per_layer))


if __name__ == "__main__":
    unittest.main()
