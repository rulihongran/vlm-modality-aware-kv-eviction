"""Modality-blind compression: no token eviction, including during decode."""

import copy
import os
import types
import unittest
from unittest.mock import patch

import torch

from kv_caches import get_kv_cache
from kv_caches.compress_only import CompressOnlyKVCache
from tests.test_dual_scored import IMG, prompt
from tests.test_kv_p1 import tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5
from utils import generate_patches


class CompressOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(9)

    def make_method(self, layers=1, ratio=.5, **kwargs):
        return CompressOnlyKVCache(layer_num=layers, image_token_id=IMG,
                                   ratio=ratio, svd="exact", **kwargs)

    def test_factory_selects_ablation_and_ignores_modality_options(self):
        with patch.dict(os.environ, {"MODEL_TYPE": "qwen-8B", "CE_TEXT_MIN": "9999",
                                     "CE_VISUAL_KEEP_RATIO": "0.01"}):
            method = get_kv_cache("compress_evict", .95)
        self.assertIsInstance(method, CompressOnlyKVCache)

    def test_modality_labels_and_attention_do_not_change_compression(self):
        ids = prompt()
        n = ids.shape[-1]
        states = [(torch.randn(1, 2, n, 8), torch.randn(1, 2, n, 8))]
        a, b = self.make_method(), self.make_method()
        ca = a(states, n, None, ids)
        cb = b(states, n, [torch.rand(1, 4, n, n)], torch.ones_like(ids))
        self.assertIsNone(a.is_visual)
        for x, y in zip(ca.layers[0].visual_states(), cb.layers[0].visual_states()):
            torch.testing.assert_close(x, y)
        self.assertEqual(ca.layers[0].num_visual, n)  # Historical field now counts ALL positions.
        self.assertEqual(ca.layers[0].keys.numel(), 0)
        self.assertEqual(ca.layers[0].keys.untyped_storage().nbytes(), 0)

    def test_every_valid_position_survives_prefill_and_decode_with_padding(self):
        batch, heads, length, dim = 2, 2, 64, 8
        states = [(torch.randn(batch, heads, length, dim), torch.randn(batch, heads, length, dim))]
        mask = torch.ones(batch, length, dtype=torch.long)
        mask[0, :8] = 0
        method = self.make_method()
        cache = method(states, length, None, None, attention_mask=mask)
        for step in range(5):
            current = length + step
            layer = cache.layers[0]
            budget = int(current * .5 + 1e-6)
            self.assertLessEqual(layer.stored_elements(), batch * budget * 2 * heads * dim)
            self.assertEqual(layer.keys.shape[-2], 0)
            for b, start in ((0, 8), (1, 0)):
                kept = cache.kv_token_pos[0][b, 0][cache.kv_token_valid[0][b, 0]]
                self.assertEqual(kept.tolist(), list(range(start, current)))
            mask = torch.cat([mask, torch.ones(batch, 1, dtype=mask.dtype)], -1)
            layer.update(torch.randn(batch, heads, 1, dim), torch.randn(batch, heads, 1, dim),
                         {"factor_attention": True})
            cache = method(cache, current + 1, None, None, attention_mask=mask)

    def test_high_pruning_and_explicit_ranks_fit_budget(self):
        length, width = 256, 32
        for rk, rv in ((None, None), (999, 1), (1, 999), (999, 999)):
            method = self.make_method(ratio=.95, rank_k=rk, rank_v=rv)
            k, v = torch.randn(1, 2, length, 16), torch.randn(1, 2, length, 16)
            cache = method([(k, v)], length, None, None)
            layer = cache.layers[0]
            self.assertEqual(layer.num_visual, length)
            self.assertLessEqual(layer.stored_elements(), int(length * .05 + 1e-6) * 2 * width)

    def test_impossible_budget_raises_instead_of_dropping_tokens(self):
        method = self.make_method(ratio=.95)
        with self.assertRaisesRegex(ValueError, "never evicts"):
            method([(torch.randn(1, 2, 32, 8), torch.randn(1, 2, 32, 8))], 32, None, None)

    @torch.no_grad()
    def test_factor_and_reconstruction_decode_agree_across_models(self):
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                ids = prompt()
                n = ids.shape[-1]
                prefill = model(ids, use_cache=True, output_attentions=True)
                method = self.make_method(layers=2)
                cache = method(prefill.past_key_values, n, None, ids)
                other, other_method = copy.deepcopy(cache), copy.deepcopy(method)
                token = prefill.logits[:, -1:].argmax(-1)
                for step in range(3):
                    for layer in other.layers:
                        layer.factor_attention = False
                    kwargs = dict(cache_position=torch.tensor([n + step]), use_cache=True)
                    a = model(token, past_key_values=cache, **kwargs)
                    b = model(token, past_key_values=other, **kwargs)
                    torch.testing.assert_close(a.logits, b.logits, atol=3e-5, rtol=3e-5)
                    cache = method(a.past_key_values, n + step + 1, None, ids)
                    other = other_method(b.past_key_values, n + step + 1, None, ids)
                    self.assertEqual(cache.layers[0].num_visual, n + step + 1)
                    token = a.logits[:, -1:].argmax(-1)

    @torch.no_grad()
    def test_online_generation_compresses_generated_tokens(self):
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                model.generate = types.MethodType(generate_patches.generate, model)
                ids = prompt()
                method = self.make_method(layers=2)
                with patch.object(generate_patches, "get_kv_cache", return_value=method):
                    result = model.generate(ids, max_new_tokens=4, do_sample=False,
                                            return_dict_in_generate=True)
                self.assertEqual(result.sequences.shape[-1], ids.shape[-1] + 4)
                layer = result.past_key_values.layers[0]
                self.assertEqual(layer.num_visual, ids.shape[-1] + 3)
                self.assertEqual(layer.keys.shape[-2], 0)
                self.assertIsNone(method.is_visual)

    @torch.no_grad()
    def test_zero_pruning_is_lossless(self):
        model = tiny_llama()
        ids = prompt()
        prefill = model(ids, use_cache=True)
        reference_cache = copy.deepcopy(prefill.past_key_values)
        method = self.make_method(layers=2, ratio=0)
        cache = method(prefill.past_key_values, ids.shape[-1], None, ids)
        token = prefill.logits[:, -1:].argmax(-1)
        for step in range(3):
            kwargs = dict(cache_position=torch.tensor([ids.shape[-1] + step]), use_cache=True)
            expected = model(token, past_key_values=reference_cache, **kwargs)
            actual = model(token, past_key_values=cache, **kwargs)
            torch.testing.assert_close(actual.logits, expected.logits)
            reference_cache = expected.past_key_values
            cache = method(actual.past_key_values, ids.shape[-1] + step + 1, None, ids)
            token = expected.logits[:, -1:].argmax(-1)


if __name__ == "__main__":
    unittest.main()
