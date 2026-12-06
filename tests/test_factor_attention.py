"""Compare factor attention with independently reconstructed dense attention."""

import copy
import types
import unittest
from unittest.mock import patch

import torch

from kv_caches import CompressEvictKVCache
from kv_caches.compress_evict import LowRankVisualLayer
from tests.test_dual_scored import IMG, prompt
from tests.test_kv_p1 import tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5
from utils.kv_attention import compressed_attention_mask, factorized_visual_attention
from utils import generate_patches


class FactorAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matches_dense_gqa_with_padding_and_chunk_causality(self):
        for dtype, tolerance in ((torch.float32, 2e-5), (torch.float16, 1e-2), (torch.bfloat16, 6e-2)):
            for groups in (1, 3):
                with self.subTest(dtype=dtype, groups=groups):
                    torch.manual_seed(19)
                    batch, kv_heads, queries, dim, visual, text = 2, 2, 2, 8, 7, 5
                    q = torch.randn(batch, kv_heads * groups, queries, dim).to(dtype)
                    k, v = (torch.randn(batch, kv_heads, text, dim).to(dtype) for _ in range(2))
                    factors = [(torch.randn(batch, visual, rank).to(dtype),
                                torch.randn(batch, rank, kv_heads * dim).to(dtype)) for rank in (3, 4)]
                    layer = LowRankVisualLayer(k, v, *factors)
                    vk, vv = layer.visual_states()
                    full_k = torch.cat([vk, k], dim=-2).repeat_interleave(groups, dim=1)
                    full_v = torch.cat([vv, v], dim=-2).repeat_interleave(groups, dim=1)
                    mask = torch.zeros(batch, kv_heads * groups, queries, visual + text, dtype=dtype)
                    mask[0, :groups, :, 1] = torch.finfo(dtype).min  # Per-KV-head padding.
                    mask[:, :, 0, -1] = torch.finfo(dtype).min  # Future token in the chunk.
                    scale = dim ** -0.5
                    ref_weights = ((q @ full_k.transpose(-1, -2)) * scale + mask).softmax(
                        -1, dtype=torch.float32).to(dtype)
                    expected = (ref_weights @ full_v).transpose(1, 2).contiguous()
                    actual, weights = factorized_visual_attention(q, k, v, *factors, mask, scale)
                    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                    torch.testing.assert_close(weights, ref_weights, atol=tolerance, rtol=tolerance)
                    self.assertEqual(weights[0, 0, 0, 1], 0)
                    self.assertEqual(weights[0, 0, 0, -1], 0)

    def test_selection_keeps_relevant_patch_and_coverage(self):
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.5,
                                     visual_keep_ratio=.5, visual_coverage=.5)
        indices = torch.arange(4, 20).unsqueeze(0)
        valid = torch.ones_like(indices, dtype=torch.bool)
        ids = prompt(num_pre=4, grid=4, num_post=12)
        reduced = torch.zeros(1, 4, ids.shape[-1], 2)
        reduced[:, :, 5, 1] = 10  # A small but highly question-relevant region.
        chosen, ok = method._select_visual(indices, valid, reduced,
                                           torch.ones_like(ids, dtype=torch.bool), ids == IMG)
        self.assertEqual(chosen.shape[-1], 8)
        self.assertIn(5, chosen[0].tolist())
        for position in (6, 10, 14, 18):
            self.assertIn(position, chosen[0].tolist())
        self.assertTrue(ok.all())
        self.assertTrue((chosen.diff(dim=-1) > 0).all())

    def test_padded_selection_preserves_metadata_and_budget_through_decode(self):
        ids = prompt(num_pre=4, grid=4, num_post=12).repeat(2, 1)
        ids[1, 4:16] = 1  # Second row has only four image tokens.
        n = ids.shape[-1]
        mask = torch.ones_like(ids)
        mask[0, :2] = 0
        states = [(torch.randn(2, 2, n, 8), torch.randn(2, 2, n, 8))]
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.5, svd="exact")
        cache = method(states, n, None, ids, attention_mask=mask)
        self.assertEqual(cache.layers[0].num_visual, 8)
        self.assertEqual(method.vis_valid[0][1, 0].sum(), 4)
        self.assertTrue((method.vis_pos[0][1, 0, :4] == torch.arange(16, 20)).all())
        for step in range(3):
            length = n + step + 1
            mask = torch.cat([mask, torch.ones(2, 1, dtype=mask.dtype)], -1)
            layer = cache.layers[0]
            with patch.object(layer, "visual_states", side_effect=AssertionError("reconstructed KV")):
                layer.update(torch.randn(2, 2, 1, 8), torch.randn(2, 2, 1, 8), {"factor_attention": True})
                q = torch.randn(2, 4, 1, 8)
                attn_mask = compressed_attention_mask(cache, 0, q, torch.tensor([length - 1]), mask)
                _, weights = layer.attention_forward(type("Module", (), {"training": False})(),
                                                     q, layer.keys, layer.values, attn_mask, 8 ** -.5)
            cache = method(cache, length, [weights], ids, attention_mask=mask)
            budget = int(length * .5 + 1e-6)
            self.assertLessEqual(layer.stored_elements(), ids.shape[0] * budget * 2 * 2 * 8)
            self.assertEqual(cache.kv_token_pos[0].shape[-1], layer.get_seq_length())
            self.assertTrue((method.token_pos[0][..., -1] == length - 1).all())

    @torch.no_grad()
    def test_models_match_reconstruction_over_multiple_decode_steps(self):
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5):
            with self.subTest(model=make_model.__name__):
                torch.manual_seed(23)
                model = make_model()
                ids = prompt()
                n = ids.shape[-1]
                prefill = model(ids, use_cache=True, output_attentions=True)
                method = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5, svd="exact")
                factor_cache = method(prefill.past_key_values, n, prefill.attentions, ids)
                dense_cache, dense_method = copy.deepcopy(factor_cache), copy.deepcopy(method)
                for layer in dense_cache.layers:
                    layer.factor_attention = False
                token = prefill.logits[:, -1:].argmax(-1)
                for step in range(3):
                    position = torch.tensor([n + step])
                    dense = model(token, past_key_values=dense_cache, cache_position=position,
                                  use_cache=True, output_attentions=True)
                    with patch.object(LowRankVisualLayer, "visual_states",
                                      side_effect=AssertionError("factor path reconstructed visual KV")):
                        factor = model(token, past_key_values=factor_cache, cache_position=position,
                                       use_cache=True, output_attentions=True)
                    torch.testing.assert_close(factor.logits, dense.logits, atol=2e-5, rtol=2e-5)
                    factor_cache = method(factor.past_key_values, n + step + 1, factor.attentions, ids)
                    dense_cache = dense_method(dense.past_key_values, n + step + 1, dense.attentions, ids)
                    for a, b in zip(method.token_pos, dense_method.token_pos):
                        torch.testing.assert_close(a, b)
                    token = dense.logits[:, -1:].argmax(-1)

    @torch.no_grad()
    def test_generation_with_all_four_changes(self):
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                model.generate = types.MethodType(generate_patches.generate, model)
                method = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5, svd="exact")
                ids = prompt()
                with patch.object(generate_patches, "get_kv_cache", return_value=method), \
                        patch.object(LowRankVisualLayer, "visual_states",
                                     side_effect=AssertionError("reconstructed during generation")):
                    out = model.generate(ids, max_new_tokens=4, do_sample=False, return_dict_in_generate=True)
                self.assertEqual(out.sequences.shape[-1], ids.shape[-1] + 4)
                self.assertEqual(out.past_key_values.layers[0].num_visual, 8)
                self.assertTrue((method.token_pos[0][..., -1] == ids.shape[-1] + 2).all())

    @torch.no_grad()
    def test_non_eager_backend_falls_back_to_reconstruction(self):
        model = tiny_llama()
        ids = prompt()
        prefill = model(ids, use_cache=True, output_attentions=True)
        method = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5, svd="exact")
        cache = method(prefill.past_key_values, ids.shape[-1], prefill.attentions, ids)
        model.config._attn_implementation = "sdpa"
        layer = cache.layers[0]
        with patch.object(layer, "visual_states", wraps=layer.visual_states) as reconstruct:
            out = model(torch.tensor([[2]]), past_key_values=cache,
                        cache_position=torch.tensor([ids.shape[-1]]), use_cache=True)
        self.assertEqual(reconstruct.call_count, 1)
        self.assertTrue(torch.isfinite(out.logits).all())


if __name__ == "__main__":
    unittest.main()
