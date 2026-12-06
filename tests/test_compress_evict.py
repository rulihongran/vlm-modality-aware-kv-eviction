"""CompressEvictKVCache. Run: python -m unittest discover -s tests -v"""

import types
import os
import unittest
from unittest.mock import patch

import torch

from kv_caches import CompressEvictKVCache
from tests.test_dual_scored import IMG, causal_attn, prompt
from tests.test_kv_p1 import tiny_llama, tiny_qwen2, tiny_qwen3
from utils import generate_patches


def kv(n, heads=2, dim=8):
    return torch.randn(1, heads, n, dim), torch.randn(1, heads, n, dim)


class CompressionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_high_pruning_reserves_text_without_exceeding_memory(self):
        ids = prompt(num_pre=4, grid=18, num_post=40)
        n = ids.shape[-1]
        for requested_rank in (None, 9999):
            method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.95,
                                         rank_k=requested_rank, rank_v=requested_rank)
            cache = method([kv(n, heads=8, dim=128)], n, None, ids)
            budget = int(n * .05 + 1e-6)
            self.assertGreaterEqual(cache.layers[0].keys.shape[-2], budget // 2)
            self.assertLessEqual(cache.layers[0].stored_elements(), budget * 2 * 8 * 128)

    def test_tiny_text_budgets_prioritize_recent_over_sinks(self):
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG)
        scores = torch.zeros(2, 2, 20)
        valid = torch.ones_like(scores, dtype=torch.bool)
        valid[0, :, :3] = False
        for budget in (1, 2, 4, 8):
            keep = method._select(scores, budget, valid)
            self.assertEqual(keep[0, 0].tolist(), list(range(20 - budget, 20)))

    def test_unaffordable_visual_factors_do_not_overflow_tiny_budget(self):
        ids = prompt()
        n = ids.shape[-1]
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=1 - 1 / n)
        cache = method([kv(n)], n, None, ids)
        self.assertEqual(cache.layers[0].num_visual, 0)
        self.assertEqual(cache.layers[0].keys.shape[-2], 1)
        self.assertEqual(method.token_pos[0][0, 0, -1], n - 1)

    def test_randomized_svd_preserves_rank_and_near_optimal_error(self):
        # A decaying spectrum exercises truncation (unlike the tiny full-rank cases).
        left, _ = torch.linalg.qr(torch.randn(2, 96, 64))
        right, _ = torch.linalg.qr(torch.randn(2, 64, 64))
        x = (left * torch.logspace(0, -3, 64)) @ right.transpose(-1, -2)
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG)
        exact = CompressEvictKVCache(layer_num=1, image_token_id=IMG, svd="exact")
        for rank in (4, 16, 32):
            with self.subTest(rank=rank):
                coef, basis = method._low_rank(x, rank)
                ref_coef, ref_basis = exact._low_rank(x, rank)
                self.assertEqual(coef.shape, (2, 96, rank))
                self.assertEqual(basis.shape, (2, rank, 64))
                err = torch.linalg.vector_norm(x - coef @ basis, dim=(-2, -1))
                best = torch.linalg.vector_norm(x - ref_coef @ ref_basis, dim=(-2, -1))
                self.assertTrue((err <= best * 1.03).all(), (err, best))

    def test_shared_layout_matches_independent_layers_with_padding(self):
        ids = torch.cat([prompt(), prompt()], dim=0)
        ids[1, 4:8] = 1  # Different visual counts in the batch.
        mask = torch.ones_like(ids)
        mask[0, :2] = 0
        n = ids.shape[-1]
        states = [(torch.randn(2, 2, n, 8), torch.randn(2, 2, n, 8)) for _ in range(3)]
        method = CompressEvictKVCache(layer_num=3, image_token_id=IMG, ratio=.5, svd="exact")
        with patch.object(method, "_padded_indices", wraps=method._padded_indices) as gather_indices:
            cache = method(states, n, None, ids, attention_mask=mask)
        self.assertEqual(gather_indices.call_count, 2)  # Once per modality, not per layer.
        for idx, state in enumerate(states):
            separate = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.5, svd="exact")
            reference = separate([state], n, None, ids, attention_mask=mask)
            for actual, expected in zip(cache.layers[idx].visual_states(), reference.layers[0].visual_states()):
                torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(cache.layers[idx].keys, reference.layers[0].keys)
            torch.testing.assert_close(cache.layers[idx].values, reference.layers[0].values)
            torch.testing.assert_close(cache.kv_token_pos[idx], reference.kv_token_pos[0])
            torch.testing.assert_close(cache.kv_token_valid[idx], reference.kv_token_valid[0])

    def test_low_rank_visual_is_reconstructed_exactly(self):
        ids = prompt(num_pre=4, grid=4, num_post=6)
        n = ids.shape[-1]
        k, v = kv(n)
        vis = ids[0] == IMG
        # Make visual keys / values rank 3 in the head-merged [Tv, Hkv * D] space.
        for x in (k, v):
            merged = torch.randn(int(vis.sum()), 3) @ torch.randn(3, 16)
            x[:, :, vis] = merged.view(-1, 2, 8).transpose(0, 1).unsqueeze(0)
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.5, rank_k=3, rank_v=3, visual_keep_ratio=1)
        cache = method([(k, v)], n, None, ids)
        vis_k, vis_v = cache.layers[0].visual_states()
        torch.testing.assert_close(vis_k, k[:, :, vis])
        torch.testing.assert_close(vis_v, v[:, :, vis])

    def test_all_visual_tokens_kept_and_memory_matches_budget(self):
        ids = prompt(num_pre=4, grid=6, num_post=20)
        n = ids.shape[-1]
        num_vis = int((ids == IMG).sum())
        for ratio in (.5, .7, .9):
            with self.subTest(ratio=ratio):
                method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=ratio, visual_keep_ratio=1)
                cache = method([kv(n)], n, None, ids)
                layer = cache.layers[0]
                budget = int(n * (1 - ratio) + 1e-6)
                self.assertEqual(layer.num_visual, num_vis)
                self.assertTrue((method.retained_visual_count(0) == num_vis).all())
                # Same memory as an eviction method keeping `budget` tokens (up to rounding of one token).
                self.assertLessEqual(layer.stored_elements(), (budget + 1) * 2 * 2 * 8)
                self.assertEqual(cache.kv_token_pos[0].shape[-1], layer.get_seq_length())

    def test_text_scores_split_by_query_modality(self):
        ids = prompt(num_pre=4, grid=4, num_post=6)
        n = ids.shape[-1]
        attn = causal_attn(4, n)
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=0.)
        method.is_visual = ids == IMG
        reduced = method.prefill_scores(attn)
        q_vis = (ids[0] == IMG).float()
        torch.testing.assert_close(reduced[..., 0], torch.einsum("bhqk,q->bhk", attn, q_vis))
        torch.testing.assert_close(reduced[..., 1], torch.einsum("bhqk,q->bhk", attn, 1 - q_vis))
        method([kv(n)], n, [attn], ids)
        # Text after the image is never seen by visual queries; text before it is seen by all 16.
        self.assertTrue((method.vis_cnt[0][..., :4] == 16).all())
        self.assertTrue((method.vis_cnt[0][..., 4:] == 0).all())
        self.assertTrue((method.txt_cnt[0][..., 0] == 10).all())

    def test_cross_ratio_weights_query_modalities(self):
        # Text keys 1 and 2 precede the image. Visual queries favour key 1, text queries favour key 2.
        ids = prompt(num_pre=4, grid=4, num_post=12)
        n = ids.shape[-1]
        logits = torch.zeros(1, 2, n, n)
        vis = (ids[0] == IMG).nonzero().squeeze(-1)
        logits[:, :, vis, 1] = 6.0
        logits[:, :, 20:, 2] = 6.0
        attn = logits.masked_fill(torch.ones(n, n).triu(1).bool(), -float("inf")).softmax(-1)
        for cross_ratio, high, low in ((1.0, 1, 2), (0.0, 2, 1)):
            with self.subTest(cross_ratio=cross_ratio):
                method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.5,
                                             cross_ratio=cross_ratio, recent_size=2)
                method([kv(n)], n, [attn], ids)
                scores = method.text_scores(0)
                pos = method.token_pos[0]
                at = lambda p: scores[pos == p]
                self.assertTrue((at(high) > at(low)).all())

    def test_text_gets_budget_left_by_visual_factors(self):
        ids = prompt(num_pre=4, grid=4, num_post=12)
        n = ids.shape[-1]
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.5, rank_k=1, rank_v=1, visual_keep_ratio=1)
        cache = method([kv(n)], n, [causal_attn(4, n)], ids)
        # 32 tokens -> budget 16; rank-1 visual factors cost ceil((16 + 16) * 2 / 32) = 2 tokens.
        self.assertEqual(method.visual_cost[0], 2)
        self.assertEqual(cache.layers[0].keys.shape[-2], 14)
        self.assertEqual(cache.layers[0].get_seq_length(), 30)

    def test_state_stays_aligned_through_decode(self):
        ids = prompt()
        n = ids.shape[-1]
        method = CompressEvictKVCache(layer_num=1, image_token_id=IMG, ratio=.6, visual_keep_ratio=1)
        cache = method([kv(n)], n, [causal_attn(4, n)], ids)
        for step in range(5):
            layer = cache.layers[0]
            length = n + step + 1
            k_new, v_new = torch.randn(1, 2, 1, 8), torch.randn(1, 2, 1, 8)
            full_k, _ = layer.update(k_new, v_new)
            attn = torch.randn(1, 4, 1, full_k.shape[-2]).softmax(-1)
            cache = method(cache, length, [attn], ids)
            layer = cache.layers[0]
            for name in method.aligned_state:
                self.assertEqual(getattr(method, name)[0].shape, layer.keys.shape[:-1])
            self.assertEqual(layer.num_visual, 16)
            self.assertEqual(layer.get_seq_length(), cache.kv_token_pos[0].shape[-1])
            self.assertEqual(layer.keys.shape[-2], method.text_budget(0, int(length * .4 + 1e-6)))
            self.assertTrue((method.token_pos[0][..., -1] == length - 1).all())


class CompressEvictIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_empty_cache_ab_preserves_generation(self):
        model = tiny_llama()
        model.generate = types.MethodType(generate_patches.generate, model)
        outputs = []
        for enabled in ("0", "1"):
            method = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5, svd="exact")
            with patch.dict(os.environ, {"KV_EMPTY_CACHE_EACH_STEP": enabled}), \
                    patch.object(generate_patches, "get_kv_cache", return_value=method), \
                    patch("torch.cuda.empty_cache") as empty:
                outputs.append(model.generate(prompt(), max_new_tokens=4, do_sample=False))
                self.assertEqual(empty.call_count, 4 if enabled == "1" else 0)
        torch.testing.assert_close(outputs[0], outputs[1])

    @torch.no_grad()
    def test_online_prefill_matches_offline(self):
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                ids = prompt()
                n = ids.shape[-1]
                mask = torch.ones_like(ids)
                mask[:, :2] = 0
                reference = model(ids, attention_mask=mask, use_cache=True, output_attentions=True)
                offline = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5)
                offline(reference.past_key_values, n, reference.attentions, ids, attention_mask=mask)
                online = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5)
                result = model(ids, attention_mask=mask, use_cache=True, output_attentions=False,
                               kv_cache_criteria=online, kv_input_ids=ids, kv_attention_mask=mask)
                online(result.past_key_values, n, online.pop_pending_attentions(), ids, attention_mask=mask)
                for idx in range(2):
                    for name in online.aligned_state:
                        torch.testing.assert_close(getattr(online, name)[idx], getattr(offline, name)[idx])

    @torch.no_grad()
    def test_full_rank_without_eviction_matches_full_cache(self):
        # Full rank is lossless; ratio=-1 doubles the budget so no text token is evicted.
        model = tiny_llama()
        ids = prompt()
        n = ids.shape[-1]
        out = model(ids, use_cache=True, output_attentions=True)
        method = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=-1., rank_k=10**6, rank_v=10**6)
        cache = method(out.past_key_values, n, out.attentions, ids)
        nxt = out.logits[:, -1:].argmax(-1)
        position = torch.tensor([n])
        expected = model(nxt, past_key_values=out.past_key_values, cache_position=position, use_cache=True)
        result = model(nxt, past_key_values=cache, cache_position=position, use_cache=True)
        torch.testing.assert_close(result.logits, expected.logits, atol=1e-4, rtol=1e-4)

    @torch.no_grad()
    def test_generation(self):
        for make_model in (tiny_llama, tiny_qwen2):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                model.generate = types.MethodType(generate_patches.generate, model)
                ids = prompt()
                method = CompressEvictKVCache(layer_num=2, image_token_id=IMG, ratio=.5)
                with patch.object(generate_patches, "get_kv_cache", return_value=method):
                    result = model.generate(ids, max_new_tokens=4, do_sample=False, return_dict_in_generate=True)
                layer = result.past_key_values.layers[0]
                self.assertEqual(layer.num_visual, 8)
                self.assertEqual(layer.keys.shape[-2], method.text_budget(0, int((ids.shape[-1] + 3) * .5)))
                self.assertTrue((method.token_pos[0][..., -1] == ids.shape[-1] + 2).all())


if __name__ == "__main__":
    unittest.main()
