"""DualScoredKVCache. Run: python -m unittest discover -s tests -v"""

import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from kv_caches import DualScoredKVCache
from tests.test_kv_p1 import tiny_llama, tiny_qwen2, tiny_qwen3
from utils import generate_patches

IMG = 60


def prompt(num_pre=4, grid=4, num_post=12):
    """[text prefix][grid x grid image][question]"""
    ids = torch.cat([torch.arange(1, num_pre + 1), torch.full((grid * grid,), IMG), torch.arange(10, 10 + num_post)])
    return ids.view(1, -1)


def causal_attn(heads, n, q=None):
    q = n if q is None else q
    logits = torch.randn(1, heads, q, n)
    if q > 1:
        logits = logits.masked_fill(torch.ones(q, n).triu(1).bool(), -float("inf"))
    return logits.softmax(-1)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_intra_inter_attention_split(self):
        ids = prompt()
        n = ids.shape[-1]
        attn = causal_attn(4, n)
        method = DualScoredKVCache(layer_num=1, image_token_id=IMG, ratio=0)
        key = torch.randn(1, 2, n, 8)
        method([(key, key)], n, (attn,), ids)
        vis = ids[0] == IMG
        received = attn.view(1, 2, 2, n, n).mean(2)  # GQA: average query heads per KV head
        from_vis = (received * vis.view(1, 1, n, 1)).sum(-2)
        from_txt = (received * (~vis).view(1, 1, n, 1)).sum(-2)
        torch.testing.assert_close(method.self_sum[0], torch.where(vis, from_vis, from_txt))
        torch.testing.assert_close(method.cross_sum[0], torch.where(vis, from_txt, from_vis))
        # Image key at position 4 is seen by the 16 image queries and 12 question queries.
        self.assertEqual(method.self_cnt[0][0, 0, 4].item(), 16)
        self.assertEqual(method.cross_cnt[0][0, 0, 4].item(), 12)
        # The first question token has no later visual queries.
        self.assertEqual(method.cross_cnt[0][0, 0, 20].item(), 0)

    def test_neighbor_mean_matches_brute_force(self):
        method = DualScoredKVCache(layer_num=1, image_token_id=IMG)
        x = torch.randn(2, 16, 5)
        got = method._neighbor_mean(x)
        for i in range(16):
            r, c = divmod(i, 4)
            nbrs = [rr * 4 + cc for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2)
                    if 0 <= rr < 4 and 0 <= cc < 4 and (rr, cc) != (r, c)]
            torch.testing.assert_close(got[:, i], x[:, nbrs].mean(1))
        x = torch.randn(2, 7, 5)  # not a square: 1D neighbours
        got = method._neighbor_mean(x)
        torch.testing.assert_close(got[:, 3], x[:, [2, 4]].mean(1))
        torch.testing.assert_close(got[:, 0], x[:, 1])

    def test_global_redundancy_is_mean_pairwise_cosine(self):
        ids = prompt()
        n = ids.shape[-1]
        key = torch.randn(1, 2, n, 8)
        method = DualScoredKVCache(layer_num=1, image_token_id=IMG, ratio=0, diversity_ref="global")
        method([(key, key)], n, (causal_attn(2, n),), ids)
        x = F.normalize(key[0, :, ids[0] == IMG], dim=-1)
        sim = x @ x.transpose(-1, -2)
        off_diag = (sim.sum((-1, -2)) - 16) / (16 * 15)
        torch.testing.assert_close(method.redundancy[0][0], off_diag.clamp(0, 1))

    def test_redundant_image_keeps_the_distinct_patch(self):
        ids = prompt()
        n = ids.shape[-1]
        key = torch.randn(1, 2, n, 8)
        flat = torch.randn(8)
        key[0, :, 4:20] = flat + 0.01 * torch.randn(2, 16, 8)  # near-uniform image
        key[0, :, 9] = -flat  # one distinct patch
        method = DualScoredKVCache(layer_num=1, image_token_id=IMG, ratio=0)
        method([(key, key)], n, (causal_attn(2, n),), ids)
        self.assertGreater(method.redundancy[0].min().item(), 0.5)
        self.assertTrue((method.div[0][0, :, 4:20].argmax(-1) == 5).all())  # position 9

    def test_text_recency_breaks_attention_ties(self):
        ids = torch.arange(1, 41).view(1, -1)  # text only
        attn = torch.full((1, 2, 40, 40), 1.0).tril()
        attn = attn / attn.sum(-1, keepdim=True)
        method = DualScoredKVCache(layer_num=1, image_token_id=IMG, ratio=0, recency_tau=4)
        key = torch.randn(1, 2, 40, 8)
        method([(key, key)], 40, (attn,), ids)
        scores = method.modality_scores(0)
        self.assertTrue((scores[..., 30:].diff(dim=-1) > 0).all())

    def test_visual_share_controls_modality_split(self):
        ids = prompt(num_pre=4, grid=6, num_post=20)
        n = ids.shape[-1]
        # Heavy budget 29: 36 visual candidates can fill it; 23 text candidates cannot, so the
        # remaining 6 slots go to visual tokens.
        for share, expect_visual in ((1.0, True), (0.0, False)):
            with self.subTest(share=share):
                method = DualScoredKVCache(layer_num=1, image_token_id=IMG, ratio=0.5, visual_share=share,
                                            start_size=0, recent_size=1)
                key = torch.randn(1, 2, n, 8)
                method([(key, key)], n, (causal_attn(2, n),), ids)
                vis = method.vis[0]
                heavy = method.token_pos[0][..., :-1]  # drop the recent slot
                is_vis = (ids[0][heavy] == IMG)
                if expect_visual:
                    self.assertTrue(is_vis.all())
                else:
                    self.assertTrue(((~is_vis).sum(-1) == 23).all())
                self.assertEqual(vis.shape, method.token_pos[0].shape)

    def test_state_stays_aligned_through_decode(self):
        ids = prompt()
        n = ids.shape[-1]
        method = DualScoredKVCache(layer_num=1, image_token_id=IMG, ratio=0.7)
        key = torch.randn(1, 2, n, 8)
        key[..., 0] = torch.arange(n).float()  # encode position to check the gather
        cache = method([(key, key)], n, (causal_attn(4, n),), ids)
        for length in range(n + 1, n + 10):
            new = torch.randn(1, 2, 1, 8)
            new[..., 0] = length - 1
            cache.update(new, new, 0)
            cache = method(cache, length, (causal_attn(4, cache.get_seq_length(), q=1),))
            k = cache.layers[0].keys
            self.assertEqual(k.shape[-2], int(length * 0.3 + 1e-6))
            torch.testing.assert_close(k[..., 0].long(), method.token_pos[0])
            for name in method.aligned_state:
                self.assertEqual(getattr(method, name)[0].shape, method.token_pos[0].shape, name)
            self.assertTrue((method.vis[0] == (ids[0][method.token_pos[0].clamp(max=n - 1)] == IMG)
                             & (method.token_pos[0] < n)).all())
            self.assertTrue((method.token_pos[0][..., -1] == length - 1).all())


class DualScoredIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(1)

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
                offline = DualScoredKVCache(layer_num=2, image_token_id=IMG, ratio=.5)
                offline(reference.past_key_values, n, reference.attentions, ids, attention_mask=mask)
                online = DualScoredKVCache(layer_num=2, image_token_id=IMG, ratio=.5)
                result = model(ids, attention_mask=mask, use_cache=True, output_attentions=False,
                               kv_cache_criteria=online, kv_input_ids=ids, kv_attention_mask=mask)
                online(result.past_key_values, n, online.pop_pending_attentions(), ids, attention_mask=mask)
                for idx in range(2):
                    for name in online.aligned_state:
                        torch.testing.assert_close(getattr(online, name)[idx], getattr(offline, name)[idx])

    @torch.no_grad()
    def test_generation(self):
        model = tiny_llama()
        model.generate = types.MethodType(generate_patches.generate, model)
        ids = prompt()
        with patch.object(generate_patches, "get_kv_cache", return_value=None):
            expected = model.generate(ids, max_new_tokens=4, do_sample=False)
        method = DualScoredKVCache(layer_num=2, image_token_id=IMG, ratio=0)
        with patch.object(generate_patches, "get_kv_cache", return_value=method):
            result = model.generate(ids, max_new_tokens=4, do_sample=False)
        torch.testing.assert_close(result, expected)
        method = DualScoredKVCache(layer_num=2, image_token_id=IMG, ratio=.5)
        with patch.object(generate_patches, "get_kv_cache", return_value=method):
            result = model.generate(ids, max_new_tokens=4, do_sample=False, return_dict_in_generate=True)
        self.assertEqual(result.past_key_values.get_seq_length(), int((ids.shape[-1] + 3) * .5))
        self.assertTrue((method.token_pos[0][..., -1] == ids.shape[-1] + 2).all())


if __name__ == "__main__":
    unittest.main()
