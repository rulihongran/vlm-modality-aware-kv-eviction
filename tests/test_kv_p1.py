"""P1 regressions. Run: python -m unittest discover -s tests -v"""

import gc
import types
import unittest
import weakref
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

from kv_caches import H2OCache, SnapKVCache, StreamingLLMCache
from utils import generate_patches
from utils.kv_attention import compressed_attention_mask
from utils.model_llama_patches import patch_llama
from utils.model_qwen2_patches import patch_qwen2
from utils.model_qwen_patches import patch_qwen3_vl
from utils.model_qwen2_5_vl_patches import patch_qwen2_5_vl


def tiny_llama():
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         pad_token_id=0, bos_token_id=1, eos_token_id=None)
    config._attn_implementation = "eager"
    patch_llama()
    return LlamaForCausalLM(config).eval()


def tiny_qwen3():
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
                         pad_token_id=0, bos_token_id=1, eos_token_id=None),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           out_hidden_size=32, deepstack_visual_indexes=[]),
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
        pad_token_id=0, eos_token_id=None,
    )
    config._attn_implementation = "eager"
    patch_qwen3_vl()
    return Qwen3VLForConditionalGeneration(config).eval()


def tiny_qwen2():
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         pad_token_id=0, bos_token_id=1, eos_token_id=None)
    config._attn_implementation = "eager"
    patch_qwen2()
    return Qwen2ForCausalLM(config).eval()


def tiny_qwen2_5():
    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
                         pad_token_id=0, bos_token_id=1, eos_token_id=None),
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                           out_hidden_size=32, fullatt_block_indexes=[0]),
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
        pad_token_id=0, eos_token_id=None,
    )
    config._attn_implementation = "eager"
    patch_qwen2_5_vl()
    return Qwen2_5_VLForConditionalGeneration(config).eval()


class KVSelectionTests(unittest.TestCase):
    def test_small_budgets_keep_latest_through_decode(self):
        for cls in (H2OCache, SnapKVCache, StreamingLLMCache):
            for budget in (1, 2, 4, 5):
                with self.subTest(method=cls.__name__, budget=budget):
                    method = cls(layer_num=1, image_token_id=99, ratio=1 - budget / 80)
                    key = torch.randn(1, 2, 80, 4)
                    cache = method([(key, key)], 80, (torch.rand(1, 4, 80, 80),))
                    self.assertEqual(cache.get_seq_length(), budget)
                    self.assertTrue((method.token_pos[0][..., -1] == 79).all())
                    for length in range(81, 84):
                        cache.update(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4), 0)
                        n = cache.get_seq_length()
                        cache = method(cache, length, (torch.rand(1, 4, 1, n),))
                        self.assertTrue((method.token_pos[0][..., -1] == length - 1).all())

    def test_sink_and_recent_use_valid_tokens_and_padding_only_fills(self):
        method = StreamingLLMCache(layer_num=1, image_token_id=99, ratio=.5)
        scores = torch.zeros(2, 2, 8)
        valid = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1]], dtype=torch.bool)
        valid = valid[:, None, :].expand(-1, 2, -1)
        keep = method._select(scores, 4, valid)
        self.assertEqual(keep[0, 0].tolist(), [4, 5, 6, 7])
        self.assertIn(7, keep[1, 0].tolist())
        self.assertTrue((keep.diff(dim=-1) > 0).all())

    def test_head_specific_padding_and_chunk_causality(self):
        cache = DynamicCache()
        cache.kv_token_pos = [torch.tensor([[[0, 1, 6, 7], [0, 4, 5, 7]]])]
        cache.kv_token_valid = [torch.tensor([[[0, 0, 1, 1], [0, 1, 1, 1]]], dtype=torch.bool)]
        mask = compressed_attention_mask(cache, 0, torch.zeros(1, 4, 2, 8), torch.tensor([8, 9]),
                                         torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]]))
        self.assertEqual((mask[0, 0, 0] == 0).tolist(), [False, False, True, True, True, False])
        self.assertEqual((mask[0, 2, 1] == 0).tolist(), [False, True, True, True, True, True])
        torch.testing.assert_close(mask[:, 0], mask[:, 1])
        torch.testing.assert_close(mask[:, 2], mask[:, 3])

    def test_padding_queries_do_not_contribute_to_prefill_scores(self):
        for cls in (H2OCache, SnapKVCache):
            with self.subTest(method=cls.__name__):
                method = cls(layer_num=1, image_token_id=99)
                attn = torch.rand(1, 4, 40, 40)
                mask = torch.tensor([[0] * 10 + [1] * 30])
                expected = attn.clone()
                expected[:, :, :10] = 0
                torch.testing.assert_close(method._reduce_prefill(attn, mask), method._reduce_prefill(expected))


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_online_scores_match_offline_without_retaining_full_attention(self):
        # Exercise real outer Qwen3-VL output-capture decorators, not a mock.
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3):
            for method_cls in (H2OCache, SnapKVCache, StreamingLLMCache):
                with self.subTest(model=make_model.__name__, method=method_cls.__name__):
                    model = make_model()
                    ids = torch.arange(1, 41).view(1, -1)
                    mask = torch.ones_like(ids)
                    mask[:, :4] = 0
                    reference = model(ids, attention_mask=mask, use_cache=True, output_attentions=True)
                    offline = method_cls(layer_num=2, image_token_id=60, ratio=.5)
                    offline(reference.past_key_values, 40, reference.attentions, ids, attention_mask=mask)
                    online = method_cls(layer_num=2, image_token_id=60, ratio=.5)
                    references = []
                    handles = []
                    for layer in model.model.layers if make_model in (tiny_llama, tiny_qwen2) else model.model.language_model.layers:
                        handles.append(layer.self_attn.register_forward_hook(
                            lambda module, args, output: references.append(weakref.ref(output[1]))))
                    result = model(ids, attention_mask=mask, use_cache=True, output_attentions=False,
                                   kv_cache_criteria=online, kv_input_ids=ids, kv_attention_mask=mask)
                    pending = online.pop_pending_attentions()
                    self.assertEqual(pending, {"online_prefill": True})
                    online(result.past_key_values, 40, pending, ids, attention_mask=mask)
                    for idx in range(2):
                        torch.testing.assert_close(online.scores[idx], offline.scores[idx])
                        torch.testing.assert_close(online.token_pos[idx], offline.token_pos[idx])
                    for handle in handles:
                        handle.remove()
                    gc.collect()
                    # Keep model outputs alive: a dangling full attention reference
                    # there would reproduce the outer-capture memory regression.
                    self.assertTrue(all(ref() is None for ref in references))

    @torch.no_grad()
    def test_padded_decode_matches_each_unpadded_sequence(self):
        # With all valid tokens fitting, eviction must discard padding and preserve
        # exactly the same context as each sequence run on its own.
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                ids = torch.tensor([[0, 0, 0, 0, 0, 0, 3, 4], [0, 0, 0, 0, 0, 5, 6, 7]])
                padding = (ids != 0).long()
                positions = (padding.cumsum(-1) - 1).clamp_min(0)
                prefill = model(ids, attention_mask=padding, position_ids=positions,
                                use_cache=True, output_attentions=True)
                method = H2OCache(layer_num=2, image_token_id=60, ratio=.5)
                cache = method(prefill.past_key_values, 8, prefill.attentions, ids, attention_mask=padding)
                for step in range(3):
                    next_ids = torch.full((2, 1), 8 + step)
                    padding = torch.cat([padding, torch.ones(2, 1, dtype=torch.long)], -1)
                    pos = (padding.sum(-1) - 1).view(2, 1)
                    result = model(next_ids, attention_mask=padding, position_ids=pos,
                                   past_key_values=cache, cache_position=torch.tensor([8 + step]),
                                   kv_attention_mask=padding, use_cache=True, output_attentions=True)
                    if step == 0:
                        for batch in range(2):
                            valid_ids = torch.cat([ids[batch, ids[batch] != 0], next_ids[batch]]).view(1, -1)
                            expected = model(valid_ids, use_cache=True).logits[:, -1]
                            torch.testing.assert_close(result.logits[batch:batch+1, -1], expected, atol=2e-6, rtol=2e-5)
                    cache = method(result.past_key_values, 9 + step, result.attentions, attention_mask=padding)
                    self.assertTrue((method.token_pos[0][..., -1] == 8 + step).all())

    @torch.no_grad()
    def test_generation_uses_online_prefill_and_decode_attentions(self):
        for make_model in (tiny_llama, tiny_qwen2, tiny_qwen3, tiny_qwen2_5):
            with self.subTest(model=make_model.__name__):
                model = make_model()
                model.generate = types.MethodType(generate_patches.generate, model)
                method = H2OCache(layer_num=2, image_token_id=60, ratio=.5)
                with patch.object(generate_patches, "get_kv_cache", return_value=method):
                    result = model.generate(torch.arange(1, 13).view(1, -1), max_new_tokens=3,
                                            do_sample=False, return_dict_in_generate=True)
                self.assertEqual(result.sequences.shape, (1, 15))
                self.assertEqual(result.past_key_values.get_seq_length(), 7)
                self.assertTrue((method.token_pos[0][..., -1] == 13).all())

    @torch.no_grad()
    def test_ratio_zero_matches_full_cache_generation(self):
        model = tiny_llama()
        model.generate = types.MethodType(generate_patches.generate, model)
        ids = torch.tensor([[0, 0, 3, 4, 5], [6, 7, 8, 9, 10]])
        mask = (ids != 0).long()
        with patch.object(generate_patches, "get_kv_cache", return_value=None):
            expected = model.generate(ids, attention_mask=mask, max_new_tokens=4, do_sample=False)
        with patch.object(generate_patches, "get_kv_cache", return_value=H2OCache(layer_num=2, image_token_id=60, ratio=0)):
            result = model.generate(ids, attention_mask=mask, max_new_tokens=4, do_sample=False)
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
