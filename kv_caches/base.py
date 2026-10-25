import torch
from transformers.cache_utils import DynamicCache


class BaseKVCache:
    """Shared eviction loop for all KV cache methods.

    One instance is created per `generate` call and invoked after every forward step:
        cache(past_key_values, num_of_token, attentions, input_ids) -> DynamicCache

    The retained cache of each layer (per KV head) is laid out as
        [sink tokens] + [heavy tokens chosen by score] + [recent window]
    under a budget of int(num_of_token * (1 - ratio)) tokens, where `ratio` is the evicted fraction.

    Subclasses define how tokens are scored:
        prefill_scores(attn)        attn [B, Hq, N, N] -> [B, Hq, N] (or None for no scores)
        update_scores(scores, attn) decode step; attn [B, Hq, 1, n] -> new scores [B, Hkv, n]
        new_token_score             initial score of a freshly generated token
        recent_window(budget)       size of the always-kept recent window
    """

    supports_online_prefill = True
    head_wise = True
    new_token_score = 0.0

    def __init__(self, layer_num, image_token_id, ratio=0.0, start_size=4, **kwargs):
        self.layer_num = layer_num
        self.image_token_id = image_token_id
        self.ratio = ratio
        self.start_size = start_size

        self.prefilled = False
        self.scores = [None] * layer_num  # [B, Hkv, n] float32, aligned with the cache
        self.token_pos = [None] * layer_num  # [B, Hkv, n] original position of each cached token
        self.is_visual = None  # [B, N_prompt] bool over original prompt positions
        self._online_scores = None

    # ---------------------------------------------------------------- subclass hooks

    def prefill_scores(self, attn):
        return None

    def update_scores(self, scores, attn):
        return scores

    def recent_window(self, budget):
        return 0

    # ---------------------------------------------------------------- online prefill hooks
    # Called from the patched model forward so full N x N attention maps are reduced layer by layer.

    def begin_online_prefill(self, input_ids):
        self._online_scores = [None] * self.layer_num
        return True

    def collect_online_prefill_attention(self, layer_idx, attention):
        if self._online_scores is None or attention is None:
            return
        self._online_scores[layer_idx] = self._reduce_prefill(attention)

    def finish_online_prefill(self):
        return {"online_prefill": True}

    def set_pending_attentions(self, attentions):
        self._pending_attentions = attentions

    def pop_pending_attentions(self):
        return self.__dict__.pop("_pending_attentions", None)

    # ---------------------------------------------------------------- main entry

    def __call__(self, past_key_values, num_of_token=None, attentions=None, input_ids=None):
        if past_key_values is None:
            return None
        budget = max(int(num_of_token * (1 - self.ratio) + 1e-6), 1)  # epsilon guards float error, e.g. 120 * 0.1
        if not self.prefilled:
            self.prefilled = True
            return self._prefill(past_key_values, budget, attentions, input_ids)
        return self._decode(past_key_values, budget, num_of_token, attentions)

    def _prefill(self, past_key_values, budget, attentions, input_ids):
        if input_ids is not None:
            self.is_visual = input_ids == self.image_token_id

        online = isinstance(attentions, dict) and attentions.get("online_prefill", False)
        if online:
            reduced = self._online_scores
            self._online_scores = None
        elif attentions is None:
            reduced = [None] * self.layer_num
        else:
            reduced = [self._reduce_prefill(a) if a is not None else None for a in attentions]

        new_cache = []
        for idx, (k, v) in enumerate(past_key_values):
            bsz, num_kv_heads, seq_len, _ = k.shape
            if reduced[idx] is None:
                self.scores[idx] = torch.zeros(bsz, num_kv_heads, seq_len, device=k.device)
            else:
                self.scores[idx] = self._group_heads(reduced[idx], num_kv_heads).to(k.device)
            self.token_pos[idx] = torch.arange(seq_len, device=k.device).expand(bsz, num_kv_heads, -1)
            new_cache.append(self._evict(idx, k, v, budget))
        return DynamicCache(new_cache)

    def _decode(self, past_key_values, budget, num_of_token, attentions):
        new_cache = []
        for idx, (k, v) in enumerate(past_key_values):
            bsz, num_kv_heads, seq_len, _ = k.shape
            num_new = seq_len - self.scores[idx].shape[-1]
            new_scores = torch.full((bsz, num_kv_heads, num_new), self.new_token_score, device=k.device)
            new_pos = torch.arange(num_of_token - num_new, num_of_token, device=k.device).expand(bsz, num_kv_heads, -1)
            self.scores[idx] = torch.cat([self.scores[idx], new_scores], dim=-1)
            self.token_pos[idx] = torch.cat([self.token_pos[idx], new_pos], dim=-1)
            if attentions is not None and attentions[idx] is not None:
                attn = attentions[idx].float()
                self.scores[idx] = self.update_scores(self.scores[idx], attn)
            new_cache.append(self._evict(idx, k, v, budget))
        return DynamicCache(new_cache)

    # ---------------------------------------------------------------- helpers

    def _reduce_prefill(self, attention):
        scores = self.prefill_scores(attention.float())
        return None if scores is None else scores.to(torch.float32)

    @staticmethod
    def _group_heads(scores, num_kv_heads):
        """[B, Hq, ...] -> [B, Hkv, ...] by averaging the query heads sharing a KV head (GQA)."""
        bsz, num_q_heads = scores.shape[:2]
        if num_q_heads == num_kv_heads:
            return scores
        return scores.view(bsz, num_kv_heads, num_q_heads // num_kv_heads, *scores.shape[2:]).mean(2)

    def _select(self, scores, budget):
        """Indices to keep, [B, Hkv, budget] sorted ascending."""
        bsz, num_kv_heads, seq_len = scores.shape
        device = scores.device
        num_sink = min(self.start_size, budget)
        num_recent = min(self.recent_window(budget), budget - num_sink)
        num_heavy = budget - num_sink - num_recent

        sink = torch.arange(num_sink, device=device).expand(bsz, num_kv_heads, -1)
        recent = torch.arange(seq_len - num_recent, seq_len, device=device).expand(bsz, num_kv_heads, -1)
        parts = [sink]
        if num_heavy > 0:
            middle = scores[..., num_sink : seq_len - num_recent]
            if not self.head_wise:
                middle = middle.mean(1, keepdim=True).expand(-1, num_kv_heads, -1)
            parts.append(middle.topk(num_heavy, dim=-1).indices + num_sink)
        parts.append(recent)
        return torch.cat(parts, dim=-1).sort(dim=-1).values

    def _evict(self, idx, k, v, budget):
        if k.shape[-2] <= budget:
            return [k, v]
        keep = self._select(self.scores[idx], budget)
        self.scores[idx] = self.scores[idx].gather(-1, keep)
        self.token_pos[idx] = self.token_pos[idx].gather(-1, keep)
        gather_idx = keep.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
        return [k.gather(-2, gather_idx), v.gather(-2, gather_idx)]

    def retained_visual_count(self, layer_idx):
        """Number of retained visual tokens per KV head of a layer, [B, Hkv]. Useful for analysis."""
        pos = self.token_pos[layer_idx]
        prompt_len = self.is_visual.shape[-1]
        in_prompt = pos < prompt_len
        visual = torch.gather(self.is_visual.to(pos.device).unsqueeze(1).expand(-1, pos.shape[1], -1), -1, pos.clamp(max=prompt_len - 1))
        return (visual & in_prompt).sum(-1)
