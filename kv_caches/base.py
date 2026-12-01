import torch
from transformers.cache_utils import DynamicCache

# Layer index meaning "every layer at once": after prefill the per-layer states are stacked into
# [L, B, Hkv, n] tensors, and `state[ALL_LAYERS]` is the whole stack. Hooks that index states by layer and
# use negative dims therefore run on one layer or on all layers with the same code.
ALL_LAYERS = slice(None)


class BaseKVCache:
    """Shared eviction loop for all KV cache methods.

    One instance is created per `generate` call and invoked after every forward step:
        cache(past_key_values, num_of_token, attentions, input_ids) -> DynamicCache

    The retained cache of each layer (per KV head) is laid out as
        [sink tokens] + [heavy tokens chosen by score] + [recent window]
    under a budget of int(num_of_token * (1 - ratio)) tokens, where `ratio` is the evicted fraction.

    Subclasses define how tokens are scored:
        prefill_scores(attn, mask)  attn [B, Hq, N, N] -> [B, Hq, N] (or None for no scores)
        update_scores(scores, attn) decode step; attn [B, Hq, 1, n] -> new scores [B, Hkv, n]
        new_token_score             initial score of a freshly generated token
        recent_window(budget)       size of the always-kept recent window
    Methods with extra per-token state can also override init_layer_state / decode_step /
    _choose_heavy and list that state in `aligned_state` so it is gathered on eviction.

    Decode runs on all layers at once: at batch size 1 the cost is dominated by kernel launches, and the
    per-layer loop launched every scoring op once per layer. After prefill, when every layer's state has the
    same shape, the per-layer lists are stacked ([L, B, Hkv, n] tensors, see `stacked`), and decode hooks get
    `idx = ALL_LAYERS`. Hooks must therefore use negative dims and write states through `_put`. Otherwise
    (layers of different lengths) decode falls back to the per-layer loop with the same hooks.
    """

    supports_online_prefill = True
    head_wise = True
    new_token_score = 0.0
    aligned_state = ("scores", "token_pos", "token_valid")  # per-layer [B, Hkv, n] lists gathered on eviction
    stacked_extra = ()  # other per-layer tensors stacked with aligned_state (not gathered on eviction)

    def __init__(self, layer_num, image_token_id, ratio=0.0, start_size=4, **kwargs):
        self.layer_num = layer_num
        self.image_token_id = image_token_id
        self.ratio = ratio
        self.start_size = start_size

        self.prefilled = False
        self.scores = [None] * layer_num  # [B, Hkv, n] float32, aligned with the cache
        self.token_pos = [None] * layer_num  # [B, Hkv, n] original position of each cached token
        self.token_valid = [None] * layer_num  # padding validity, aligned with each KV head
        self.is_visual = None  # [B, N_prompt] bool over original prompt positions
        self.stacked = False  # True once the per-layer states are stacked tensors (see class docstring)
        self._online_scores = None
        self._online_query_mask = None

    # ---------------------------------------------------------------- subclass hooks

    def prefill_scores(self, attn, query_mask=None):
        return None

    def update_scores(self, scores, attn):
        return scores

    def recent_window(self, budget):
        return 0

    def retention_counts(self, budget):
        num_sink = min(self.start_size, max(budget - 1, 0))
        num_recent = min(max(self.recent_window(budget), 1), budget - num_sink)
        return num_sink, num_recent

    def init_layer_state(self, idx, k, v, reduced):
        """Prefill: build per-token state of a layer from its reduced prefill attention."""
        bsz, num_kv_heads, seq_len, _ = k.shape
        if reduced is None:
            self.scores[idx] = torch.zeros(bsz, num_kv_heads, seq_len, device=k.device)
        else:
            self.scores[idx] = self._group_heads(reduced, num_kv_heads).to(k.device)

    def decode_step(self, idx, attn):
        """Decode: update scores after new tokens were appended. attn is None when unavailable.

        idx is a layer index, or ALL_LAYERS with attn [L, B, Hq, q, n] and states [L, B, Hkv, n].
        """
        if attn is not None:
            self._put("scores", idx, self.update_scores(self.scores[idx], attn))

    # ---------------------------------------------------------------- online prefill hooks
    # Called from the patched model forward so full N x N attention maps are reduced layer by layer.

    def begin_online_prefill(self, input_ids, attention_mask=None):
        if input_ids is not None:
            self.is_visual = input_ids == self.image_token_id
        self._online_scores = [None] * self.layer_num
        self._online_query_mask = attention_mask
        return True

    def collect_online_prefill_attention(self, layer_idx, attention):
        if self._online_scores is None or attention is None:
            return
        self._online_scores[layer_idx] = self._reduce_prefill(attention, self._online_query_mask)

    def finish_online_prefill(self):
        return {"online_prefill": True}

    def set_pending_attentions(self, attentions):
        self._pending_attentions = attentions

    def pop_pending_attentions(self):
        return self.__dict__.pop("_pending_attentions", None)

    # ---------------------------------------------------------------- main entry

    def __call__(self, past_key_values, num_of_token=None, attentions=None, input_ids=None, attention_mask=None):
        if past_key_values is None:
            return None
        budget = max(int(num_of_token * (1 - self.ratio) + 1e-6), 1)  # epsilon guards float error, e.g. 120 * 0.1
        if not self.prefilled:
            self.prefilled = True
            return self._prefill(past_key_values, budget, attentions, input_ids, attention_mask)
        return self._decode(past_key_values, budget, num_of_token, attentions, attention_mask)

    def _prefill(self, past_key_values, budget, attentions, input_ids, attention_mask=None):
        if input_ids is not None:
            self.is_visual = input_ids == self.image_token_id

        online = isinstance(attentions, dict) and attentions.get("online_prefill", False)
        if online:
            reduced = self._online_scores
            self._online_scores = None
            self._online_query_mask = None
        elif attentions is None:
            reduced = [None] * self.layer_num
        else:
            reduced = [self._reduce_prefill(a, attention_mask) if a is not None else None for a in attentions]

        new_cache = []
        for idx, (k, v) in enumerate(past_key_values):
            bsz, num_kv_heads, seq_len, _ = k.shape
            self.token_pos[idx] = torch.arange(seq_len, device=k.device).expand(bsz, num_kv_heads, -1)
            self.token_valid[idx] = self._valid_at_positions(attention_mask, self.token_pos[idx])
            self.init_layer_state(idx, k, v, reduced[idx])
            new_cache.append(self._evict(idx, k, v, budget))
        self._stack_states()
        return self._cache_with_metadata(new_cache)

    def _decode(self, past_key_values, budget, num_of_token, attentions, attention_mask=None):
        if not self.stacked:
            return self._decode_layerwise(past_key_values, budget, num_of_token, attentions, attention_mask)
        layers = [(k, v) for k, v in past_key_values]
        seq_len = layers[0][0].shape[-2]
        if any(k.shape[-2] != seq_len for k, _ in layers):
            raise RuntimeError("stacked KV states require every layer to hold the same number of tokens")
        self._append_new_tokens(seq_len, num_of_token, attention_mask)
        self.decode_step(ALL_LAYERS, self._stack_attentions(attentions))
        if seq_len <= budget:
            return self._cache_with_metadata([list(kv) for kv in layers])
        keep = self._select(self.scores, budget, self.token_valid, layer_idx=ALL_LAYERS)
        self._gather_states(ALL_LAYERS, keep)
        return self._cache_with_metadata([self._gather_kv(k, v, keep[i]) for i, (k, v) in enumerate(layers)])

    # ---------------------------------------------------------------- stacked (all-layer) helpers

    def _put(self, name, idx, value):
        """Store a state of one layer, or the whole stack when idx is ALL_LAYERS (its shape may change)."""
        if idx is ALL_LAYERS:
            setattr(self, name, value)
        else:
            getattr(self, name)[idx] = value

    def _can_stack(self):
        return True

    def _stack_states(self):
        """After prefill: stack per-layer states into [L, ...] tensors when every layer agrees in shape."""
        names = tuple(self.aligned_state) + tuple(self.stacked_extra)
        for name in names:
            layers = getattr(self, name)
            if not isinstance(layers, list) or any(t is None for t in layers):
                return
            if len({(tuple(t.shape), t.dtype, t.device) for t in layers}) != 1:
                return
        if not self._can_stack():
            return
        for name in names:
            setattr(self, name, torch.stack(getattr(self, name)))
        self.stacked = True

    def _append_new_tokens(self, seq_len, num_of_token, attention_mask, fill_names=()):
        """Extend the stacked position / validity / score states by the tokens appended since the last call.

        `fill_names` lists further aligned states to extend with zeros.
        """
        num_new = seq_len - self.scores.shape[-1]
        if num_new <= 0:
            return
        lead = self.scores.shape[:-1]  # (L, B, Hkv)
        device = self.scores.device
        new_pos = torch.arange(num_of_token - num_new, num_of_token, device=device).expand(*lead[1:], -1)
        new_valid = self._valid_at_positions(attention_mask, new_pos)
        self.token_pos = torch.cat([self.token_pos, new_pos.expand(*lead, -1)], dim=-1)
        self.token_valid = torch.cat([self.token_valid, new_valid.expand(*lead, -1)], dim=-1)
        self.scores = torch.cat([self.scores, self.scores.new_full((*lead, num_new), self.new_token_score)], dim=-1)
        for name in fill_names:
            state = getattr(self, name)
            setattr(self, name, torch.cat([state, state.new_zeros((*state.shape[:-1], num_new))], dim=-1))

    @staticmethod
    def _stack_attentions(attentions):
        """Per-layer [B, Hq, q, n] decode attention -> [L, B, Hq, q, n] float32, or None when unavailable."""
        if attentions is None or isinstance(attentions, dict) or any(a is None for a in attentions):
            return None
        return torch.stack(tuple(attentions)).float()

    def _gather_states(self, idx, keep):
        for name in self.aligned_state:
            self._put(name, idx, getattr(self, name)[idx].gather(-1, keep))

    @staticmethod
    def _gather_kv(k, v, keep):
        gather_idx = keep.unsqueeze(-1).expand(-1, -1, -1, k.shape[-1])
        return [k.gather(-2, gather_idx), v.gather(-2, gather_idx)]

    def _decode_layerwise(self, past_key_values, budget, num_of_token, attentions, attention_mask=None):
        new_cache = []
        for idx, (k, v) in enumerate(past_key_values):
            bsz, num_kv_heads, seq_len, _ = k.shape
            num_new = seq_len - self.scores[idx].shape[-1]
            new_scores = torch.full((bsz, num_kv_heads, num_new), self.new_token_score, device=k.device)
            new_pos = torch.arange(num_of_token - num_new, num_of_token, device=k.device).expand(bsz, num_kv_heads, -1)
            self.scores[idx] = torch.cat([self.scores[idx], new_scores], dim=-1)
            self.token_pos[idx] = torch.cat([self.token_pos[idx], new_pos], dim=-1)
            self.token_valid[idx] = torch.cat(
                [self.token_valid[idx], self._valid_at_positions(attention_mask, new_pos)], dim=-1
            )
            attn = None if attentions is None or attentions[idx] is None else attentions[idx].float()
            self.decode_step(idx, attn)
            new_cache.append(self._evict(idx, k, v, budget))
        return self._cache_with_metadata(new_cache)

    @staticmethod
    def _valid_at_positions(attention_mask, positions):
        if attention_mask is None:
            return torch.ones_like(positions, dtype=torch.bool)
        if attention_mask.ndim != 2:
            raise ValueError("KV eviction requires the original 2D padding mask")
        mask = attention_mask.to(device=positions.device, dtype=torch.bool)
        return mask[:, None, :].expand(-1, positions.shape[1], -1).gather(-1, positions)

    def _cache_with_metadata(self, layers):
        cache = DynamicCache(layers)
        cache.kv_token_pos = list(self.token_pos)
        cache.kv_token_valid = list(self.token_valid)
        return cache

    # ---------------------------------------------------------------- helpers

    def _reduce_prefill(self, attention, query_mask=None):
        if query_mask is not None:
            query_mask = query_mask.to(device=attention.device, dtype=torch.float32)
        scores = self.prefill_scores(attention.float(), query_mask)
        return None if scores is None else scores.to(torch.float32)

    @staticmethod
    def _group_heads(scores, num_kv_heads, dim=1):
        """Average the query heads sharing a KV head (GQA): Hq -> Hkv along `dim` ([B, Hq, ...] by default)."""
        dim = dim % scores.ndim
        num_q_heads = scores.shape[dim]
        if num_q_heads == num_kv_heads:
            return scores
        shape = (*scores.shape[:dim], num_kv_heads, num_q_heads // num_kv_heads, *scores.shape[dim + 1:])
        return scores.view(shape).mean(dim + 1)

    def _select(self, scores, budget, valid=None, layer_idx=None):
        """Indices to keep, [..., Hkv, budget] sorted ascending (scores [B, Hkv, n] or [L, B, Hkv, n])."""
        seq_len = scores.shape[-1]
        device = scores.device
        # Reserve a recent slot even when sinks would otherwise consume the budget.
        num_sink, num_recent = self.retention_counts(budget)
        if valid is None:
            valid = torch.ones_like(scores, dtype=torch.bool)
        sink = valid & (valid.long().cumsum(-1) <= num_sink)
        recent_rank = valid.flip(-1).long().cumsum(-1).flip(-1)
        selected = sink | (valid & (recent_rank <= num_recent))

        if budget > num_sink + num_recent:
            ranking = scores if self.head_wise else scores.mean(-2, keepdim=True).expand_as(scores)
            candidates = valid & ~selected
            remaining = budget - selected.sum(-1, keepdim=True)
            selected = selected | self._choose_heavy(ranking, candidates, remaining, layer_idx)
        # Rectangular batches may have fewer valid tokens than budget. Retain masked
        # padding only as filler, after every valid candidate has been considered.
        padding = ~valid
        remaining = budget - selected.sum(-1, keepdim=True)
        selected |= padding & (padding.long().cumsum(-1) <= remaining)
        indices = torch.arange(seq_len, device=device).expand_as(scores)
        return indices.masked_fill(~selected, seq_len).topk(budget, largest=False, sorted=True).values

    def _choose_heavy(self, ranking, candidates, remaining, layer_idx=None):
        """Mask of the `remaining` highest-ranked candidates per KV head."""
        return self._top_mask(ranking, candidates, remaining)

    @staticmethod
    def _top_mask(ranking, candidates, k):
        """Mask of the top-k candidates by ranking; k is an int or a [B, Hkv, 1] tensor."""
        order = ranking.masked_fill(~candidates, -float("inf")).argsort(dim=-1, descending=True, stable=True)
        ordered_valid = candidates.gather(-1, order)
        top = ordered_valid & (ordered_valid.long().cumsum(-1) <= k)
        return torch.zeros_like(candidates).scatter(-1, order, top)

    def _evict(self, idx, k, v, budget):
        if k.shape[-2] <= budget:
            return [k, v]
        keep = self._select(self.scores[idx], budget, self.token_valid[idx], layer_idx=idx)
        self._gather_states(idx, keep)
        return self._gather_kv(k, v, keep)

    def retained_visual_count(self, layer_idx):
        """Number of retained visual tokens per KV head of a layer, [B, Hkv]. Useful for analysis."""
        pos = self.token_pos[layer_idx]
        prompt_len = self.is_visual.shape[-1]
        in_prompt = pos < prompt_len
        visual = torch.gather(self.is_visual.to(pos.device).unsqueeze(1).expand(-1, pos.shape[1], -1), -1, pos.clamp(max=prompt_len - 1))
        return (visual & in_prompt).sum(-1)
