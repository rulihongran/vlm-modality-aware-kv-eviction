import math

import torch
import torch.nn.functional as F

from .base import BaseKVCache

EPS = 1e-6


def _masked_mean(x, mask):
    """Mean of x over the last dim where mask is set, keepdim. Zero when the mask is empty."""
    mask = mask.to(x.dtype)
    return (x * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(min=1)


def _mean_normalize(x, mask):
    return x / (_masked_mean(x, mask) + EPS)


def _min_max(x, mask):
    lo = x.masked_fill(~mask, float("inf")).amin(-1, keepdim=True)
    hi = x.masked_fill(~mask, -float("inf")).amax(-1, keepdim=True)
    return torch.where(mask, (x - lo) / (hi - lo + EPS), torch.zeros_like(x))


class DualScoredKVCache(BaseKVCache):
    """Modality-specific importance scoring.

    Attention (CSP, Pei et al., 2024): each key's attention is split into intra-modality attention (from
    queries of its own modality) and inter-modality attention (from the other modality). The two follow
    different distributions, so each is averaged over the queries that can see the key, normalized within
    its key modality, and mixed with `cross_ratio`.

    Visual tokens (MixKV, Liu et al., 2026, restricted to visual tokens): importance = attention + scaled
    value norm; diversity = negative cosine similarity of the key to a reference (the mean key of its
    spatial neighbours by default, or the global visual mean as in MixKV). Per KV head, the visual
    redundancy r in [0, 1] mixes them: (1 - r) * importance + r * diversity.

    Text tokens: attention + `recency_weight` * exp(-age / recency_tau), scaled to the attention magnitude.

    Visual and text scores are mean-normalized within their modality and ranked jointly, or the heavy
    budget is split by a fixed `visual_share`.
    """

    def __init__(
        self,
        cross_ratio=0.5,
        vnorm_weight=1.0,
        diversity=True,
        diversity_ref="local",
        neighbor_radius=1,
        visual_grid=None,
        recency_weight=1.0,
        recency_tau=32.0,
        visual_share=None,
        recent_size=8,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cross_ratio = cross_ratio
        self.vnorm_weight = vnorm_weight
        self.diversity = diversity
        self.diversity_ref = diversity_ref
        self.neighbor_radius = neighbor_radius
        self.visual_grid = visual_grid  # (h, w) or None to infer square grids
        self.recency_weight = recency_weight
        self.recency_tau = recency_tau
        self.visual_share = visual_share  # None: joint ranking of normalized scores
        self.recent_size = recent_size

        layers = [None] * self.layer_num
        self.vis, self.self_sum, self.self_cnt, self.cross_sum, self.cross_cnt, self.vnorm, self.div = (
            list(layers) for _ in range(7)
        )
        self.redundancy = list(layers)  # [B, Hkv], fixed after prefill
        self.aligned_state = BaseKVCache.aligned_state + self.modality_state
        self.stacked_extra = ("redundancy",)

    modality_state = ("vis", "self_sum", "self_cnt", "cross_sum", "cross_cnt", "vnorm", "div")

    def recent_window(self, budget):
        return self.recent_size

    # ---------------------------------------------------------------- prefill

    def _ensure_modality(self, bsz, seq_len, device):
        # Without input_ids every token is treated as text.
        if self.is_visual is None:
            self.is_visual = torch.zeros(bsz, seq_len, dtype=torch.bool, device=device)

    def prefill_scores(self, attn, query_mask=None):
        """[B, Hq, N, N] -> [B, Hq, N, 2]: attention each key receives from visual / text queries."""
        self._ensure_modality(attn.shape[0], attn.shape[-1], attn.device)
        q_vis = self.is_visual.to(device=attn.device, dtype=attn.dtype)
        q_txt = 1 - q_vis
        if query_mask is not None:
            q_vis, q_txt = q_vis * query_mask, q_txt * query_mask
        from_vis = torch.einsum("bhqk,bq->bhk", attn, q_vis)
        from_txt = torch.einsum("bhqk,bq->bhk", attn, q_txt)
        return torch.stack([from_vis, from_txt], dim=-1)

    def init_layer_state(self, idx, k, v, reduced):
        bsz, num_kv_heads, seq_len, _ = k.shape
        device = k.device
        self._ensure_modality(bsz, seq_len, device)
        valid = self.token_valid[idx]
        vis = self.is_visual.to(device)[:, None, :].expand(bsz, num_kv_heads, -1)
        self.vis[idx] = vis
        self.scores[idx] = torch.zeros(bsz, num_kv_heads, seq_len, device=device)

        if reduced is None:
            from_vis = from_txt = torch.zeros(bsz, num_kv_heads, seq_len, device=device)
        else:
            reduced = self._group_heads(reduced, num_kv_heads).to(device)
            from_vis, from_txt = reduced[..., 0], reduced[..., 1]
        # Causal: key j is seen by the valid queries at positions >= j.
        q_valid = valid[:, 0, :]
        q_vis = (self.is_visual.to(device) & q_valid).float()
        cnt_vis = q_vis.flip(-1).cumsum(-1).flip(-1)[:, None, :].expand_as(vis)
        cnt_txt = (q_valid.float() - q_vis).flip(-1).cumsum(-1).flip(-1)[:, None, :].expand_as(vis)
        self.self_sum[idx] = torch.where(vis, from_vis, from_txt)
        self.self_cnt[idx] = torch.where(vis, cnt_vis, cnt_txt)
        self.cross_sum[idx] = torch.where(vis, from_txt, from_vis)
        self.cross_cnt[idx] = torch.where(vis, cnt_txt, cnt_vis)

        vis_valid = vis & valid
        self.vnorm[idx] = _min_max(v.float().norm(dim=-1), vis_valid)
        div, red = self._diversity(k, vis_valid)
        self.div[idx], self.redundancy[idx] = div, red

    # ---------------------------------------------------------------- diversity (MixKV)

    def _diversity(self, k, vis_valid):
        """Per-token diversity in [0, 1] (0 for text) and per-head visual redundancy [B, Hkv]."""
        bsz, num_kv_heads, seq_len, _ = k.shape
        div = torch.zeros(bsz, num_kv_heads, seq_len, device=k.device)
        red = torch.zeros(bsz, num_kv_heads, device=k.device)
        if not self.diversity:
            return div, red
        keys = F.normalize(k.float(), dim=-1)
        for b in range(bsz):
            positions = vis_valid[b, 0].nonzero().squeeze(-1)
            num_vis = positions.numel()
            if num_vis < 2:
                continue
            if self.diversity_ref == "global":
                x = keys[b][:, positions]  # [H, Nv, D]
                mean = x.mean(1, keepdim=True)
                div[b][:, positions] = -(x * mean).sum(-1)
                # Off-diagonal mean pairwise cosine similarity, in linear time (MixKV Eq. 4).
                red[b] = (num_vis**2 * mean.squeeze(1).pow(2).sum(-1) - num_vis) / (num_vis * (num_vis - 1))
            else:
                sims = []
                for start, end in self._visual_runs(positions):
                    x = keys[b, :, start:end]
                    sim = F.cosine_similarity(x, self._neighbor_mean(x), dim=-1)
                    div[b, :, start:end] = -sim
                    sims.append(sim)
                red[b] = torch.cat(sims, dim=-1).mean(-1)
        return _min_max(div, vis_valid), red.clamp(0, 1)

    @staticmethod
    def _visual_runs(positions):
        """Contiguous [start, end) spans of visual positions, one per image (or frame)."""
        breaks = (positions.diff() != 1).nonzero().squeeze(-1) + 1
        bounds = [0] + breaks.tolist() + [positions.numel()]
        return [(positions[s].item(), positions[e - 1].item() + 1) for s, e in zip(bounds[:-1], bounds[1:])]

    def _grid(self, length):
        if self.visual_grid is not None and self.visual_grid[0] * self.visual_grid[1] == length:
            return self.visual_grid
        side = math.isqrt(length)
        return (side, side) if side * side == length else None

    def _neighbor_mean(self, x):
        """Mean key of each token's spatial neighbours, excluding itself. x: [H, L, D].

        Uses a (2r+1)^2 window on the image grid when it is known (square images or `visual_grid`),
        otherwise a (2r+1) window along the sequence.
        """
        num_heads, length, dim = x.shape
        size, pad = 2 * self.neighbor_radius + 1, self.neighbor_radius
        grid = self._grid(length)
        if grid is not None:
            y = x.transpose(1, 2).reshape(num_heads, dim, *grid)
            ones = torch.ones(1, 1, *grid, device=x.device)
            total = F.avg_pool2d(y, size, stride=1, padding=pad) * size**2
            count = F.avg_pool2d(ones, size, stride=1, padding=pad) * size**2
        else:
            y = x.transpose(1, 2)
            ones = torch.ones(1, 1, length, device=x.device)
            total = F.avg_pool1d(y, size, stride=1, padding=pad) * size
            count = F.avg_pool1d(ones, size, stride=1, padding=pad) * size
        mean = (total - y) / (count - 1).clamp(min=1)
        return mean.reshape(num_heads, dim, length).transpose(1, 2)

    # ---------------------------------------------------------------- decode

    def decode_step(self, idx, attn):
        """One layer (states [B, Hkv, n], attn [B, Hq, q, n]) or ALL_LAYERS (states [L, ...], attn [L, ...])."""
        seq_len = self.token_pos[idx].shape[-1]
        num_new = seq_len - self.vis[idx].shape[-1]
        if num_new > 0:
            for name in self.modality_state:
                state = getattr(self, name)[idx]
                self._put(name, idx, torch.cat([state, state.new_zeros((*state.shape[:-1], num_new))], dim=-1))
        if attn is None:
            return
        # Generated tokens are text queries: intra-modality for text keys, inter-modality for visual keys.
        vis = self.vis[idx]
        received = self._group_heads(attn.sum(dim=-2), vis.shape[-2], dim=-2)
        num_queries = attn.shape[-2]
        self._put("cross_sum", idx, self.cross_sum[idx] + torch.where(vis, received, 0.0))
        self._put("cross_cnt", idx, self.cross_cnt[idx] + vis.float() * num_queries)
        self._put("self_sum", idx, self.self_sum[idx] + torch.where(vis, 0.0, received))
        self._put("self_cnt", idx, self.self_cnt[idx] + (~vis).float() * num_queries)

    # ---------------------------------------------------------------- scoring and selection

    def modality_scores(self, idx):
        """Final per-token scores [B, Hkv, n], mean-normalized within each modality."""
        vis, valid = self.vis[idx], self.token_valid[idx]
        vis_valid, txt_valid = vis & valid, ~vis & valid

        def per_modality(x, mask):
            return torch.where(vis, _mean_normalize(x, vis_valid & mask), _mean_normalize(x, txt_valid & mask))

        has_self, has_cross = self.self_cnt[idx] > 0, self.cross_cnt[idx] > 0
        intra = per_modality(self.self_sum[idx] / self.self_cnt[idx].clamp(min=1), has_self)
        inter = per_modality(self.cross_sum[idx] / self.cross_cnt[idx].clamp(min=1), has_cross)
        w_intra = (1 - self.cross_ratio) * has_self.float()
        w_inter = self.cross_ratio * has_cross.float()
        attn = (w_intra * intra + w_inter * inter) / (w_intra + w_inter).clamp(min=EPS)

        # Visual: (1 - r) * (attention + value norm) + r * diversity, each term scaled to the previous one.
        importance = attn + self.vnorm_weight * self.vnorm[idx] * (
            _masked_mean(attn, vis_valid) / (_masked_mean(self.vnorm[idx], vis_valid) + EPS)
        )
        diversity = self.div[idx] * (_masked_mean(importance, vis_valid) / (_masked_mean(self.div[idx], vis_valid) + EPS))
        r = self.redundancy[idx].unsqueeze(-1)
        visual = (1 - r) * importance + r * diversity

        # Text: attention + recency, recency scaled to the attention magnitude.
        pos = self.token_pos[idx].float()
        age = pos.amax(-1, keepdim=True) - pos
        recency = torch.exp(-age / self.recency_tau)
        recency = recency * (_masked_mean(attn, txt_valid) / (_masked_mean(recency, txt_valid) + EPS))
        text = attn + self.recency_weight * recency

        return torch.where(vis, _mean_normalize(visual, vis_valid), _mean_normalize(text, txt_valid))

    def _choose_heavy(self, ranking, candidates, remaining, layer_idx=None):
        if layer_idx is None:
            return super()._choose_heavy(ranking, candidates, remaining)
        scores = self.modality_scores(layer_idx)
        self._put("scores", layer_idx, scores)  # exposed for analysis
        if self.visual_share is None:
            return self._top_mask(scores, candidates, remaining)
        # Fixed split; whatever one modality cannot use goes to the other.
        vis_cand, txt_cand = candidates & self.vis[layer_idx], candidates & ~self.vis[layer_idx]
        vis_quota = (remaining.float() * self.visual_share).round().long()
        chosen = self._top_mask(scores, vis_cand, vis_quota)
        chosen |= self._top_mask(scores, txt_cand, remaining - chosen.sum(-1, keepdim=True))
        chosen |= self._top_mask(scores, vis_cand & ~chosen, remaining - chosen.sum(-1, keepdim=True))
        return chosen
