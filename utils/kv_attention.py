"""Attention masks for per-head caches with gaps in their original positions."""

import torch
from torch.nn import functional as F


def factor_attention_layer(cache, layer_idx):
    """Opt in only for a low-rank visual layer; ordinary cache paths stay unchanged."""
    if cache is None or not hasattr(cache, "layers") or layer_idx >= len(cache.layers):
        return None
    layer = cache.layers[layer_idx]
    return layer if getattr(layer, "factor_attention", False) and layer.vis_k is not None else None


def factorized_visual_attention(query, text_k, text_v, vis_k, vis_v, attention_mask,
                                scaling, dropout=0.0, training=False):
    """Exact reassociation of attention over the stored factors, without materializing visual KV.

    Group query heads by their KV head instead of repeating either the factors or text KV.
    Visual and text logits share one softmax; weights remain in [visual | text] order for scoring.
    RoPE is already encoded in the compressed keys, just as in the reconstruction path.
    """
    batch, heads, queries, dim = query.shape
    kv_heads = text_k.shape[1]
    groups = heads // kv_heads
    grouped_q = query.reshape(batch, kv_heads, groups * queries, dim)
    coef_k, basis_k = vis_k
    coef_v, basis_v = vis_v
    key_basis = basis_k.reshape(batch, -1, kv_heads, dim).permute(0, 2, 3, 1)
    value_basis = basis_v.reshape(batch, -1, kv_heads, dim).permute(0, 2, 1, 3)
    visual_logits = (grouped_q @ key_basis) @ coef_k.transpose(-1, -2).unsqueeze(1)
    text_logits = grouped_q @ text_k.transpose(-1, -2)
    logits = torch.cat([visual_logits, text_logits], dim=-1).reshape(batch, heads, queries, -1) * scaling
    if attention_mask is not None:
        logits = logits + attention_mask[..., :logits.shape[-1]]
    weights = F.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=training)
    grouped_weights = weights.reshape(batch, kv_heads, groups * queries, -1)
    num_visual = coef_k.shape[1]
    output = (grouped_weights[..., :num_visual] @ coef_v.unsqueeze(1)) @ value_basis
    output = output + grouped_weights[..., num_visual:] @ text_v
    output = output.reshape(batch, heads, queries, dim).transpose(1, 2).contiguous()
    return output, weights


def compressed_attention_mask(cache, layer_idx, query, cache_position, padding_mask=None, sliding_window=None):
    """Return None for an ordinary cache; otherwise rebuild a per-query-head mask.

    Cache metadata describes keys before this forward's update. Newly appended keys
    use their logical cache_position, rather than their compressed storage index.
    """
    if cache is None or not hasattr(cache, "kv_token_pos"):
        return None
    if cache_position is None:
        raise ValueError("Compressed KV attention requires logical cache_position")
    positions = cache.kv_token_pos[layer_idx].to(query.device)
    valid = cache.kv_token_valid[layer_idx].to(query.device)
    new_positions = cache_position.to(query.device).view(1, 1, -1).expand(*positions.shape[:2], -1)
    new_valid = torch.ones_like(new_positions, dtype=torch.bool)
    if padding_mask is not None:
        if padding_mask.ndim != 2:
            raise ValueError("Compressed KV attention requires the original 2D padding mask")
        mask = padding_mask.to(device=query.device, dtype=torch.bool)
        new_valid = mask[:, None, :].expand(-1, positions.shape[1], -1).gather(-1, new_positions)
    positions = torch.cat([positions, new_positions], dim=-1)
    valid = torch.cat([valid, new_valid], dim=-1)
    queries = cache_position.to(query.device).view(1, 1, -1, 1)
    allowed = valid.unsqueeze(-2) & (positions.unsqueeze(-2) <= queries)
    if sliding_window is not None:
        allowed &= positions.unsqueeze(-2) > queries - sliding_window
    groups = query.shape[1] // positions.shape[1]
    allowed = allowed.repeat_interleave(groups, dim=1)
    return torch.zeros(allowed.shape, device=query.device, dtype=query.dtype).masked_fill(
        ~allowed, torch.finfo(query.dtype).min
    )
