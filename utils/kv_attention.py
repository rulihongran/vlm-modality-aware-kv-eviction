"""Attention masks for per-head caches with gaps in their original positions."""

import torch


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
