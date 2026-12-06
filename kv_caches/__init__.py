import os

from colorama import Fore, Style

from .base import BaseKVCache
from .compress_evict import CompressEvictKVCache
from .dual_scored import DualScoredKVCache
from .h2o import H2OCache
from .snapkv import SnapKVCache
from .streaming_llm import StreamingLLMCache

METHODS = {
    "streamingllm": StreamingLLMCache,
    "h2o": H2OCache,
    "snapkv": SnapKVCache,
    "dual_scored": DualScoredKVCache,
    "compress_evict": CompressEvictKVCache,
}

# model type -> (image_token_id, layer_num)
MODEL_CONFIGS = {
    "llava-7B": (32000, 32),
    "qwen-8B": (151655, 36),
    "qwen-4B": (151655, 36),
    "qwen-8B-video": (151656, 36),
    "qwen-4B-video": (151656, 36),
    "llava-ov-0.5B": (151646, 24),
    "qwen2_5_vl_7B": (151655, 28),
    "qwen2_5_vl_3B": (151655, 36),
}


def _method_kwargs(method):
    """Method hyperparameters, overridable through environment variables."""
    kwargs = {"start_size": int(os.environ.get("START_SIZE", 4))}
    if method == "h2o":
        kwargs["recent_ratio"] = float(os.environ.get("H2O_RECENT_RATIO", 0.5))
    elif method == "snapkv":
        kwargs["window_size"] = int(os.environ.get("SNAPKV_WINDOW", 32))
        kwargs["kernel_size"] = int(os.environ.get("SNAPKV_KERNEL", 7))
        kwargs["pooling"] = os.environ.get("SNAPKV_POOLING", "avgpool")
    elif method == "dual_scored":
        grid = os.environ.get("DS_VISUAL_GRID")  # e.g. "24x24"; square grids are inferred
        share = os.environ.get("DS_VISUAL_SHARE", "joint")  # "joint" or a fraction of the heavy budget
        kwargs.update(
            cross_ratio=float(os.environ.get("DS_CROSS_RATIO", 0.5)),
            vnorm_weight=float(os.environ.get("DS_VNORM_WEIGHT", 1.0)),
            diversity=os.environ.get("DS_DIVERSITY", "1") == "1",
            diversity_ref=os.environ.get("DS_DIVERSITY_REF", "local"),
            neighbor_radius=int(os.environ.get("DS_NEIGHBOR_RADIUS", 1)),
            visual_grid=tuple(int(x) for x in grid.split("x")) if grid else None,
            recency_weight=float(os.environ.get("DS_RECENCY_WEIGHT", 1.0)),
            recency_tau=float(os.environ.get("DS_RECENCY_TAU", 32)),
            visual_share=None if share == "joint" else float(share),
            recent_size=int(os.environ.get("DS_RECENT", 8)),
        )
    elif method == "compress_evict":
        rank = os.environ.get("CE_RANK", "auto")  # "auto": visual memory = Tv * (1 - PRUNE_RATIO)
        rank_k, rank_v = os.environ.get("CE_RANK_K", rank), os.environ.get("CE_RANK_V", rank)
        kwargs.update(
            rank_k=None if rank_k == "auto" else int(rank_k),
            rank_v=None if rank_v == "auto" else int(rank_v),
            cross_ratio=float(os.environ.get("CE_CROSS_RATIO", 0.5)),  # weight of visual-query attention
            recent_size=int(os.environ.get("CE_RECENT", 8)),
            text_min=int(os.environ.get("CE_TEXT_MIN", 32)),
            recent_first=os.environ.get("CE_RECENT_FIRST", "1") == "1",
            visual_keep_ratio=float(os.environ.get("CE_VISUAL_KEEP_RATIO", 0.5)),
            visual_coverage=float(os.environ.get("CE_VISUAL_COVERAGE", 0.25)),
            factor_attention=os.environ.get("CE_FACTOR_ATTENTION", "1") == "1",
            svd=os.environ.get("CE_SVD", "lowrank"),  # "exact" or "lowrank" (randomized)
            svd_oversample=int(os.environ.get("CE_SVD_OVERSAMPLE", 10)),
            svd_niter=int(os.environ.get("CE_SVD_NITER", 2)),
        )
    return kwargs


def get_kv_cache(method=None, prune_ratio=0.9):
    """Build the eviction method selected by KV_CACHE_TYPE. `prune_ratio` is the fraction of KV evicted."""
    first_call = not hasattr(get_kv_cache, "_printed")
    if first_call:
        setattr(get_kv_cache, "_printed", True)

    if method is None or method.lower() in ("none", "full"):
        if first_call:
            print(f"{Fore.RED}!!! No caching method is used. !!!{Style.RESET_ALL}")
        return None
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"Unsupported KV cache method: {method}. Available: {', '.join(METHODS)}")

    model_type = os.environ.get("MODEL_TYPE", None)
    if model_type not in MODEL_CONFIGS:
        raise NotImplementedError(f"Unsupported MODEL_TYPE {model_type}. Add its image_token_id and layer_num to MODEL_CONFIGS.")
    image_token_id, layer_num = MODEL_CONFIGS[model_type]

    kwargs = _method_kwargs(method)
    if first_call:
        print(f"{Fore.GREEN}+++ Using {method} KV cache, prune_ratio={prune_ratio}, {kwargs} +++{Style.RESET_ALL}")
    return METHODS[method](layer_num=layer_num, image_token_id=image_token_id, ratio=prune_ratio, **kwargs)
