from .base import BaseKVCache


class StreamingLLMCache(BaseKVCache):
    """StreamingLLM (Xiao et al., 2024): attention sinks + a sliding window of the most recent tokens.

    Purely positional, so no attention scores are needed. Cached keys already carry RoPE, so this is the
    variant without re-assigning positions inside the cache.
    """

    head_wise = False

    def recent_window(self, budget):
        return budget
