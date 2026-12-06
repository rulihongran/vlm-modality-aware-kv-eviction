# Ablation: compression of all tokens

This branch (`ablation_compress_only`) replaces the `compress_evict` runner entry
with `CompressOnlyKVCache` (`kv_caches/compress_only.py`). It starts from the
visual-factor branch and tests modality-blind compression. The upstream project
README is preserved below for context.

- Compress every valid prompt K/V entry jointly across KV heads, without using
  image IDs or attention scores. There is no visual selection, text reservation,
  sink/recent protection, or token eviction. All valid positions are retained.
- Include newly generated tokens in the same compression: after each forward,
  reconstruct the previous approximation, append new K/V, and refactorize all
  positions. The dense tail is empty after each cache hook. This introduces
  repeated SVD cost and potentially cumulative approximation error, so this is
  an all-token compression policy ablation, not a pure scoring ablation.
- Reuse the full method's randomized SVD (10 oversampling directions, 2 power
  iterations), post-RoPE Key compression, and direct factor attention. Legacy
  `vis_k`/`vis_v` layer fields hold **all tokens** in this branch.
- For sequence length N and head-merged width W, the storage budget is
  `B=max(floor(N*(1-PRUNE_RATIO)),1)` token-equivalents. Choose ranks satisfying
  `(N+W)*(rank_k+rank_v) <= 2*W*B`; automatic ranks are equal. Explicit rank
  requests are capped to fit. Budget covers stored K/V, not temporary tensors or
  metadata. Batched padding is excluded where possible and masked otherwise.
- If even rank one cannot fit, fail explicitly instead of deleting positions or
  silently exceeding the budget. `PRUNE_RATIO=0` uses a lossless dense cache.
- Modality-specific settings such as `CE_TEXT_MIN`, `CE_VISUAL_KEEP_RATIO`,
  `CE_VISUAL_COVERAGE`, `CE_CROSS_RATIO`, and `CE_RECENT` do not affect this ablation.

Run from the repository root in the configured GPU environment:

```bash
# Full ChartQA accuracy, all four ratios; outputs have a separate ablation prefix.
bash scripts/ablation_compress_only.sh

# Small pipeline check (does not establish task accuracy).
LIMIT=2 RATIOS=0.95 bash scripts/ablation_compress_only.sh

# Fixed-length latency and memory profiling, separate from normal stopping.
MODE=profile NUM_SAMPLES=50 GEN_TOKENS=16 bash scripts/ablation_compress_only.sh
```

`CE_SVD`, `CE_SVD_OVERSAMPLE`, `CE_SVD_NITER`, `CE_RANK_K`, `CE_RANK_V`, and
`CE_FACTOR_ATTENTION` remain configurable. Other methods are unchanged. Compare
accuracy at equal stored-K/V budgets; do not attribute a latency change solely to
modality handling because all-token recompression changes the decode workload.

---
