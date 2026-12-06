# Modality-Aware KV Cache Eviction for Vision-Language Models

Course project for CMU 11-868 (LLM Systems).

Vision-language models (VLMs) cache the keys and values (KV) of every previous token during autoregressive
generation, so KV memory grows linearly with context length. Images make this worse: one image becomes
hundreds or thousands of visual tokens, many of them redundant. Most KV eviction methods were designed for
text-only LLMs and score every token the same way. Visual and text tokens behave differently. Visual tokens are
spatially redundant, while text tokens depend more on position and recency.

This repository implements two **training-free** KV cache methods that treat the two modalities differently. It
also includes an evaluation harness that compares them with standard eviction baselines under the same memory
budget.

## Methods

All methods share one eviction loop (`kv_caches/base.py`). Each KV head keeps
`[sink tokens] + [heavy tokens chosen by score] + [recent window]` within a budget of
`int(N * (1 - PRUNE_RATIO))` tokens. `PRUNE_RATIO` is the fraction of the KV cache that is **evicted**, so
`0.9` keeps 10%. Eviction runs after prefill and again at every decode step.

### Dual-Scored (`dual_scored`, ours)

Modality-specific importance scoring (`kv_caches/dual_scored.py`):

- **Cross-modal attention.** The attention a key receives is split into intra-modality attention (from queries
  of the same modality) and inter-modality attention (from the other modality). Each part is averaged over the
  queries that can see the key and normalized within the key's modality. `cross_ratio` mixes the two parts.
- **Visual tokens: attention + redundancy.** Importance is attention plus the scaled value norm. Diversity is
  the negative cosine similarity between a key and the mean key of its spatial neighbours on the image grid (or
  the global visual mean). A per-head redundancy estimate `r` mixes them:
  `(1 - r) * importance + r * diversity`. Redundant heads therefore favour visual tokens that differ from their
  neighbours.
- **Text tokens: attention + recency.** `attention + recency_weight * exp(-age / recency_tau)`.
- Visual and text scores are mean-normalized within their modality. They are then ranked jointly, or the
  budget is split with a fixed `visual_share`.

### Compress-Evict (`compress_evict`, ours)

Compress visual KV and evict text KV (`kv_caches/compress_evict.py`):

- **Visual KV is compressed.** Visual tokens are first selected by text-query relevance plus uniform coverage
  (`visual_keep_ratio`, `visual_coverage`). The selected visual keys and values are merged across KV heads and
  replaced by a low-rank factorization (randomized SVD by default). A patched eager attention kernel
  (`utils/kv_attention.py`) computes attention directly from the factors, so the full visual KV is never
  rebuilt during decoding.
- **Text KV is evicted.** Per-head top-k eviction with sinks and a recent window. Text keys are scored by
  attention from both text and visual queries.
- **Shared budget.** Low-rank factors are counted in token-equivalents, so Compress-Evict uses the same memory as
  an eviction method at the same `PRUNE_RATIO`. A minimum number of text slots is reserved first.

### Baselines

| Method | Key | Description |
|:---|:---|:---|
| StreamingLLM | `streamingllm` | Attention sinks plus a sliding window of recent tokens |
| H2O | `h2o` | Heavy hitters by accumulated attention plus a recent window |
| SnapKV | `snapkv` | Prompt tokens scored by attention from an observation window, with pooling |
| Full cache | `full` / unset | No eviction |

## Installation

The main setup targets Qwen3-VL-8B on one CUDA GPU with Python 3.12, PyTorch 2.8 (cu126) and
transformers 4.57.3. It requires [`uv`](https://github.com/astral-sh/uv).

```bash
bash scripts/setup_qwen_local.sh
```

This script creates `.venv-qwen` and installs the requirements and the bundled `lmms-eval` (editable). It then
applies the required patches to `transformers` (masking utils) and `qwen_vl_utils` (image token limit, frame
handling). Modified files are backed up as `*.qwen-original`. See `scripts/README_qwen_local.md` for details
and environment notes.

## Usage

The method is selected through environment variables, which are read by `utils/generate_patches.py`:

| Variable | Meaning |
|:---|:---|
| `KV_CACHE_TYPE` | `streamingllm`, `h2o`, `snapkv`, `dual_scored`, `compress_evict`, or `full` |
| `PRUNE_RATIO` | Fraction of KV evicted (default `0.9`) |
| `MODEL_TYPE` | Model key, see [Supported models](#supported-models) |
| `KV_DECODE_EVICT` | `1` (default) also evicts during decoding; `0` evicts after prefill only |

Method hyperparameters are also set through environment variables (`DS_*` for Dual-Scored, `CE_*` for
Compress-Evict, `H2O_*`, `SNAPKV_*`, `START_SIZE`). `kv_caches/__init__.py` lists them with their defaults.

### Accuracy

```bash
# Every method x prune ratio on ChartQA, TextVQA, DocVQA and VizWiz
bash scripts/accuracy_qwen_local.sh

# One method, one ratio, small smoke test
TASKS=chartqa LIMIT=2 METHODS=dual_scored RATIOS=0.9 bash scripts/accuracy_qwen_local.sh

# ~500-sample lite splits from LMMs-Eval-Lite
METHODS="h2o dual_scored" RATIOS="0.9 0.95" bash scripts/accuracy_qwen_lite.sh

# ChartQA only
bash scripts/accuracy_qwen_chartqa.sh
```

Results are written to `runs/<run-name>/<method>/prune_<ratio>/`. Slurm versions for cluster runs (V100,
H100) are `scripts/accuracy_qwen*.slurm`.

To run a long job in the background, use `scripts/bg.sh`. It runs the command with `nohup` and writes the
console output to `logs/<name>.log`. If that file already exists, a timestamp is added to the name.

```bash
METHODS=dual_scored RATIOS=0.9 bash scripts/bg.sh lite_accuracy bash scripts/accuracy_qwen_lite.sh
tail -f logs/lite_accuracy.log
```

### Latency and memory profiling

```bash
METHODS="h2o dual_scored compress_evict" RATIOS="0.8 0.9" NUM_SAMPLES=50 \
  bash scripts/profile_qwen_chartqa.sh
bash scripts/profile_qwen_long.sh   # longer generations
```

The profiler reports KV cache size, end-to-end latency, time per output token (TPOT) and peak GPU memory.
Each run forces a fixed number of output tokens, so profiling runs cannot be used as accuracy scores.

### Ablations and visualization

```bash
bash scripts/ablation_dual_scored.sh        # Dual-Scored components
bash scripts/ablation_ce_visual_keep.sh     # Compress-Evict visual keep ratio
bash scripts/ab_compress_evict.sh           # Compress-Evict allocator / text policy arms

# Which visual patches each method keeps after prefill
.venv-qwen/bin/python scripts/visualize_retained_kv.py --sample-index 0 --prune-ratio 0.9 \
  --out runs/retained-kv-chartqa-0
```

### Tests

```bash
.venv-qwen/bin/python -m pytest tests/
```

## Efficiency results

Qwen3-VL-8B-Instruct on ChartQA, FP16, eager attention, 1024 max image tokens.

| Prune ratio | Method | KV (MiB) | E2E (s) | TPOT (ms) | Peak (MiB) |
|:---:|:---|---:|---:|---:|---:|
| 0.8 | StreamingLLM | 90.1 | 21.4 | 73.7 | 17,641 |
| 0.8 | SnapKV | 90.1 | 22.1 | 78.1 | 17,641 |
| 0.8 | H2O | 90.1 | 22.2 | 74.8 | 17,641 |
| 0.8 | **Dual-Scored** | 75.2 | 22.4 | 75.4 | 17,431 |
| 0.8 | **Compress-Evict** | 75.2 | 24.0 | 78.7 | 17,286 |
| 0.9 | StreamingLLM | 45.0 | 22.9 | 74.5 | 17,496 |
| 0.9 | SnapKV | 90.1 | 23.4 | 74.8 | 17,641 |
| 0.9 | H2O | 45.0 | 24.4 | 78.4 | 17,496 |
| 0.9 | **Dual-Scored** | 37.6 | 25.2 | 79.0 | 17,299 |
| 0.9 | **Compress-Evict** | 37.5 | 25.4 | 77.2 | 17,248 |

## Supported models

| Model | `MODEL_TYPE` |
|:---|:---|
| Qwen3-VL-8B-Instruct | `qwen-8B` / `qwen-8B-video` |
| Qwen3-VL-4B-Instruct | `qwen-4B` / `qwen-4B-video` |
| Qwen2.5-VL-7B / 3B | `qwen2_5_vl_7B` / `qwen2_5_vl_3B` |
| LLaVA-1.5-7B | `llava-7B` |
| LLaVA-OneVision-Qwen2-0.5B | `llava-ov-0.5B` |

Most experiments use Qwen3-VL-8B. To add a model, add its `(image_token_id, layer_num)` to `MODEL_CONFIGS` in
`kv_caches/__init__.py`. If its attention module is not covered by `utils/model_*_patches.py`, add a patch
there as well.

## Repository layout

```
kv_caches/      eviction methods (base loop, baselines, dual_scored, compress_evict)
utils/          generate() / attention patches, factorized visual attention
scripts/        setup, accuracy, profiling, ablation and visualization scripts
tests/          unit tests for the methods and the factor-attention kernel
lmms-eval/      bundled evaluation toolkit
runs/           experiment outputs
logs/           console logs of past accuracy, profiling and ablation runs
```

## Acknowledgements

Evaluation is built on [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). The repository started
from [TGV-KV](https://arxiv.org/abs/2606.03075), which in turn builds on [PrefixKV](https://github.com/THU-MIG/PrefixKV)
and [ElasticCache](https://github.com/liuzuyan/ElasticCache). Methods we build on include CSP (cross-modal
attention split), MixKV (importance/diversity mixing), AttentionPack (low-rank KV compression), H2O, SnapKV and
StreamingLLM.
