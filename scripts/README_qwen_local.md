# Qwen3-VL on this Vast instance

Hardware: 1 x A100-SXM4 80GB. Environment: `.venv-qwen`, Python 3.12,
PyTorch 2.8.0+cu126, torchvision 0.23.0+cu126, transformers 4.57.3.
The system CUDA 13 toolkit does not need changing; PyTorch uses its bundled CUDA 12.6 runtime.
The original PSC Slurm script is preserved.

Run from the repository root:

```bash
# Install/rebuild (already performed on this instance)
bash scripts/setup_qwen_local.sh

# Small end-to-end evaluation: one method, one ratio, two ChartQA samples
TASKS=chartqa LIMIT=2 METHODS=streamingllm RATIOS=0.9 bash scripts/accuracy_qwen_local.sh

# Original sweep: 5 methods x 4 ratios x 4 tasks, one GPU
bash scripts/accuracy_qwen_local.sh
```

The first evaluation downloads datasets; `LIMIT` reduces evaluated samples, not
the size of dataset downloads. The full sweep runs serially and takes longer than
the original four-GPU PSC job. Results and console logs are saved under
`runs/qwen-local-<timestamp>/<method>/prune_<ratio>/`.

The default model is `Qwen/Qwen3-VL-8B-Instruct`; its downloaded weights are reused
from `/workspace/.hf_home`. Local scripts default to ordinary HTTP downloads
(`HF_HUB_DISABLE_XET=1`) because the Xet download stalled on this instance. Override with `CKPT=/absolute/path/to/model` if needed.
Use `OUTPUT_ROOT`, `TASKS`, `METHODS` (space separated), `RATIOS` (space separated),
`LIMIT`, `CUDA_VISIBLE_DEVICES`, `NUM_PROCESSES`, and `MODEL_DTYPE` to override defaults.
FP16, eager attention, 1024 image tokens and 32 generated tokens match the PSC configuration.
Task-specific generation limits may be lower.

## Compress-evict SVD and speed comparison

`compress_evict` now defaults to AttentionPack-style randomized SVD
(`CE_SVD=lowrank`, two power iterations). It samples 10 extra directions before
truncating to the existing rank, to reduce approximation error. The stored rank,
visual memory accounting and text eviction budget are unchanged. Only image KV
is compressed. Key compression still happens after RoPE; this change does not
implement AttentionPack's pre-RoPE Key compression or attention-aware decompression.

Options: `CE_SVD=exact` restores the previous full-SVD decomposition;
`CE_SVD_OVERSAMPLE=0 CE_SVD_NITER=2` matches AttentionPack's `q=rank, niter=2`.
The default oversampling is a quality safeguard, not a guarantee of unchanged
task accuracy. Randomized SVD uses the PyTorch random generator; use the same
seeds for comparisons. Large ranks may not benefit from randomized SVD.

Compare speed on the same GPU, with fixed decode lengths and separate outputs:

```bash
CE_SVD=exact METHODS=compress_evict RATIOS="0.95 0.5" NUM_SAMPLES=50 \
  OUTPUT_ROOT=runs/ce-profile-exact bash scripts/profile_qwen_chartqa.sh
CE_SVD=lowrank METHODS=compress_evict RATIOS="0.95 0.5" NUM_SAMPLES=50 \
  OUTPUT_ROOT=runs/ce-profile-lowrank bash scripts/profile_qwen_chartqa.sh
```

Compare accuracy separately using the same ChartQA subset before a full run:

```bash
CE_SVD=exact METHODS=compress_evict RATIOS="0.95 0.5" LIMIT=200 \
  OUTPUT_ROOT=runs/ce-accuracy-exact bash scripts/accuracy_qwen_chartqa.sh
CE_SVD=lowrank METHODS=compress_evict RATIOS="0.95 0.5" LIMIT=200 \
  OUTPUT_ROOT=runs/ce-accuracy-lowrank bash scripts/accuracy_qwen_chartqa.sh
```

Check `relaxed_overall` and individual responses; a small subset is a screening
check, not proof of unchanged full-dataset accuracy. Decode still reconstructs
all image KV every step, so this optimization mainly targets prefill compression.

`setup_qwen_local.sh` applies the README's masking/image-token/frame patches,
backs up modified dependency files as `*.qwen-original`, and checks CUDA FP16 and imports.
It also corrects decord 0.6.0's internal wheel tag to match its official
`py3-none-manylinux2010_x86_64` filename (it loads its library via ctypes).
PyArrow 19.0.1 is pinned for NumPy 1.26.4 compatibility; datasets stays below 4
for legacy dataset-script support. The installed package snapshot is at
`.venv-qwen/installed-packages.txt`.

ChartQA and DocVQA task configs use `token: null`, allowing public anonymous access
and automatically using a saved HF token when present. For restricted datasets,
log in with `.venv-qwen/bin/hf auth login` using your own account.

`/workspace` is NOT backed by a persistent volume on this instance. Stop/start
preserves it, but recycle/destroy deletes the environment, caches, and results.
Copy results off the instance before recycling/destroying it.

Validation performed on this instance:

- Dependency check, Qwen model import and A100 FP16 matrix multiply passed.
- Real 8B weights + synthetic red image: full cache and all five eviction methods
  passed prefill and multiple decode steps at prune ratio 0.9; peak allocated GPU
  memory was 16.51 GiB for this small image test.
- `TASKS=chartqa LIMIT=2 METHODS=streamingllm RATIOS=0.9` completed generation,
  scoring, aggregated JSON and sample JSONL output. Temporary validation outputs
  were removed after verification. Two samples are a pipeline check, not an accuracy estimate.
- Fixed `lmms_eval/api/metrics.py` to identify optional AMBER/CHAIR aggregators
  without importing those unrelated tasks for every standard-error calculation.
  Standard-error algorithms are preserved. Local launch uses DEBUG verbosity
  so lmms-eval propagates failures instead of logging them and exiting successfully.

The full sweep and the other three datasets have not been evaluated here.

## Compress-evict allocator and text-budget ablation

The default no longer calls `torch.cuda.empty_cache()` after each generated token.
Set `KV_EMPTY_CACHE_EACH_STEP=1` to restore that allocator behavior for A/B testing.
This switch applies to all eviction methods, and does not change their selection policy.

Compress-evict reserves up to `CE_TEXT_MIN=32` text slots, capped at half the total
KV budget and the available text count. Visual ranks (including explicit rank requests)
are reduced to fit the remaining budget. If necessary, the reservation shrinks to fit
rank-one visuals plus at least one text token; if that is impossible, visuals are dropped.
`CE_RECENT_FIRST=1` allocates the recent window before sinks, so tiny text budgets
retain the latest context instead of mostly system-prefix tokens. These are heuristics
that need a ChartQA accuracy evaluation; they do not guarantee a score improvement.
`CE_TEXT_MIN=0 CE_RECENT_FIRST=0` restores the old text policy under normal budgets;
strict budget enforcement still applies to infeasible ranks and tiny budgets.

Run the three arms on the same GPU and dataset: original allocator/text policy,
allocator change alone, and allocator plus text policy. Use independent output folders:

```bash
NUM_SAMPLES=50 OUTPUT_ROOT=runs/ce-ab bash scripts/ab_compress_evict.sh
MODE=accuracy LIMIT=200 OUTPUT_ROOT=runs/ce-ab-accuracy bash scripts/ab_compress_evict.sh
```

Profile resets the SVD RNG to `--seed + sample_index` for every configuration,
records the commit/environment in `config.json`, and records output token hashes in
`samples.csv`. Compare baseline versus allocator hashes to check unchanged outputs;
compare latency separately from the text-policy arm, whose outputs may change.
`peak_reserved_mib` reports allocator reservations alongside `peak_gpu_mib` (allocated
memory). It is normal for reserved memory to rise when caching is enabled.
Accuracy runs use the existing lmms-eval seeds and natural stopping; profile forces
16 output tokens and must not be used as an accuracy score.
