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
check, not proof of unchanged full-dataset accuracy. The SVD choice mainly targets prefill compression. Eager decode now supports factor
attention directly; `CE_FACTOR_ATTENTION=0` selects reconstruction for a separate comparison.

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

Run the five arms on the same GPU and dataset: original allocator/text policy,
allocator change alone, allocator plus text policy, visual selection, and all four changes. Use independent output folders:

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

## Visual selection and direct factor attention

Defaults on `ce-visual-factor-attention`:

- `CE_VISUAL_KEEP_RATIO=0.5`: select half of the valid visual sequence width per layer,
  shared across KV heads. A rectangular batch can contain invalid filler positions;
  these remain masked and still count toward stored memory.
- `CE_VISUAL_COVERAGE=0.25`: allocate a quarter of selected slots to positions spread
  uniformly in the original visual-token order. Fill the remaining slots by the mean
  attention from valid text queries (normalized by the causal query count). This is
  sequence coverage, not a claim about a known 2D grid or semantic region diversity.
  Without attention scores, use uniform coverage for all slots.
- `CE_FACTOR_ATTENTION=1`: patched eager attention consumes the selected visual K/V
  factors directly. Query heads are grouped by KV head, visual and text logits share
  one softmax, and the output is computed without reconstructing full visual KV.
  Keys remain compressed after RoPE. Non-eager backends use reconstruction instead.

When selection is active, automatic ranks use the visual byte budget remaining after
text reservation, capped at the selected matrix dimensions. Explicit K/V ranks are
still honored subject to the strict total memory budget. This trades fewer visual
positions for a stronger approximation on retained positions; tune the keep ratio
and text reservation on validation data before claiming improved accuracy or speed.

Use `CE_VISUAL_KEEP_RATIO=1 CE_FACTOR_ATTENTION=0` to reproduce the first branch.
The ablation script forces these settings in its first three arms. It enables
selection only in `visual_selection`, then also factor attention in `all_four`.
Set `ABLATION_VISUAL_KEEP_RATIO` to change the selection ratio for both final arms.
Compare `visual_selection` with `all_four` to isolate the factor implementation;
floating-point reassociation may cause small numerical differences in FP16/BF16.

Validation performed locally: CPU tensor comparisons against independently
reconstructed dense attention (GQA, FP32/FP16/BF16, per-head padding and chunk
causality), and multi-step decode comparisons for tiny Llama, Qwen2, Qwen3-VL and
Qwen2.5-VL models. Tests assert that factor decode never reconstructs visual KV.
CUDA latency, peak device memory and ChartQA accuracy require the GPU ablation
commands above; local CPU tests do not establish those improvements.

### Visual keep-ratio ablation

Run `CE_VISUAL_KEEP_RATIO` in `{1, 0.75, 0.5, 0.25}` on this visual-factor
branch. The script runs only `compress_evict`, keeps factor attention enabled,
and inherits all other CE settings unchanged across arms. It defaults to
ChartQA accuracy at `prune=0.95` (four runs):

```bash
bash scripts/ablation_ce_visual_keep.sh

# All four prune ratios (16 runs).
RATIOS="0.5 0.8 0.9 0.95" bash scripts/ablation_ce_visual_keep.sh

# Small accuracy pipeline check.
LIMIT=2 bash scripts/ablation_ce_visual_keep.sh

# Fixed-length latency / memory profiling, not an accuracy evaluation.
MODE=profile NUM_SAMPLES=50 GEN_TOKENS=16 bash scripts/ablation_ce_visual_keep.sh
```

Outputs are separated under
`runs/ce-visual-keep-<mode>-<timestamp>/keep_<ratio>/`; set `OUTPUT_ROOT` to
override the common root. Extra command-line arguments pass through to the
underlying accuracy/profile script. A keep ratio of 1 compresses all visual
positions, while smaller values select a subset before compression. Automatic
ranks change with the selection and storage budget, so this compares visual
position/rank allocation at a common KV budget, not selection at a fixed rank.

## Visualize retained visual KV positions

Generate a real, after-prefill comparison of Dual-Scored and Compress-Evict for
ChartQA test sample 0 (the first example). Both methods use the same processed
image, question, prune ratio, and seed:

```bash
.venv-qwen/bin/python scripts/visualize_retained_kv.py \
  --sample-index 0 --prune-ratio 0.9 --out runs/retained-kv-chartqa-0
```

Use `--ckpt /path/to/Qwen3-VL-8B-Instruct` for a local checkpoint. Existing
`DS_*` and `CE_*` environment settings are honored and saved in the snapshot.
Only one generation step is needed; the masks are captured immediately after
prefill eviction, before any decode update. Layer numbers are one-based.
By default, six layers spanning the model are shown; override with
`--layers 1 2 6 16 21 36` if these layers exist in the checkpoint.

The output directory contains `source.png`, `snapshot.json` with binary masks
for each KV head, and `retained_kv_head_mean.{png,pdf,svg}`. A patch's color
opacity represents the fraction of KV heads that retain it. Gray patches have
been evicted. Compress-Evict shares its selected visual positions across heads;
those retained positions are still low-rank approximations, and the figure's
visual retention percentage is **not** its storage percentage. Per-layer K/V
ranks are shown for Compress-Evict.

The snapshot can be rerendered on a CPU machine with NumPy, Pillow and Matplotlib,
without PyTorch, model weights, or dataset access. Choose a single KV head for a
binary retention view:

```bash
python scripts/visualize_retained_kv.py --render runs/retained-kv-chartqa-0/snapshot.json
python scripts/visualize_retained_kv.py --render runs/retained-kv-chartqa-0/snapshot.json --kv-head 0
```

For a custom image and question, supply `--image /path/to/image.png --question
"Your question"`. The merged token grid is read from the processor metadata;
the script rejects unsupported layouts instead of guessing a square grid.
