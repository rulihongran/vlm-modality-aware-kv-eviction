"""Profile KV cache memory, end-to-end latency and throughput of each KV cache method on Qwen3-VL.

The model is loaded once on a single GPU; every (method, ratio) runs on the same samples with the same,
fixed number of generated tokens, so the numbers are directly comparable.

Usually launched through scripts/profile_qwen_chartqa.sh (-> scripts/profile_qwen_local.sh). Directly:
    python scripts/profile_qwen.py --ckpt /path/to/Qwen3-VL-8B-Instruct --task chartqa --num-samples 50

The `full` baseline uses the stock transformers generate(). `full_patched` is the same full cache run through
the patched generate() the KV methods use, so (method - full_patched) isolates the eviction cost from the
framework overhead of the patched loop.

KV savings only show up in decode once the KV is a sizable share of the memory traffic: use a long prompt
and many generated tokens (scripts/profile_qwen_long.sh), not ChartQA's ~400 tokens / 16 tokens.

Per-sample rows are written to <out>/samples.csv and per-(method, ratio) means to <out>/summary.csv.

Metrics
  kv_after_prefill_mib  KV cache stored right after prefill eviction (steady-state memory)
  kv_peak_mib           largest stored KV after any step (prefill or decode)
  kv_full_mib           KV the full cache would hold for prompt + generated tokens
  kv_ratio              kv_peak / kv_full
  peak_gpu_mib          torch.cuda.max_memory_allocated during generate (weights + KV + activations)
  prefill_peak_gpu_mib  peak allocated up to the first token (vision encoder + prefill + first eviction)
  decode_peak_gpu_mib   peak allocated over decode steps 2..T, once the uncompressed prefill cache is freed
  decode_peak_reserved_mib  same, for the caching allocator's reserved memory
  decode_over_weights_mib   decode_peak_gpu - weights: KV + decode activations, the part eviction can shrink
  decode_resident_mib   largest memory_allocated between decode steps 2..T: weights + inputs + KV + method
                        state, without the transient activations of a step
  resident_over_weights_mib decode_resident - weights
  tpot_ms               mean time per output token over decode steps (1 / decode_tok_s, in ms)
  tpot_last_ms          mean time per output token over the last quarter of steps (largest cache)
  e2e_s                 generate() wall time: prefill + all decode steps + eviction overhead
  ttft_s                time to first token (prefill + first eviction)
  decode_tok_s          (tokens - 1) / time between the first and last token
  e2e_tok_s             tokens / e2e_s
  preprocess_s          CPU time for image resizing + tokenisation (not included in e2e_s)

Operator-level report (--torch-profile N): after the timed runs of each (method, ratio), the first N samples
are rerun under torch.profiler with --torch-profile-tokens generated tokens, and
<out>/torch_profile/<method>_r<ratio>.txt gets
  1. time per labelled region: model prefill / decode forwards and every KV-method function (kv::Class.fn),
  2. GPU synchronisations (cudaStreamSynchronize, device-to-host copies such as .item() / .tolist()),
  3. the top operators by self GPU time and by self CPU time.
These runs are separate from the timed ones, which keep no profiler or labelling overhead.
--torch-profile-only skips the timed runs; --torch-profile-trace also writes a Chrome / Perfetto trace.
"""

import argparse
import contextlib
import csv
import functools
import inspect
import hashlib
import json
import os
import statistics
import sys
import time
import types
import subprocess
from pathlib import Path

# Must be set before importing the patches: generate_patches only imports kv_caches when MODEL_TYPE is set.
os.environ.setdefault("MODEL_TYPE", "qwen-8B")
os.environ.setdefault("IMAGE_MAX_TOKEN_NUM", "1024")
os.environ["MAX_GENERATED_TOKENS"] = "1000000"  # max_new_tokens below controls the length instead
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from qwen_vl_utils import process_vision_info  # noqa: E402
from qwen_vl_utils import vision_process  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

import kv_caches.compress_evict as compress_evict_module  # noqa: E402
import utils.model_qwen_patches as qwen_patches_module  # noqa: E402
from kv_caches import METHODS  # noqa: E402
from kv_caches.base import BaseKVCache  # noqa: E402
from utils.generate_patches import generate  # noqa: E402
from utils.model_qwen_patches import patch_qwen3_vl  # noqa: E402

SHORT_ANSWER = "\nAnswer the question using a single word or phrase."
# task -> (dataset path, config name, split, post prompt); prompts match the lmms-eval default configs.
TASKS = {
    "docvqa_val": ("lmms-lab/DocVQA", "DocVQA", "validation", SHORT_ANSWER),
    "chartqa": ("lmms-lab/ChartQA", None, "test", "\nAnswer the question with a single word."),
    "textvqa_val": ("lmms-lab/textvqa", None, "validation", SHORT_ANSWER),
    "vizwiz_vqa_val": (
        "lmms-lab/VizWiz-VQA",
        None,
        "val",
        "\nWhen the provided information is insufficient, respond with 'Unanswerable'." + SHORT_ANSWER,
    ),
}
MIB = 2**20
FULL = ("full", "none")
NO_EVICTION = FULL + ("full_patched",)


# ---------------------------------------------------------------- KV accounting


def cache_bytes(cache):
    """Bytes of K/V actually stored in a cache (low-rank visual factors counted as stored)."""
    total = 0
    for layer in cache.layers:
        if layer.keys is None:
            continue
        elements = layer.stored_elements() if hasattr(layer, "stored_elements") else (
            layer.keys.numel() + layer.values.numel()
        )
        total += elements * layer.keys.element_size()
    return total


KV_LOG = []  # stored bytes after every eviction call of the current generate()
_original_call = BaseKVCache.__call__


def _logged_call(self, *args, **kwargs):
    cache = _original_call(self, *args, **kwargs)
    if cache is not None:
        KV_LOG.append(cache_bytes(cache))
    return cache


BaseKVCache.__call__ = _logged_call


class TokenTimer:
    """Streamer that timestamps every generated token and records the peak memory of each step.

    put() runs after a step's forward and eviction, and `.cpu()` in the decode loop has synced the GPU.
    step_peaks[i] is the peak over the interval that ends with token i: [0] covers vision + prefill. When
    token 0 is put, the uncompressed prefill cache is still referenced by that step's outputs (freed right
    after put), so [1] still includes it; [2:] are the steady-state decode steps.
    """

    def __init__(self):
        self.times = []
        self.step_peaks = []  # (max allocated, max reserved) bytes
        self.resident = []  # memory_allocated when each token is put

    def put(self, value):
        if value.dim() == 1:  # the prompt is put once as [B, N]; generated tokens as [B]
            self.times.append(time.perf_counter())
            self.step_peaks.append((torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
            self.resident.append(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()

    def end(self):
        pass


# ---------------------------------------------------------------- inputs


def build_inputs(processor, doc, post_prompt, min_pixels, max_pixels):
    """Same message layout and image settings as lmms-eval's Qwen3_VL wrapper."""
    image = {"type": "image", "image": doc["image"].convert("RGB"), "min_pixels": min_pixels, "max_pixels": max_pixels}
    messages = [[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [image, {"type": "text", "text": doc["question"] + post_prompt}]},
    ]]
    start = time.perf_counter()
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages, return_video_kwargs=False, image_patch_size=16, return_video_metadata=False)
    inputs = processor(text=text, images=images, videos=videos, do_resize=False, return_tensors="pt")
    return inputs, time.perf_counter() - start


# ---------------------------------------------------------------- one measurement


def profile_one(model, inputs, gen_tokens, image_token_id, kv_bytes_per_token, weights_bytes, stock_generate=False):
    KV_LOG.clear()
    generate_fn = types.MethodType(type(model).generate, model) if stock_generate else model.generate
    timer = TokenTimer()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = generate_fn(
        **inputs,
        max_new_tokens=gen_tokens,
        min_new_tokens=gen_tokens,  # suppress EOS so every method generates the same number of tokens
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        streamer=timer,
        return_dict_in_generate=True,
    )
    torch.cuda.synchronize()
    e2e = time.perf_counter() - start
    peaks = timer.step_peaks + [(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())]
    peak_gpu = max(p[0] for p in peaks)
    peak_reserved = max(p[1] for p in peaks)
    decode_peaks = peaks[2:]  # see TokenTimer; the trailing entry covers the tail after the last token
    decode_peak = max(p[0] for p in decode_peaks) if len(decode_peaks) > 1 else float("nan")
    decode_reserved = max(p[1] for p in decode_peaks) if len(decode_peaks) > 1 else float("nan")

    prompt_len = inputs["input_ids"].shape[1]
    num_tokens = out.sequences.shape[1] - prompt_len
    # Final cache too: the full cache has no eviction calls, and with KV_DECODE_EVICT=0 the cache grows after prefill.
    kv_log = KV_LOG + [cache_bytes(out.past_key_values)]
    kv_full = (prompt_len + num_tokens - 1) * kv_bytes_per_token  # the last token's KV is never stored
    first, last = timer.times[0], timer.times[-1]
    steps = [b - a for a, b in zip(timer.times, timer.times[1:])]
    tail = steps[-max(len(steps) // 4, 1):]
    return {
        "prompt_tokens": prompt_len,
        "visual_tokens": int((inputs["input_ids"] == image_token_id).sum()),
        "gen_tokens": num_tokens,
        "kv_after_prefill_mib": kv_log[0] / MIB,
        "kv_peak_mib": max(kv_log) / MIB,
        "kv_full_mib": kv_full / MIB,
        "kv_ratio": max(kv_log) / kv_full,
        "peak_gpu_mib": peak_gpu / MIB,
        "peak_reserved_mib": peak_reserved / MIB,
        "prefill_peak_gpu_mib": timer.step_peaks[0][0] / MIB,
        "decode_peak_gpu_mib": decode_peak / MIB,
        "decode_peak_reserved_mib": decode_reserved / MIB,
        "decode_over_weights_mib": (decode_peak - weights_bytes) / MIB,
        "decode_resident_mib": max(timer.resident[2:], default=float("nan")) / MIB,
        "resident_over_weights_mib": (max(timer.resident[2:], default=float("nan")) - weights_bytes) / MIB,
        "e2e_s": e2e,
        "ttft_s": first - start,
        "decode_tok_s": (num_tokens - 1) / (last - first) if num_tokens > 1 else float("nan"),
        "tpot_ms": 1000 * statistics.mean(steps) if steps else float("nan"),
        "tpot_last_ms": 1000 * statistics.mean(tail) if steps else float("nan"),
        "e2e_tok_s": num_tokens / e2e,
        "output_sha256": hashlib.sha256(
            json.dumps(out.sequences[:, prompt_len:].tolist()).encode()
        ).hexdigest(),
    }


# ---------------------------------------------------------------- operator-level profile


def _labelled(fn, label):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.profiler.record_function(label):
            return fn(*args, **kwargs)
    return wrapper


@contextlib.contextmanager
def labelled_regions(model):
    """Temporarily wrap the KV methods' functions and the model forward in record_function ranges."""
    patched = []

    def patch(owner, name, value):
        patched.append((owner, name, owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)))
        setattr(owner, name, value)

    classes = {BaseKVCache, compress_evict_module.LowRankVisualLayer, *METHODS.values()}
    for cls in classes:
        for name, attr in list(vars(cls).items()):
            if name.startswith("__") and name != "__call__":
                continue
            label = f"kv::{cls.__name__}.{name}"
            if isinstance(attr, staticmethod):
                patch(cls, name, staticmethod(_labelled(attr.__func__, label)))
            elif inspect.isfunction(attr):
                patch(cls, name, _labelled(attr, label))
    for module, name in ((qwen_patches_module, "compressed_attention_mask"),
                         (compress_evict_module, "factorized_visual_attention")):
        patch(module, name, _labelled(getattr(module, name), f"kv::{name}"))

    forward = model.forward

    def phase_forward(*args, **kwargs):
        ids = kwargs.get("input_ids")
        phase = "prefill" if ids is not None and ids.shape[-1] > 1 else "decode"
        with torch.profiler.record_function(f"model::{phase}_forward"):
            return forward(*args, **kwargs)

    model.forward = phase_forward  # instance attribute, found before the class's forward by nn.Module.__call__
    try:
        yield
    finally:
        del model.forward
        for owner, name, original in reversed(patched):
            setattr(owner, name, original)


SYNC_OPS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "aten::_local_scalar_dense",
            "aten::item", "aten::nonzero", "Memcpy DtoH")


def _device_us(event, self_only=False):
    for name in (("self_device_time_total", "self_cuda_time_total") if self_only
                 else ("device_time_total", "cuda_time_total")):
        if hasattr(event, name):
            return getattr(event, name)
    return 0.0


def torch_profile_report(model, run, samples, args, method, ratio, out_dir):
    """Profile `args.torch_profile` samples and write the operator report for one (method, ratio)."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    profiled = samples[: args.torch_profile]
    run = functools.partial(run, gen_tokens=args.torch_profile_tokens)
    with labelled_regions(model):
        torch.manual_seed(args.seed)
        run(profiled[0][0].to("cuda:0"))  # warm up the wrappers and allocator outside the trace
        with torch.profiler.profile(activities=activities) as prof:
            for index, (inputs, _) in enumerate(profiled):
                torch.manual_seed(args.seed + index)
                run(inputs.to("cuda:0"))
    events = prof.key_averages()
    num_runs = len(profiled)
    decode_steps = num_runs * (args.torch_profile_tokens - 1)

    lines = [f"method={method} ratio={ratio} samples={num_runs} generated tokens/sample={args.torch_profile_tokens} "
             f"(decode steps in total={decode_steps})",
             f"KV_DECODE_EVICT={os.environ.get('KV_DECODE_EVICT', '1')}",
             "CPU total = host wall time inside the range (batch 1 is launch-bound, so this is close to its share of "
             "latency, including time blocked in GPU syncs); per-call = CPU total / calls.", ""]

    # Each range also appears as a GPU-side annotation with the same key and no CPU time: keep the host range.
    labelled = sorted((e for e in events if e.key.startswith(("kv::", "model::")) and e.cpu_time_total > 0),
                      key=lambda e: e.cpu_time_total, reverse=True)
    lines.append(f"== 1. Labelled regions\n{'region':<55}{'calls':>9}{'CPU total ms':>14}{'per call ms':>13}"
                 f"{'per decode step ms':>20}")
    for e in labelled:
        per_step = e.cpu_time_total / 1000 / decode_steps if decode_steps else float("nan")
        lines.append(f"{e.key:<55}{e.count:>9}{e.cpu_time_total / 1000:>14.1f}{e.cpu_time_total / 1000 / e.count:>13.3f}"
                     f"{per_step:>20.3f}")
    lines.append("(nested: a kv:: function's time includes the kv:: functions it calls; model::*_forward includes "
                 "attention-side kv:: functions, eviction runs outside the forward)\n")

    lines.append(f"== 2. GPU synchronisation points\n{'op':<40}{'calls':>9}{'CPU total ms':>14}")
    for e in events:
        if any(e.key.startswith(op) for op in SYNC_OPS):
            lines.append(f"{e.key:<40}{e.count:>9}{e.cpu_time_total / 1000:>14.1f}")
    lines.append("")

    ops = [e for e in events if not e.key.startswith(("kv::", "model::"))]
    for title, key in (("3a. Top operators by self GPU time", lambda e: _device_us(e, self_only=True)),
                       ("3b. Top operators by self CPU time", lambda e: e.self_cpu_time_total)):
        lines.append(f"== {title}\n{'op':<50}{'calls':>9}{'self CPU ms':>13}{'self GPU ms':>13}")
        for e in sorted(ops, key=key, reverse=True)[:args.torch_profile_rows]:
            lines.append(f"{e.key[:49]:<50}{e.count:>9}{e.self_cpu_time_total / 1000:>13.1f}"
                         f"{_device_us(e, self_only=True) / 1000:>13.1f}")
        lines.append("")

    profile_dir = out_dir / "torch_profile"
    profile_dir.mkdir(exist_ok=True)
    stem = f"{method}_r{ratio}"
    (profile_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    if args.torch_profile_trace:
        prof.export_chrome_trace(str(profile_dir / f"{stem}.trace.json"))
    print("\n".join(lines[: 6 + len(labelled)]), flush=True)
    print(f"Wrote {profile_dir / (stem + '.txt')}", flush=True)


# ---------------------------------------------------------------- main


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=os.environ.get("CKPT"), help="Qwen3-VL checkpoint (default: $CKPT)")
    parser.add_argument("--task", default="chartqa", choices=sorted(TASKS))
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--gen-tokens", type=int, default=16, help="tokens generated per sample (fixed)")
    parser.add_argument("--warmup", type=int, default=2, help="untimed runs before each (method, ratio)")
    parser.add_argument("--seed", type=int, default=1234, help="SVD seed is seed + sample index for every config")
    parser.add_argument("--methods", default="full dual_scored compress_evict",
                        help="space or comma separated; full_patched = full cache through the patched generate()")
    parser.add_argument("--ratios", default="0.95 0.5", help="space or comma separated; ignored for full")
    parser.add_argument("--dtype", default=os.environ.get("MODEL_DTYPE", "float16"), choices=["float16", "bfloat16"])
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1605632)
    parser.add_argument("--vision-attn", default="eager", choices=["eager", "sdpa"],
                        help="attention of the vision encoder only (the LLM stays eager, as the KV methods need); "
                             "eager vision attention runs out of memory on images with thousands of tokens")
    parser.add_argument("--out", default=os.environ.get("OUTPUT_ROOT", "./logs/profile"))
    parser.add_argument("--torch-profile", type=int, default=int(os.environ.get("TORCH_PROFILE", 0)),
                        help="samples per (method, ratio) to rerun under torch.profiler for an operator report; 0 = off")
    parser.add_argument("--torch-profile-tokens", type=int, default=int(os.environ.get("TORCH_PROFILE_TOKENS", 32)),
                        help="generated tokens per profiled sample (keeps the trace small)")
    parser.add_argument("--torch-profile-rows", type=int, default=30, help="operators listed per table")
    parser.add_argument("--torch-profile-trace", action="store_true", help="also export a Chrome / Perfetto trace")
    parser.add_argument("--torch-profile-only", action="store_true",
                        default=os.environ.get("TORCH_PROFILE_ONLY", "0") == "1",
                        help="skip the timed runs and CSVs; only write the operator reports")
    args = parser.parse_args()
    if not args.ckpt:
        parser.error("--ckpt or $CKPT is required")
    if args.torch_profile_only and args.torch_profile <= 0:
        args.torch_profile = 1
    if args.torch_profile and args.torch_profile_tokens < 2:
        parser.error("--torch-profile-tokens must be at least 2 (one prefill and one decode step)")
    return args


def main():
    args = parse_args()
    if vision_process.IMAGE_MAX_TOKEN_NUM != int(os.environ["IMAGE_MAX_TOKEN_NUM"]):
        raise SystemExit(
            f"qwen_vl_utils ignores IMAGE_MAX_TOKEN_NUM (uses {vision_process.IMAGE_MAX_TOKEN_NUM}); "
            "run scripts/patch_qwen_env.py in this environment first."
        )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "args": vars(args), "torch": torch.__version__,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "environment": {k: v for k, v in os.environ.items()
                        if k.startswith(("CE_", "DS_")) or k in ("KV_EMPTY_CACHE_EACH_STEP", "KV_DECODE_EVICT", "OMP_NUM_THREADS")},
    }
    (out_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    patch_qwen3_vl()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.ckpt, dtype=getattr(torch, args.dtype), attn_implementation="eager", device_map="cuda:0"
    ).eval()
    model.model.visual.config._attn_implementation = args.vision_attn
    model.generate = types.MethodType(generate, model)
    processor = AutoProcessor.from_pretrained(args.ckpt)
    text_cfg = model.config.text_config
    head_dim = getattr(text_cfg, "head_dim", None) or text_cfg.hidden_size // text_cfg.num_attention_heads
    element_size = torch.tensor([], dtype=getattr(torch, args.dtype)).element_size()
    kv_bytes_per_token = 2 * text_cfg.num_hidden_layers * text_cfg.num_key_value_heads * head_dim * element_size
    weights_bytes = torch.cuda.memory_allocated()
    weights_mib = weights_bytes / MIB
    print(f"GPU={torch.cuda.get_device_name(0)} weights={weights_mib:.0f} MiB "
          f"full KV={kv_bytes_per_token / 1024:.0f} KiB/token", flush=True)

    path, name, split, post_prompt = TASKS[args.task]
    # Streaming reads only the first samples: a sliced split still downloads and converts every split
    # (DocVQA is tens of GB). The order is the same, so the samples match the earlier sliced runs.
    dataset = load_dataset(path, name, split=split, streaming=True).take(args.num_samples)
    samples = []
    for doc in dataset:
        inputs, prep = build_inputs(processor, doc, post_prompt, args.min_pixels, args.max_pixels)
        samples.append((inputs, prep))  # moved to the GPU per run, so no other sample's pixels inflate memory
    print(f"{args.task}: {len(samples)} samples, prompt tokens "
          f"{min(s[0]['input_ids'].shape[1] for s in samples)}-{max(s[0]['input_ids'].shape[1] for s in samples)}",
          flush=True)

    configs = []
    for method in args.methods.replace(",", " ").split():
        ratios = [0.0] if method in NO_EVICTION else [float(r) for r in args.ratios.replace(",", " ").split()]
        configs += [(method, ratio) for ratio in ratios]

    rows = []
    for method, ratio in configs:
        os.environ["KV_CACHE_TYPE"] = "full" if method in NO_EVICTION else method
        os.environ["PRUNE_RATIO"] = str(ratio)
        run = functools.partial(profile_one, model, gen_tokens=args.gen_tokens, image_token_id=model.config.image_token_id,
                                kv_bytes_per_token=kv_bytes_per_token, weights_bytes=weights_bytes,
                                stock_generate=method in FULL)
        if args.torch_profile_only:
            torch_profile_report(model, run, samples, args, method, ratio, out_dir)
            continue
        print(f"== {method} ratio={ratio}: {args.warmup} warmup + {len(samples)} samples", flush=True)
        for _ in range(args.warmup):
            torch.manual_seed(args.seed)
            run(samples[0][0].to("cuda:0"))
        for index, (inputs, prep) in enumerate(samples):
            torch.manual_seed(args.seed + index)
            result = run(inputs.to("cuda:0"))
            rows.append({"method": method, "ratio": ratio, "sample": index, "preprocess_s": prep, **result})
            print(f"  [{method} {ratio}] sample {index + 1}/{len(samples)}: prompt={result['prompt_tokens']} "
                  f"e2e={result['e2e_s']:.1f}s TPOT={result['tpot_ms']:.1f}ms", flush=True)
        done = rows[-len(samples):]
        print(f"{method:>15} ratio={ratio:<4} "
              f"KV={statistics.mean(r['kv_peak_mib'] for r in done):7.1f} MiB "
              f"({statistics.mean(r['kv_ratio'] for r in done):5.1%} of full)  "
              f"e2e={statistics.mean(r['e2e_s'] for r in done):6.3f}s  "
              f"TTFT={statistics.mean(r['ttft_s'] for r in done):6.3f}s  "
              f"TPOT={statistics.mean(r['tpot_ms'] for r in done):6.1f}ms "
              f"(last {statistics.mean(r['tpot_last_ms'] for r in done):6.1f}ms)  "
              f"resident +{statistics.mean(r['resident_over_weights_mib'] for r in done):6.0f} MiB  "
              f"decode peak={statistics.mean(r['decode_peak_gpu_mib'] for r in done):7.0f} MiB "
              f"(+{statistics.mean(r['decode_over_weights_mib'] for r in done):6.0f} over weights)", flush=True)
        if args.torch_profile:
            torch_profile_report(model, run, samples, args, method, ratio, out_dir)

    if args.torch_profile_only:
        return

    with open(out_dir / "samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = [k for k in rows[0] if k not in ("method", "ratio", "sample", "output_sha256")]
    summary = []
    for method, ratio in configs:
        group = [r for r in rows if r["method"] == method and r["ratio"] == ratio]
        entry = {"method": method, "ratio": ratio, "n": len(group), "weights_mib": weights_mib}
        entry.update({m: statistics.mean(r[m] for r in group) for m in metrics})
        entry["e2e_s_median"] = statistics.median(r["e2e_s"] for r in group)
        summary.append(entry)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote {out_dir / 'samples.csv'} and {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
