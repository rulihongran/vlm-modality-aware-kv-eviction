"""Profile KV cache memory, end-to-end latency and throughput of each KV cache method on Qwen3-VL.

The model is loaded once on a single GPU; every (method, ratio) runs on the same samples with the same,
fixed number of generated tokens, so the numbers are directly comparable.

Usually launched through scripts/profile_qwen_chartqa.sh (-> scripts/profile_qwen_local.sh). Directly:
    python scripts/profile_qwen.py --ckpt /path/to/Qwen3-VL-8B-Instruct --task chartqa --num-samples 50

The `full` baseline uses the stock transformers generate(): the patched one returns every layer's full
attention map on each step even without a KV method, which would inflate the baseline's time and memory.

Per-sample rows are written to <out>/samples.csv and per-(method, ratio) means to <out>/summary.csv.

Metrics
  kv_after_prefill_mib  KV cache stored right after prefill eviction (steady-state memory)
  kv_peak_mib           largest stored KV after any step (prefill or decode)
  kv_full_mib           KV the full cache would hold for prompt + generated tokens
  kv_ratio              kv_peak / kv_full
  peak_gpu_mib          torch.cuda.max_memory_allocated during generate (weights + KV + activations)
  e2e_s                 generate() wall time: prefill + all decode steps + eviction overhead
  ttft_s                time to first token (prefill + first eviction)
  decode_tok_s          (tokens - 1) / time between the first and last token
  e2e_tok_s             tokens / e2e_s
  preprocess_s          CPU time for image resizing + tokenisation (not included in e2e_s)
"""

import argparse
import csv
import functools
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
    """Streamer that timestamps every generated token. `.cpu()` in the decode loop syncs the GPU."""

    def __init__(self):
        self.times = []

    def put(self, value):
        if value.dim() == 1:  # the prompt is put once as [B, N]; generated tokens as [B]
            self.times.append(time.perf_counter())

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


def profile_one(model, inputs, gen_tokens, image_token_id, kv_bytes_per_token, stock_generate=False):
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
    peak_gpu = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    prompt_len = inputs["input_ids"].shape[1]
    num_tokens = out.sequences.shape[1] - prompt_len
    kv_log = KV_LOG[:] or [cache_bytes(out.past_key_values)]  # full cache: no eviction calls
    kv_full = (prompt_len + num_tokens - 1) * kv_bytes_per_token  # the last token's KV is never stored
    first, last = timer.times[0], timer.times[-1]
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
        "e2e_s": e2e,
        "ttft_s": first - start,
        "decode_tok_s": (num_tokens - 1) / (last - first) if num_tokens > 1 else float("nan"),
        "e2e_tok_s": num_tokens / e2e,
        "output_sha256": hashlib.sha256(
            json.dumps(out.sequences[:, prompt_len:].tolist()).encode()
        ).hexdigest(),
    }


# ---------------------------------------------------------------- main


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", default=os.environ.get("CKPT"), help="Qwen3-VL checkpoint (default: $CKPT)")
    parser.add_argument("--task", default="chartqa", choices=sorted(TASKS))
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--gen-tokens", type=int, default=16, help="tokens generated per sample (fixed)")
    parser.add_argument("--warmup", type=int, default=2, help="untimed runs before each (method, ratio)")
    parser.add_argument("--seed", type=int, default=1234, help="SVD seed is seed + sample index for every config")
    parser.add_argument("--methods", default="full streamingllm h2o snapkv dual_scored compress_evict",
                        help="space or comma separated")
    parser.add_argument("--ratios", default="0.95 0.5", help="space or comma separated; ignored for full")
    parser.add_argument("--dtype", default=os.environ.get("MODEL_DTYPE", "float16"), choices=["float16", "bfloat16"])
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1605632)
    parser.add_argument("--out", default=os.environ.get("OUTPUT_ROOT", "./logs/profile"))
    args = parser.parse_args()
    if not args.ckpt:
        parser.error("--ckpt or $CKPT is required")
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
                        if k.startswith("CE_") or k in ("KV_EMPTY_CACHE_EACH_STEP", "OMP_NUM_THREADS")},
    }
    (out_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    patch_qwen3_vl()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.ckpt, dtype=getattr(torch, args.dtype), attn_implementation="eager", device_map="cuda:0"
    ).eval()
    model.generate = types.MethodType(generate, model)
    processor = AutoProcessor.from_pretrained(args.ckpt)
    text_cfg = model.config.text_config
    head_dim = getattr(text_cfg, "head_dim", None) or text_cfg.hidden_size // text_cfg.num_attention_heads
    element_size = torch.tensor([], dtype=getattr(torch, args.dtype)).element_size()
    kv_bytes_per_token = 2 * text_cfg.num_hidden_layers * text_cfg.num_key_value_heads * head_dim * element_size
    weights_mib = torch.cuda.memory_allocated() / MIB
    print(f"GPU={torch.cuda.get_device_name(0)} weights={weights_mib:.0f} MiB "
          f"full KV={kv_bytes_per_token / 1024:.0f} KiB/token", flush=True)

    path, name, split, post_prompt = TASKS[args.task]
    dataset = load_dataset(path, name, split=f"{split}[:{args.num_samples}]")
    samples = []
    for doc in dataset:
        inputs, prep = build_inputs(processor, doc, post_prompt, args.min_pixels, args.max_pixels)
        samples.append((inputs.to("cuda:0"), prep))
    print(f"{args.task}: {len(samples)} samples, prompt tokens "
          f"{min(s[0]['input_ids'].shape[1] for s in samples)}-{max(s[0]['input_ids'].shape[1] for s in samples)}",
          flush=True)

    configs = []
    for method in args.methods.replace(",", " ").split():
        ratios = [0.0] if method in FULL else [float(r) for r in args.ratios.replace(",", " ").split()]
        configs += [(method, ratio) for ratio in ratios]

    rows = []
    for method, ratio in configs:
        os.environ["KV_CACHE_TYPE"], os.environ["PRUNE_RATIO"] = method, str(ratio)
        run = functools.partial(profile_one, model, gen_tokens=args.gen_tokens, image_token_id=model.config.image_token_id,
                                kv_bytes_per_token=kv_bytes_per_token, stock_generate=method in FULL)
        for _ in range(args.warmup):
            torch.manual_seed(args.seed)
            run(samples[0][0])
        for index, (inputs, prep) in enumerate(samples):
            torch.manual_seed(args.seed + index)
            result = run(inputs)
            rows.append({"method": method, "ratio": ratio, "sample": index, "preprocess_s": prep, **result})
        done = rows[-len(samples):]
        print(f"{method:>15} ratio={ratio:<4} "
              f"KV={statistics.mean(r['kv_peak_mib'] for r in done):7.1f} MiB "
              f"({statistics.mean(r['kv_ratio'] for r in done):5.1%} of full)  "
              f"e2e={statistics.mean(r['e2e_s'] for r in done):6.3f}s  "
              f"TTFT={statistics.mean(r['ttft_s'] for r in done):6.3f}s  "
              f"decode={statistics.mean(r['decode_tok_s'] for r in done):6.1f} tok/s", flush=True)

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
