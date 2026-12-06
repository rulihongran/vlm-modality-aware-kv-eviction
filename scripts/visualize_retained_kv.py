"""Collect real prefill KV retention and plot image patches, one row per method.

GPU: python scripts/visualize_retained_kv.py --out runs/retained-kv-chartqa-0
CPU: python scripts/visualize_retained_kv.py --render runs/retained-kv-chartqa-0/snapshot.json

The default is ChartQA test sample 0, with both methods at prune ratio 0.9.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def patch_mask(visual_positions, retained_positions, retained_valid):
    """Map original sequence positions to a binary [KV heads, image patches] mask."""
    visual = np.asarray(visual_positions, dtype=np.int64)
    positions = np.asarray(retained_positions, dtype=np.int64)
    valid = np.asarray(retained_valid, dtype=bool)
    if visual.ndim != 1 or len(visual) == 0 or np.any(np.diff(visual) <= 0):
        raise ValueError('Visual positions must be nonempty and strictly increasing')
    if positions.ndim != 2 or positions.shape != valid.shape:
        raise ValueError('Expected matching [KV heads, retained tokens] metadata')
    result = np.zeros((positions.shape[0], len(visual)), dtype=bool)
    for head, (pos, ok) in enumerate(zip(positions, valid)):
        result[head] = np.isin(visual, pos[ok])
    return result


def render(snapshot_path, kv_head=None):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/retained-kv-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    path = Path(snapshot_path)
    data = json.loads(path.read_text())
    image = Image.open(path.parent / data['image']).convert('RGB')
    rgb = np.asarray(image, dtype=float) / 255
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    faded = np.repeat((0.82 + 0.15 * gray)[..., None], 3, axis=-1)
    methods = data['methods']
    columns = len(methods[0]['layers']) + 1
    fig, axes = plt.subplots(len(methods), columns, squeeze=False,
                             figsize=(2.05 * columns, 2.65 * len(methods)))
    for row, method in enumerate(methods):
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(method['name'] + '\nOriginal', fontsize=10, weight='bold')
        for col, layer in enumerate(method['layers'], 1):
            mask = np.asarray(layer['head_patch_mask'], dtype=float)
            if kv_head is not None and not 0 <= kv_head < mask.shape[0]:
                raise ValueError(f'KV head {kv_head} outside [0, {mask.shape[0]})')
            retention = mask.mean(0) if kv_head is None else mask[kv_head]
            grid = retention.reshape(data['grid_rows'], data['grid_cols'])
            alpha = np.asarray(Image.fromarray(grid.astype('float32'), mode='F').resize(
                image.size, resample=Image.Resampling.NEAREST))[..., None]
            axes[row, col].imshow(rgb * alpha + faded * (1 - alpha))
            rank = layer.get('rank_k')
            detail = f"retained {100 * retention.mean():.1f}%"
            if rank is not None:
                detail += f"; rank {rank}/{layer['rank_v']}"
            axes[row, col].set_title(f"Layer {layer['layer']}\n{detail}", fontsize=9)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    head_note = ('opacity = fraction of KV heads retaining a patch' if kv_head is None
                 else f'binary retention for KV head {kv_head}')
    footer = (f"Question: {data['question']}\n"
              f"After prefill; prune ratio {data['prune_ratio']:g}; {head_note}.\n"
              'Gray patches are evicted. Compress-Evict retains selected positions as low-rank factors; '
              'visual position retention is not the KV storage ratio.')
    footer = '\n'.join(textwrap.fill(line, width=155) for line in footer.splitlines())
    fig.text(0.015, 0.015, footer, fontsize=9, va='bottom')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.26,
                        wspace=0.05, hspace=0.48)
    suffix = 'head_mean' if kv_head is None else f'head_{kv_head}'
    for ext in ('png', 'pdf', 'svg'):
        output = path.parent / f'retained_kv_{suffix}.{ext}'
        fig.savefig(output, dpi=220, bbox_inches='tight', facecolor='white')
        print(output)
    plt.close(fig)


def collect(args):
    # Import GPU dependencies only for collection, so snapshots can render on a CPU laptop.
    os.environ.setdefault('MODEL_TYPE', 'qwen-8B')
    os.environ.setdefault('IMAGE_MAX_TOKEN_NUM', '1024')
    os.environ['MAX_GENERATED_TOKENS'] = '1'
    sys.path.insert(0, str(ROOT))
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info, vision_process
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from kv_caches.base import BaseKVCache
    from utils.generate_patches import generate
    from utils.model_qwen_patches import patch_qwen3_vl

    if not torch.cuda.is_available():
        raise RuntimeError('Collection requires a CUDA GPU; use --render for existing snapshots')
    if vision_process.IMAGE_MAX_TOKEN_NUM != int(os.environ['IMAGE_MAX_TOKEN_NUM']):
        raise RuntimeError('Run scripts/patch_qwen_env.py to apply IMAGE_MAX_TOKEN_NUM')
    if args.image:
        if not args.question:
            raise ValueError('--question is required with --image')
        image, question = Image.open(args.image).convert('RGB'), args.question
        source = {'image': str(Path(args.image).resolve())}
    else:
        from datasets import load_dataset
        doc = next(iter(load_dataset('lmms-lab/ChartQA', split='test', streaming=True)
                        .skip(args.sample_index).take(1)))
        image, question = doc['image'].convert('RGB'), doc['question']
        source = {'dataset': 'lmms-lab/ChartQA', 'split': 'test', 'index': args.sample_index}
    processor = AutoProcessor.from_pretrained(args.ckpt)
    messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': [
            {'type': 'image', 'image': image, 'min_pixels': 256 * 28 * 28,
             'max_pixels': args.max_pixels},
            {'type': 'text', 'text': question + '\nAnswer the question with a single word.'}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages, image_patch_size=16,
                                       return_video_kwargs=False, return_video_metadata=False)
    inputs = processor(text=[text], images=images, videos=videos,
                       do_resize=False, return_tensors='pt')
    patch_qwen3_vl()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.ckpt, dtype=torch.float16, attn_implementation='eager', device_map='cuda:0').eval()
    model.generate = types.MethodType(generate, model)
    total_layers = model.config.text_config.num_hidden_layers
    layers = args.layers or sorted({n for n in (1, 2, 6, 16, 21, total_layers) if n <= total_layers})
    if any(n < 1 or n > total_layers for n in layers):
        raise ValueError(f'--layers must be within 1..{total_layers}')
    visual = (inputs['input_ids'][0] == model.config.image_token_id).nonzero().flatten().tolist()
    grid_t, grid_h, grid_w = inputs['image_grid_thw'][0].tolist()
    merge = model.config.vision_config.spatial_merge_size
    rows, cols = grid_h // merge, grid_w // merge
    if grid_t != 1 or rows * cols != len(visual):
        raise ValueError('Only a single still image with matching merged patch grid is supported')
    data = {'schema_version': 1, 'image': 'source.png', 'question': question,
            'source': source, 'checkpoint': args.ckpt, 'seed': args.seed,
            'prune_ratio': args.prune_ratio, 'snapshot_stage': 'after_prefill',
            'grid_rows': rows, 'grid_cols': cols, 'prompt_tokens': inputs['input_ids'].shape[1],
            'visual_tokens': len(visual), 'visual_positions': visual,
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'environment': {k: v for k, v in os.environ.items() if k.startswith(('DS_', 'CE_'))},
            'methods': []}
    inputs = inputs.to('cuda:0')
    original_call = BaseKVCache.__call__
    for name in ('dual_scored', 'compress_evict'):
        captured = []

        def capture(cache_method, *call_args, **kwargs):
            is_prefill = not cache_method.prefilled
            cache = original_call(cache_method, *call_args, **kwargs)
            if is_prefill and cache is not None:
                for n in layers:
                    idx = n - 1
                    positions = cache.kv_token_pos[idx][0].detach().cpu().numpy()
                    valid = cache.kv_token_valid[idx][0].detach().cpu().numpy()
                    mask = patch_mask(visual, positions, valid)
                    entry = {'layer': n, 'head_patch_mask': mask.astype(int).tolist()}
                    layer = cache.layers[idx]
                    if name == 'compress_evict':
                        entry.update(rank_k=0 if layer.vis_k is None else layer.vis_k[0].shape[-1],
                                     rank_v=0 if layer.vis_v is None else layer.vis_v[0].shape[-1])
                    captured.append(entry)
            return cache

        os.environ['KV_CACHE_TYPE'], os.environ['PRUNE_RATIO'] = name, str(args.prune_ratio)
        torch.manual_seed(args.seed)
        BaseKVCache.__call__ = capture
        try:
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                        return_dict_in_generate=True)
            del output
        finally:
            BaseKVCache.__call__ = original_call
        if len(captured) != len(layers):
            raise RuntimeError(f'{name}: did not capture the requested layers')
        data['methods'].append({'name': name, 'layers': captured})
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    image.save(output_dir / data['image'])
    path = output_dir / 'snapshot.json'
    path.write_text(json.dumps(data, indent=2) + '\n')
    print(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', type=Path, help='Render a saved snapshot without model inference')
    parser.add_argument('--ckpt', default=os.environ.get('CKPT', 'Qwen/Qwen3-VL-8B-Instruct'))
    parser.add_argument('--out', default='runs/retained-kv-chartqa-0')
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--question')
    parser.add_argument('--prune-ratio', type=float, default=0.9)
    parser.add_argument('--layers', type=int, nargs='+', help='One-based layer numbers')
    parser.add_argument('--kv-head', type=int, help='Show one KV head instead of head-mean retention')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--max-pixels', type=int, default=1605632)
    args = parser.parse_args()
    if not 0 < args.prune_ratio < 1 or args.sample_index < 0:
        parser.error('Require 0 < prune-ratio < 1 and sample-index >= 0')
    render(args.render or collect(args), args.kv_head)


if __name__ == '__main__':
    main()
