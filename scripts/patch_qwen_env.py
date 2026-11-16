"""Apply the README's patches to the active environment, once per installation."""
from pathlib import Path
import importlib.util


def replace(path, old, new):
    source = path.read_text()
    if new in source:
        return
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected dependency source: {path}; refusing to patch")
    backup = path.with_suffix(path.suffix + '.qwen-original')
    if not backup.exists():
        backup.write_text(source)
    path.write_text(source.replace(old, new))
    print(f'Patched {path}')

root = Path(importlib.util.find_spec('transformers').origin).parent
replace(root / 'masking_utils.py', '''    if hasattr(past_key_values, "is_sliding") and False in past_key_values.is_sliding:
        layer_idx = past_key_values.is_sliding.index(False)
    else:
        layer_idx = 0
''', '''    # Qwen KV eviction: layers may retain different sequence lengths.
    if past_key_values is None or len(past_key_values) == 0 or past_key_values[0][0] is None:
        layer_idx = 0
    else:
        layer_idx = max(range(len(past_key_values)), key=lambda i: past_key_values[i][0].shape[-2])
''')
root = Path(importlib.util.find_spec('qwen_vl_utils').origin).parent
replace(root / 'vision_process.py', 'IMAGE_MAX_TOKEN_NUM = 16384',
        'IMAGE_MAX_TOKEN_NUM = int(os.environ.get("IMAGE_MAX_TOKEN_NUM", 16384))')
replace(root / 'vision_process.py', '''    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
''', '''    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
        if nframes > total_frames:
            nframes = floor_by_factor(total_frames, FRAME_FACTOR)
''')

# Upstream Linux wheel is named py3-none, but embeds a stale CPython 3.6 tag.
# decord loads libdecord through ctypes; align installed metadata with its wheel name.
from importlib.metadata import distribution
wheel = Path(distribution('decord')._path) / 'WHEEL'
replace(wheel, 'Tag: cp36-cp36m-manylinux2010_x86_64',
        'Tag: py3-none-manylinux2010_x86_64')
