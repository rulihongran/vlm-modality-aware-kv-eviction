import torch
import transformers
from lmms_eval.models.simple.qwen3_vl import Qwen3_VL
from qwen_vl_utils.vision_process import smart_nframes
assert transformers.__version__ == '4.57.3'
assert torch.__version__ == '2.8.0+cu126'
assert torch.cuda.is_available(), 'CUDA is unavailable'
for i in range(torch.cuda.device_count()):
    x = torch.ones((16, 16), device=f'cuda:{i}', dtype=torch.float16)
    assert (x @ x).sum().item() == 4096
    torch.cuda.synchronize(i)
    print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
assert smart_nframes({'nframes': 128}, total_frames=10, video_fps=30) == 10
print(f'OK: torch={torch.__version__}, transformers={transformers.__version__}; Qwen3_VL import and CUDA FP16 passed')
