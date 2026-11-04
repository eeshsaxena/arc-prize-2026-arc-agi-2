import os, sys, time
t = time.time()
sys.path.insert(0, "/workspace/rows8/kit")
import arc_solver as S  # every import of the bench's arc_solver.py (unsloth first)
import arc_decoder, arc_loader, bench_rows8
import torch, transformers, peft, accelerate, trl, datasets, xformers, flash_attn, triton, unsloth, unsloth_zoo
print("IMPORT_OK", round(time.time() - t, 1), "s")
for m in (torch, transformers, peft, accelerate, trl, datasets, xformers, flash_attn, triton, unsloth, unsloth_zoo):
    print(m.__name__, getattr(m, "__version__", "?"))
print("cuda", torch.version.cuda, torch.cuda.get_device_name(0), "cudnn", torch.backends.cudnn.version())
print("rows8", S.ROWS8_MAX_CTX, S.ROWS8_WINDOW, S.ROWS8_TASK_CAP, hasattr(S, "rows8_dfs"))
from flash_attn import flash_attn_func
q = torch.randn(2, 5, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(2, 5, 8, 128, device="cuda", dtype=torch.bfloat16)
print("flash_attn GQA ok", tuple(flash_attn_func(q, k, k).shape))
