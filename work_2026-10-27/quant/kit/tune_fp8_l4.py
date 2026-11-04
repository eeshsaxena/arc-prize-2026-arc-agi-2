#!/usr/bin/env python3
"""Tune vLLM's Triton W8A8 block-FP8 GEMM for Qwen3.8-27B-FP8 at TP4 on NVIDIA L4 (EXP-Q arm A3).

On SM89 vLLM 0.27.1 runs the official 128x128 block-FP8 checkpoint through TritonFp8BlockScaledMMKernel, and our
Kaggle server log (work_2026-10-23/v4b_v5_commit/vllm_server.log) shows "Using default W8A8 Block FP8 kernel
config. Performance might be sub-optimal!" for all five GEMM shapes. This wraps vLLM's own tuner
(benchmarks/kernels/benchmark_w8a8_block_fp8.py at tag v0.27.1, which hard-codes DeepSeek-V3 shapes) with our
per-rank shapes, spreads the batch sizes over all GPUs (each GPU writes into its own sub-directory, because the
upstream tuner would make the GPUs overwrite each other's JSON), then merges the per-GPU results into
N=...,K=...,device_name=NVIDIA_L4,dtype=fp8_w8a8,block_shape=[128,128].json files.

  curl -sLo /workspace/kit/benchmark_w8a8_block_fp8.py \
    https://raw.githubusercontent.com/vllm-project/vllm/v0.27.1/benchmarks/kernels/benchmark_w8a8_block_fp8.py
  cd /workspace/kit && /workspace/venv/bin/python tune_fp8_l4.py --save-path /workspace/fp8_l4_configs
  cp /workspace/fp8_l4_configs/*.json \
    /workspace/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/configs/

The server log must then say "Using configuration from ... for W8A8 Block FP8 kernel." for every shape.
Keep this file next to benchmark_w8a8_block_fp8.py: the spawned workers re-import it by module name.
"""
import argparse, glob, json, multiprocessing as mp, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Qwen3.8-27B-FP8, TP4, per-rank (N, K) of every block-FP8 linear (main model and MTP layer share them):
#   full-attn qkv (q incl. output gate 12288 + k 1024 + v 1024)/4, GDN in_proj_qkvz (10240 + 6144)/4,
#   o_proj / GDN out_proj K = 6144/4, MLP gate_up 2*17408/4, MLP down K = 17408/4.
# These are exactly the five names in the Kaggle log's "Config file not found" warnings.
SHAPES = [(3584, 5120), (4096, 5120), (5120, 1536), (8704, 5120), (5120, 4352)]


def merge(save_path):
    merged = {}
    for f in glob.glob(os.path.join(save_path, "gpu*", "*.json")):
        name = os.path.basename(f)
        merged.setdefault(name, {}).update(json.load(open(f)))
    for name, cfg in merged.items():
        cfg = {k: cfg[k] for k in sorted(cfg, key=int)}
        with open(os.path.join(save_path, name), "w") as fh:
            json.dump(cfg, fh, indent=4)
            fh.write("\n")
        print(f"{name}: M = {list(cfg)}")
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-path", required=True)
    ap.add_argument("--batch-sizes", default="1,8,16,24,32,48,64,72,96,128,192,256,512,1024,2048",
                    help="M values; decode with MTP k=2 runs at M = 3 x running streams, prefill chunks at <= 2048")
    ap.add_argument("--out-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    if not a.merge_only:
        import torch
        import benchmark_w8a8_block_fp8 as bw  # vLLM v0.27.1 benchmarks/kernels file, next to this script
        n = torch.cuda.device_count()
        if n == 0:
            raise SystemExit("no GPU")
        bs = [int(x) for x in a.batch_sizes.split(",")]
        per = bw.distribute_batch_sizes(bs, n)
        jobs = []
        for g in range(n):
            if not per[g]:
                continue
            args = argparse.Namespace(block_n=128, block_k=128, out_dtype=a.out_dtype, input_type="fp8",
                                      save_path=os.path.join(a.save_path, f"gpu{g}"))
            jobs.append({"gpu_id": g, "batch_sizes": per[g], "weight_shapes": SHAPES, "args": args})
        t0 = time.time()
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            pool.map(bw.tune_on_gpu, jobs)
        print(f"tuning done in {time.time() - t0:.0f} s")
    merged = merge(a.save_path)
    if len(merged) != len(SHAPES):
        raise SystemExit(f"expected {len(SHAPES)} merged config files, got {len(merged)}")
    print("TUNE_DONE")


if __name__ == "__main__":
    main()
