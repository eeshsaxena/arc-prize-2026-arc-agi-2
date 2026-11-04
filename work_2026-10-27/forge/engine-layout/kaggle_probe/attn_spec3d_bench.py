"""EL-ATTN micro-benchmark (one L4, no model; run with the vLLM 0.27.1 venv python, e.g. /tmp/qenv/bin/python).

Question: vLLM 0.27.1's Triton unified attention sends every MTP verify batch (max_seqlen_q = 3) to the 2D kernel
(`use_3d` is False whenever max_seqlen_q > 1) with BLOCK_M 16 -> BLOCK_Q = 16 // 6 = 2 query tokens per q-block at TP4
(6 q heads per KV head), i.e. 2 q-blocks per sequence, each scanning the whole KV, and only ~48 live CTAs on 58 SMs.
The patch: for 1 < max_seqlen_q <= 4, BLOCK_M 32 (BLOCK_Q 5 -> one q-block per sequence) AND the split-KV 3D path
(16 segments), exactly the path plain decode (q_len 1) already uses.

Arms (24 seqs x 3 query tokens, 6 q heads, 1 KV head, head 256, FP8 KV, block 1600, causal; TP4 per-GPU shapes):
  A  stock unified_attention (2D, BLOCK_M 16)                       <- what v7 runs today
  B  patched (3D, BLOCK_M 32, default warps)                         <- the lever
  B8 patched with num_warps 8
  D  stock plain decode, 24 seqs x 1 query token (3D)                <- per-byte reference
Gates (print PASS/FAIL): max |B - A| <= 3e-2 and no NaN on all lengths incl. last-segment edge cases; time(B) <= 0.70 x
time(A) at 39K. Also an fp32 torch reference on 2 sequences for absolute error of A and B.
"""
import argparse, math, os, sys, time, types
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", default="12000,39000,60000")
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

import vllm.v1.attention.ops.triton_unified_attention as tua
from vllm.v1.kv_cache_interface import KVQuantMode

SRC = open(tua.__file__).read()
OLD_TUNED = ("    if tuned_large_head:\n        BLOCK_M = 32\n        BLOCK_Q = BLOCK_M // num_queries_per_kv\n"
             "        launch_num_warps = 8\n        launch_num_stages = 2\n")
NEW_TUNED = OLD_TUNED + (
    "    # ARC patch: MTP verify batches (1 < q_len <= 4): one q-block per sequence + the split-KV (3D) path\n"
    "    spec_verify_3d = (\n"
    "        ARC_SPEC3D and 1 < max_seqlen_q <= 4 and num_queries_per_kv <= 8 and not tuned_large_head\n"
    "        and seq_threshold_3D is not None and q.shape[0] <= seq_threshold_3D\n"
    "        and num_seqs <= seq_threshold_3D\n"
    "    )\n"
    "    if spec_verify_3d:\n"
    "        BLOCK_M = ARC_BLOCK_M\n"
    "        BLOCK_Q = BLOCK_M // num_queries_per_kv\n"
    "        if ARC_WARPS:\n"
    "            launch_num_warps = ARC_WARPS\n")
OLD_3D = "        or max_seqlen_q > 1\n"
NEW_3D = "        or (max_seqlen_q > 1 and not spec_verify_3d)\n"


def patched_source(src):
    assert src.count(OLD_TUNED) == 1, "tuned_large_head block not found (vLLM version mismatch)"
    assert src.count(OLD_3D) == 1, "use_3d max_seqlen_q clause not found (vLLM version mismatch)"
    return src.replace(OLD_TUNED, NEW_TUNED).replace(OLD_3D, NEW_3D)


def load_patched(block_m=32, warps=0):
    mod = types.ModuleType("arc_tua_patched")
    mod.__dict__.update(ARC_SPEC3D=True, ARC_BLOCK_M=block_m, ARC_WARPS=warps)
    mod.__file__ = tua.__file__
    exec(compile(patched_source(SRC), tua.__file__ + " (arc patched)", "exec"), mod.__dict__)
    mod.__dict__.update(ARC_SPEC3D=True, ARC_BLOCK_M=block_m, ARC_WARPS=warps)
    return mod


dev = torch.device("cuda")
torch.manual_seed(a.seed)
NQ, NKV, HD, BS, NSEQ, SEGS = 6, 1, 256, 1600, 24, 16
FP8 = torch.float8_e4m3fn


def build(lens, qlen):
    nblk = [math.ceil(L / BS) for L in lens]
    total = sum(nblk) + 4
    kv = (torch.randn(total, BS, NKV, 2 * HD, device=dev, dtype=torch.bfloat16) * 0.5).to(FP8)
    k, v = kv[..., :HD], kv[..., HD:]
    perm = torch.randperm(total, device=dev, dtype=torch.int32)
    bt = torch.zeros(len(lens), max(nblk), dtype=torch.int32, device=dev)
    off = 0
    for i, n in enumerate(nblk):
        bt[i, :n] = perm[off:off + n]; off += n
    q = torch.randn(len(lens) * qlen, NQ, HD, device=dev, dtype=torch.bfloat16)
    cu = torch.arange(0, len(lens) * qlen + 1, qlen, dtype=torch.int32, device=dev)
    sl = torch.tensor(lens, dtype=torch.int32, device=dev)
    return q, k, v, bt, cu, sl


def call(mod, q, k, v, bt, cu, sl, qlen, segm):
    out = torch.empty_like(q)
    ones = torch.ones(1, dtype=torch.float32, device=dev).expand(sl.shape[0], NKV)
    mod.unified_attention(q=q, k=k, v=v, out=out, cu_seqlens_q=cu, max_seqlen_q=qlen, seqused_k=sl,
                          max_seqlen_k=int(sl.max()), softmax_scale=HD ** -0.5, causal=True, window_size=(-1, -1),
                          block_table=bt, softcap=0, q_descale=None, k_descale=ones, v_descale=ones,
                          seq_threshold_3D=128, num_par_softmax_segments=SEGS, softmax_segm_output=segm[0],
                          softmax_segm_max=segm[1], softmax_segm_expsum=segm[2], kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)
    return out


def timeit(fn, iters):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def ref(q, k, v, bt, L, qlen, i):
    nb = math.ceil(L / BS)
    K = k[bt[i, :nb].long()].reshape(-1, NKV, HD)[:L, 0].float()
    V = v[bt[i, :nb].long()].reshape(-1, NKV, HD)[:L, 0].float()
    Q = q[i * qlen:(i + 1) * qlen].float()                    # (qlen, NQ, HD)
    S = torch.einsum("qhd,kd->qhk", Q, K) * HD ** -0.5
    pos = torch.arange(L, device=dev)
    qpos = torch.arange(L - qlen, L, device=dev)
    S = S.masked_fill(pos[None, None, :] > qpos[:, None, None], float("-inf"))
    return torch.einsum("qhk,kd->qhd", torch.softmax(S, -1), V)


segm = (torch.empty(128, NQ, SEGS, HD, dtype=torch.float32, device=dev),
        torch.empty(128, NQ, SEGS, dtype=torch.float32, device=dev),
        torch.empty(128, NQ, SEGS, dtype=torch.float32, device=dev))
P32, P32w8 = load_patched(32, 0), load_patched(32, 8)
print(f"torch {torch.__version__}, device {torch.cuda.get_device_name()}, vLLM file {tua.__file__}")
ok = True
for C in [int(x) for x in a.ctx.split(",")]:
    seg_len = math.ceil(C / (SEGS * 16)) * 16
    lens = [C + (j * 997) % 3000 for j in range(NSEQ - 4)] + [15 * seg_len + 1, 15 * seg_len + 2, 14 * seg_len + 1, C]
    q, k, v, bt, cu, sl = build(lens, 3)
    oA = call(tua, q, k, v, bt, cu, sl, 3, segm)
    oB = call(P32, q, k, v, bt, cu, sl, 3, segm)
    oB8 = call(P32w8, q, k, v, bt, cu, sl, 3, segm)
    diff = (oA.float() - oB.float()).abs().max().item()
    nan = int(torch.isnan(oB).any()) + int(torch.isnan(oB8).any())
    errA = errB = 0.0
    for i in (0, NSEQ - 3):
        r = ref(q, k, v, bt, lens[i], 3, i)
        errA = max(errA, (oA[i * 3:(i + 1) * 3].float() - r).abs().max().item())
        errB = max(errB, (oB[i * 3:(i + 1) * 3].float() - r).abs().max().item())
    tA = timeit(lambda: call(tua, q, k, v, bt, cu, sl, 3, segm), a.iters)
    tB = timeit(lambda: call(P32, q, k, v, bt, cu, sl, 3, segm), a.iters)
    tB8 = timeit(lambda: call(P32w8, q, k, v, bt, cu, sl, 3, segm), a.iters)
    q1, k1, v1, bt1, cu1, sl1 = build(lens, 1)
    tD = timeit(lambda: call(tua, q1, k1, v1, bt1, cu1, sl1, 1, segm), a.iters)
    kv_gb = sum(lens) * 2 * HD / 1e9
    good = diff <= 3e-2 and nan == 0 and (C < 30000 or tB <= 0.70 * tA)
    ok &= good
    print(f"ctx ~{C:6d}: KV {kv_gb:5.2f} GB/layer-head | A 2D {tA:7.3f} ms ({kv_gb / tA:6.1f} GB/s/pass-equiv) | B 3D/BM32 {tB:7.3f} ms "
          f"(x{tB / tA:.2f}) | B8 {tB8:7.3f} ms | D decode q1 {tD:7.3f} ms | max|B-A| {diff:.2e} errA {errA:.2e} errB {errB:.2e} "
          f"NaN {nan} -> {'PASS' if good else 'FAIL'}")
print("ATTN_SPEC3D_GATE", "PASS" if ok else "FAIL")
print("Per decode step the model runs this 17x per GPU (16 target layers + MTP); multiply the ms by 17 to compare with "
      "the ~70-90 ms KV term of the el1 step model at 24 x 39K.")
