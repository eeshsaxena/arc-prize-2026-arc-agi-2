"""engine-layout EL1: KV block accounting (TP4 vs TP2 layouts, none vs align mamba mode, MTP k) and the
step-time model re-fit on the 10-07 rental points using contexts derived from the measured KV usage.

Sources (all read-only):
  work_2026-10-23/v4b_v7_commit/vllm_server.log : KV 11.9 GiB/GPU, 1,231,485 tokens = 15.03 x 81,920,
      block 1600 tok, 'Add 3 padding layers', 7.1 GiB weights, 1.52 GiB peak act, 0.83 GiB graphs, 0.94 -> 20.71 GiB
  vLLM v0.27.1 kv_cache_interface.py MambaSpec.max_memory_usage_bytes: none -> (1+num_spec) pages,
      align -> (2+num_spec) pages per GDN group per running request (forge/engine-layout/vllm_src/)
  work_2026-10-07/qwen38/g2_results/results.jsonl : rental tok/s, acceptance, kv_usage_mean
"""
import json, math

GiB = 1024 ** 3
# ---------------------------------------------------------------- TP4 calibration from the v7 log
KV_GIB_TP4 = 11.9
PAGE_TP4 = 1600 * 512            # attention page per layer per GPU at TP4: 1600 tok x (K+V) x 1 head x 256 x 1 B
LAYERS_PER_GROUP = 17            # 48 GDN (+3 pad) / 17 attention incl. MTP -> 4 groups of 17 ('Add 3 padding layers')
N_TP4 = KV_GIB_TP4 * GiB / (LAYERS_PER_GROUP * PAGE_TP4)
ATT_BLOCKS_MAXLEN = math.ceil(81920 / 1600)
print(f"TP4 blocks per GPU-pool N = {N_TP4:.1f}")
for g in (3, 6, 9, 12):
    print(f"  per-request blocks at 81,920 with {g} GDN blocks: {ATT_BLOCKS_MAXLEN + g} -> max conc {N_TP4 / (ATT_BLOCKS_MAXLEN + g):.2f}"
          + ("   <- log says 15.03x" if g == 9 else ""))
G = {"none_k2": 9, "align_k2": 12, "none_k1": 6, "align_k1": 9, "none_k0": 3}

def att_capacity_tokens(n_blocks, n_seqs, g):
    return max(0.0, n_blocks - n_seqs * g) * 1600

print("\nAttention capacity left for 24 running sequences (TP4, FP8):")
for k, g in G.items():
    cap = att_capacity_tokens(N_TP4, 24, g)
    print(f"  {k:9s} GDN blocks/seq {g:2d}: {cap / 1e6:.3f}M tokens = {cap / 24 / 1e3:.1f}K mean ctx per seq "
          f"({(N_TP4 - 24 * g) / N_TP4 * 100:.1f}% of pool)")

# ---------------------------------------------------------------- TP2 replica memory model
def tp2_pool(weights_gib, act_gib=1.7, nontorch_gib=0.3, util=0.94, total_gib=22.03):
    budget = util * total_gib
    kv = budget - weights_gib - nontorch_gib - act_gib
    page = 2 * PAGE_TP4                      # 2 KV heads per GPU at TP2 (GDN page doubles too: 24 heads)
    n = kv * GiB / (LAYERS_PER_GROUP * page)
    return kv, n

print("\nTP2 replica (per GPU; 2 replicas on 4 GPUs):")
for name, w in (("FP8 official (2 x 7.1 GiB)", 14.2), ("INT4 cyankiwi AWQ g32 (~9.4 GiB)", 9.4),
                ("INT4 RedHat g128 (~8.6 GiB)", 8.6)):
    for act in (1.5, 2.0):
        kv, n = tp2_pool(w, act_gib=act)
        for ctx in (39000, 47000):
            seqs = n / (math.ceil(ctx / 1600) + 9)
            print(f"  {name:34s} act {act:.1f}: KV {kv:4.1f} GiB -> {n:5.0f} blocks; seqs at {ctx // 1000}K mean ctx: "
                  f"{seqs:4.1f}/replica, {2 * seqs:4.1f} total (TP4 FP8 today: {N_TP4 / (math.ceil(ctx / 1600) + 9):4.1f})")

# ---------------------------------------------------------------- step-time re-fit (10-07 rental, C=24)
rows = {json.loads(l)["tag"]: json.loads(l) for l in open(
    "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/g2_results/results.jsonl")}
def ctx_from_usage(u, g, n=24, nb=N_TP4):
    return (u * nb - n * g) * 1600 / n
pts = {}
for tag, g, spec in (("mtp2_c24_short", 9, 2), ("mtp2_c24_ctx32k", 9, 2), ("nospec_c24_short", 3, 0), ("nospec_c24_ctx32k", 3, 0)):
    r = rows[tag]
    tps = 1 + spec * (r["spec_acceptance"] or 0)
    step = 24 * tps / r["gen_tok_per_s"] * 1000
    ctx = ctx_from_usage(r["kv_usage_mean"], g)
    kvgb = 24 * ctx * 8192 / 1e9
    pts[tag] = (kvgb, step)
    print(f"{tag:18s} tok/s {r['gen_tok_per_s']:6.1f} tok/step/seq {tps:.2f} step {step:6.1f} ms  ctx {ctx / 1e3:5.1f}K  KV/GPU {kvgb:4.2f} GB")
def fit(a, b):
    (x1, y1), (x2, y2) = pts[a], pts[b]
    s = (y2 - y1) / (x2 - x1)
    return y1 - s * x1, s
a_m, b_m = fit("mtp2_c24_short", "mtp2_c24_ctx32k")
a_n, b_n = fit("nospec_c24_short", "nospec_c24_ctx32k")
print(f"\nfit MTP2:   step = {a_m:5.1f} ms + {b_m:5.2f} ms/GB  (QUANT_PLAN had 82 + 10.4)")
print(f"fit nospec: step = {a_n:5.1f} ms + {b_n:5.2f} ms/GB  (QUANT_PLAN had 46 + 5.9)")
print(f"KV slope ratio MTP2/nospec = {b_m / b_n:.2f}  (2D kernel, BLOCK_Q = 16//6 = 2 -> 2 q-blocks per 3-token verify)")
b_fix = b_n * (1 + 1 / 8)          # one KV pass (3D path) + the MTP layer's own KV (1/16 of the layers, 2 draft passes)
print(f"attention-fix slope (one pass at the no-spec 3D rate + drafter) = {b_fix:.2f} ms/GB")
print("\nPredicted tok/s at C=24 (rental scale; Kaggle runs ~0.9x):")
tps = 2.6
for ctx in (12_000, 24_000, 39_000, 50_000, 60_000):
    kv = 24 * ctx * 8192 / 1e9
    s0, s1 = a_m + b_m * kv, a_m + b_fix * kv
    print(f"  ctx {ctx // 1000:2d}K KV/GPU {kv:4.1f} GB: today {24 * tps / s0 * 1e3:5.0f} tok/s (step {s0:5.1f}); "
          f"attention fix {24 * tps / s1 * 1e3:5.0f} (step {s1:5.1f}) -> {s0 / s1 - 1:+.0%}")
# share of the step that is attention KV reading, today
kv39 = 24 * 39_000 * 8192 / 1e9
print(f"\nshare of a 24 x 39K step spent on the KV term today: {b_m * kv39 / (a_m + b_m * kv39):.0%}")

# ---------------------------------------------------------------- 2 x TP2 vs TP4 at equal sequences (decode, no KV limit)
print("\n2xTP2 vs TP4, decode step model (per-GPU bytes), 12 seqs per TP2 replica vs 24 on TP4, ctx 39K:")
BW = 250e9
for name, w_tp4 in (("FP8", 6.1e9), ("INT4", 3.1e9)):
    for ar_tp4_ms, ar_tp2_ms in ((6, 3), (16, 6), (32, 12)):
        kv = 24 * 39_000 * 8192 / 1e9        # same per-GPU KV bytes: 12 seqs x 2 heads == 24 seqs x 1 head
        t4 = a_m + b_m * kv - (6.1e9 - w_tp4) / BW * 1e3   # same-quant TP4 reference (INT4 TP4 reads 3.1 GB/GPU)
        t2 = t4 + w_tp4 / BW * 1e3 - (ar_tp4_ms - ar_tp2_ms)  # TP2 reads twice the per-GPU weights, cheaper AR
        print(f"  {name}: AR TP4 {ar_tp4_ms:2d} ms vs TP2 {ar_tp2_ms:2d} ms -> step TP4 {t4:5.1f}, TP2 {t2:5.1f} -> 2xTP2/TP4 = {t4 / t2:.2f}x "
              f"(and only if KV holds 12 seqs/replica)")
