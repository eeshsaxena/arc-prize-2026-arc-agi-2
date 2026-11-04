"""engine_tput_model.py: [M] steady-decode throughput model for four serving paths on Kaggle 4x L4,
against our calibrated Qwen3.8-27B FP8 / vLLM 0.27.1 baseline (work_2026-10-27/forge/tbx/qb-admission/qb_engine.py).

Method: each path's decode step = sum of byte reads / effective bandwidth + collective latencies + drafting + host,
every term with a range; Monte Carlo (20,000 draws) gives p10/p50/p90. Two published anchors CALIBRATE the bottom-up
method before it is applied to L4 (section "anchors"): the same code is run on the anchor's hardware and its
over-prediction factor is carried, with its spread, into the L4 numbers.
  anchor X1 [V exllamav3 issue #435, raw/exl3/issues/i435.md]: exllamav3 TP2 (nccl) 2x RTX 3090, Qwen3.8-27B EXL3 8 bpw,
     Q4 KV, MTP, 4 concurrent sequences at ~120K: 30.8 tok/s per sequence = 123 tok/s aggregate.
  anchor X2 [V exllamav3 issue #568]: exllamav3 TP2 2x T4 (Kaggle), no P2P, 27B EXL3 4.0 bpw, single stream, no draft:
     18-19 tok/s.
  anchor M1 [V Merlin README, design point]: Merlin 3.0 Flash-Next W4A16 TP2xPP2+EP, 4x RTX 3090 P2P, 6 x 127K: 574.5 tok/s.
  anchor M2 [V Merlin README Models table]: same, 8 agents x 16K follow-ups: 638 tok/s (short overlap window: loose).
Labels: [V] read from a primary source (paths in MINER_ENGINE.md), [M] arithmetic here, [U] guess / unverified.

Run: python engine_tput_model.py   (stdlib only, CPU, a few seconds)
"""
import math
import random
import statistics

random.seed(20261028)
NS = 20000
U = random.uniform

# ---------------------------------------------------------------- hardware
HW = {
    #        peak GB/s per GPU, collective latency range (ms) for the path's backend, host-slowness factor
    "L4":   dict(bw=300e9, tau_native=(0.10, 0.30), tau_nccl2=(0.06, 0.15), host=1.0),
    "3090": dict(bw=936e9, tau_native=(0.05, 0.15), tau_nccl2=(0.02, 0.06), host=1.0),
    "T4":   dict(bw=320e9, tau_native=(0.15, 0.35), tau_nccl2=(0.10, 0.25), host=1.5),  # 4 vCPU host, 70 W cap
}

# ---------------------------------------------------------------- baseline (calibrated on Kaggle 4xL4) [V qb_engine.py]
A0, AR, BKV, ACC27 = 62.0, 2.33, 6.12, 2.5
KV27_B_PER_TOK_GPU = 8192
MEASURED_C24 = 391.0     # EXP-F v2 steady decode C24, 32K pad + 16K decode [V HANDOFF.md line 100]


def base_tps(C, L, acc=ACC27):
    kv_gb = C * L * KV27_B_PER_TOK_GPU / 1e9
    step = A0 + AR * C + BKV * kv_gb
    return C * acc / step * 1000.0, step


# ---------------------------------------------------------------- model facts
# Flash-Next [V kibuna qw-mirror-d config.json]: 48 layers = 36 GDN + 12 QSA, 512 experts top-10, expert dim 640,
# hidden 2560, GDN 48 v-heads x 128 x 128, QSA 2 KV heads x 256, budget 2,048 tokens, pooled keys per 4 tokens.
# Qwen3.8-27B [V work_2026-10-23/qwen38_tokenizer/config.json]: 64 layers = 48 GDN + 16 full attention (4 KV x 256),
# hidden 5120, GDN 48 v-heads x 128 x 128, vocab 248,320.
N_EXPERTS, TOPK, EXPERT_PARAMS = 512, 10, 3 * 2560 * 640
GDN_ELEMS = 48 * 128 * 128
QSA_BUDGET = 2048
QSA_FP16_B = 2 * 256 * 2 * 2      # bytes per token per QSA layer, fp16 K+V
POOLED_B = 128 * 2 / 4            # fp16 pooled indexer key, per token per layer [V exllamav3 cache/qsa.py]


def frac(n):
    """expected fraction of 512 experts touched by n routed tokens (uniform routing: an upper bound) [M]"""
    return 1.0 - (1.0 - TOPK / N_EXPERTS) ** max(n, 0.0)


# ---------------------------------------------------------------- exllamav3 bottom-up (P1 and anchors X1/X2)
def exl3_fn(C, L, k, hw, kv="fp16", ranks=4, parts=False):
    """Flash-Next EXL3 3.05 bpw, TP over `ranks` GPUs with expert-parallel MoE [V block_sparse_mlp.py], QSA layers
    whole on one rank [V attn.py 1245], native CPU-assisted all-reduce [V model_tp_backend.py]."""
    h = HW[hw]
    E = N_EXPERTS * EXPERT_PARAMS * 48 * 3.05 / 8            # ~46 GB routed experts [M]
    E_mtp = N_EXPERTS * EXPERT_PARAMS * 3.0 / 8
    bw = h["bw"] * U(0.57, 0.80)        # EXL3 GEMV: 0.73 of peak on 4090 at S=1 [V rel v1.5.0 table]; L4 72 W cap [U]
    gbw = h["bw"] * U(0.40, 0.73)       # gathered sparse attention [U]
    imb = U(1.03, 1.15)
    q_eff = 1 + k * U(0.5, 1.0)
    acc = {0: 1.0, 2: U(2.1, 2.6), 3: U(2.3, 2.9)}[k]
    tau = U(*h["tau_native"]) * 1e-3
    rows = C * (1 + k)
    t_exp = (E / ranks) * frac(C * q_eff) * imb / bw
    t_dense = U(0.6e9, 1.0e9) * 4 / ranks / bw
    t_gdn = C * (36 * GDN_ELEMS * 2 / ranks) * 2 / bw
    gather = rows * QSA_BUDGET * QSA_FP16_B * (U(0.55, 1.0) if kv == "q8" else 1.0)
    t_qsa = 12 * ((gather + C * L * POOLED_B) / gbw + U(0.05, 0.15) * 1e-3)
    t_coll = U(96, 110) * tau
    t_draft = k * (4 * tau + (E_mtp / ranks) * frac(C) * imb / bw
                   + C * QSA_BUDGET * QSA_FP16_B / gbw + 0.4e9 / ranks / bw + U(0.5, 1.5) * 1e-3)
    t_host = (C * U(0.10, 0.30) + U(1.0, 3.0)) * 1e-3 * h["host"]
    step = t_exp + t_dense + t_gdn + t_qsa + t_coll + t_draft + t_host
    if parts:
        return dict(exp=t_exp, qsa=t_qsa, coll=t_coll, draft=t_draft, gdn=t_gdn, dense=t_dense, host=t_host, step=step)
    return C * acc / step


def exl3_27b(C, L, k, hw, bpw, kv_bytes_per_tok_layer, ranks=2):
    """Qwen3.8-27B dense EXL3, TP over `ranks` GPUs, same constants as exl3_fn (anchors X1, X2)."""
    h = HW[hw]
    W = 27.8e9 * bpw / 8
    bw = h["bw"] * U(0.57, 0.80)
    abw = h["bw"] * U(0.40, 0.73)
    acc = {0: 1.0, 2: U(2.1, 2.6), 3: U(2.3, 2.9), 4: U(2.5, 3.3)}[k]
    tau = U(*h["tau_native"]) * 1e-3
    t_w = W / ranks / bw
    t_attn = 16 * C * L * 4 * kv_bytes_per_tok_layer / ranks / abw   # paged dense attention, KV read once per sequence
    t_gdn = C * (48 * GDN_ELEMS * 2 / ranks) * 2 / bw
    t_coll = U(128, 140) * tau
    t_draft = k * (4 * tau + (0.45e9 * bpw / 8 + 248320 * 5120 * bpw / 8) / ranks / bw + U(0.5, 1.5) * 1e-3)
    t_host = (C * U(0.10, 0.30) + U(1.0, 3.0)) * 1e-3 * h["host"]
    step = t_w + t_attn + t_gdn + t_coll + t_draft + t_host
    return C * acc / step


# ---------------------------------------------------------------- Merlin / vLLM bottom-up (P3 and anchors M1/M2)
def merlin_fn(C, L, hw, k=3, acc_rng=(2.3, 2.9)):
    """Flash-Next W4A16, TP2 x PP2 + EP, FP8 KV, MTP k=3 (Merlin's FN profile on 24 GB cards) [V hardware-matrix]."""
    h = HW[hw]
    E = N_EXPERTS * EXPERT_PARAMS * 48 * 4.125 / 8           # ~62 GB W4A16 g128 experts [M]
    bw = h["bw"] * U(0.70, 0.88)        # Marlin W4A16 [U]
    gbw = h["bw"] * U(0.40, 0.73)
    imb = U(1.03, 1.15)
    q_eff = 1 + k * U(0.5, 1.0)
    acc = U(*acc_rng)
    n_mb = C / 2                        # two PP micro-batches in flight
    t_exp = (E / 4) * frac(n_mb * q_eff) * imb / bw
    t_dense = U(1.5e9, 3.0e9) / 2 / bw
    t_gdn = n_mb * 18 * GDN_ELEMS * 4 / 2 * U(2, 5) / bw     # fp32 state, TP2, half the layers per stage
    rows = n_mb * (1 + k)
    t_qsa = 6 * (rows * QSA_BUDGET * QSA_FP16_B / 4 + n_mb * L * 32) / gbw   # FP8 KV, 1 of 2 KV heads per GPU
    t_coll = 48 * U(*h["tau_nccl2"]) * 1e-3 + U(0.1, 0.3) * 1e-3
    stage = t_exp + t_dense + t_gdn + t_qsa + t_coll
    t_draft = k * U(2.0, 4.0) * 1e-3 * (300e9 / h["bw"]) ** 0.5
    step = 2 * stage * U(1.0, 1.3) + t_draft + U(3e-3, 8e-3)
    return C * acc / step


# ---------------------------------------------------------------- llama.cpp (P2)
def llama_fn(C, L, pipelined=False):
    E = 44e9                            # IQ3_XXS shard 1 = 47.0 GB [V HF tree]; experts ~44 GB [M]
    bw = 300e9 * U(0.33, 0.67)          # IQ lookup-table decode "dominates inference" [V ISTA card]; size [U]
    gbw = 300e9 * U(0.40, 0.73)
    t_exp = E * frac(C) / bw            # --split-mode layer: the GPUs run one after another
    t_dense = U(2.0e9, 3.0e9) / bw
    t_gdn = C * 36 * GDN_ELEMS * 4 * 2 / (300e9 * U(0.67, 0.87))
    t_qsa = 12 * C * (QSA_BUDGET * QSA_FP16_B + L * POOLED_B) / gbw
    if pipelined:                       # 4 ubatches overlapping across GPUs [U: unshown for decode]
        ov = U(2.0, 3.2)
        t_exp = 4 * E * frac(C / 4) / bw / ov
        t_dense, t_gdn, t_qsa = 4 * t_dense / ov, t_gdn / ov, t_qsa / ov
    step = t_exp + t_dense + t_gdn + t_qsa + U(3e-3, 8e-3)
    return C / step


# ---------------------------------------------------------------- Merlin + 27B (P4)
def merlin_27b(C, L, w4=False):
    kv_gb = C * L * KV27_B_PER_TOK_GPU / 1e9
    a0 = A0 - (U(8, 15) if w4 else 0.0)                     # W4A16 halves the ~28 ms FP8 weight read [M]
    p2p = U(0, 10) if random.random() < 0.3 else 0.0         # IPC all-reduce only if Kaggle L4 exposes P2P [U]
    kern = U(0.85, 1.0)                                       # vLLM 0.28-0.32 GDN/MTP kernels, MRV2 [U]
    step = ((a0 - p2p) + AR * C + BKV * kv_gb) * kern
    drafter = U(0.85, 1.05)    # DFlash2/DSpark vs MTP-2 at C24 on L4 [V round-2 0.85-0.93; U adaptive verification]
    return C * ACC27 / step * 1000.0 * drafter


# ---------------------------------------------------------------- helpers
def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def dist(fn, *a, **kw):
    return [fn(*a, **kw) for _ in range(NS)]


def show(label, xs, ref=None):
    s = f"{label:58s} p10/p50/p90 = {pct(xs,10):6.0f} / {pct(xs,50):6.0f} / {pct(xs,90):6.0f}"
    if ref:
        s += f"   (measured {ref:.0f}: model/measured p50 = {pct(xs,50)/ref:.2f})"
    print(s)


if __name__ == "__main__":
    print("== BASELINE 27B FP8 vLLM 0.27.1 on 4xL4 (qb_engine step model, ACC 2.5) [V/M]")
    for C in (8, 16, 24, 32):
        t, s = base_tps(C, 40000)
        print(f"   C={C:2d} L=40K  {t:5.0f} tok/s  step {s:5.1f} ms")
    print(f"   measured C24 steady decode {MEASURED_C24:.0f} tok/s; the model is "
          f"{(MEASURED_C24 / base_tps(24, 40000)[0] - 1) * 100:.0f}% low, so ratios below are model/model\n")

    print("== ANCHORS: run the bottom-up code on the anchor's own hardware")
    x1 = dist(exl3_27b, 4, 120000, 2, "3090", 8.0, 2 * 256 * 2 * 0.53, ranks=2)   # Q4 KV ~0.53 B/elem incl. scales
    show("X1 exl3 27B 8bpw TP2 2x3090, Q4 KV, MTP~2, 4 x 120K", x1, 123.0)
    x1b = dist(exl3_27b, 4, 120000, 4, "3090", 8.0, 2 * 256 * 2 * 0.53, ranks=2)
    show("X1 same, if MTP drafts 4 tokens (exl3 default size 4)", x1b, 123.0)
    x2 = dist(exl3_27b, 1, 4000, 0, "T4", 4.0, 2 * 256 * 2 * 2, ranks=2)
    show("X2 exl3 27B 4bpw TP2 2xT4 no P2P, S=1, no draft", x2, 18.5)
    m1 = dist(merlin_fn, 6, 127000, "3090", 3, (2.4, 3.4))
    show("M1 Merlin FN W4A16 4x3090 P2P, 6 x 127K", m1, 574.5)
    m2 = dist(merlin_fn, 8, 16000, "3090", 3, (2.4, 3.4))
    show("M2 Merlin FN W4A16 4x3090 P2P, 8 agents x 16K (loose)", m2, 638.0)
    k_exl = [123.0 / v for v in x1] + [123.0 / v for v in x1b]   # calibration: measured / model, both MTP readings
    k_exl2 = [18.5 / v for v in x2]
    k_mer = [574.5 / v for v in m1] + [638.0 / v for v in m2]
    print(f"   calibration measured/model: exl3 batched X1 p10/p50/p90 = {pct(k_exl,10):.2f}/{pct(k_exl,50):.2f}/"
          f"{pct(k_exl,90):.2f}; exl3 S=1 X2 {pct(k_exl2,50):.2f}; Merlin M1+M2 {pct(k_mer,10):.2f}/"
          f"{pct(k_mer,50):.2f}/{pct(k_mer,90):.2f}\n")

    def calibrated(raw, kcal):
        return [r * random.choice(kcal) for r in raw]

    rows = []
    print("== PATHS on Kaggle 4xL4, L = 40K mean live context; ratio = path / baseline model at the same C")
    for lab, fn, args, kw, kc in (
        ("P1 exl3 FN 3.05bpw TP4 MTP2 fp16-KV C24", exl3_fn, (24, 40000, 2, "L4"), {}, k_exl),
        ("P1 exl3 FN 3.05bpw TP4 MTP2 fp16-KV C32", exl3_fn, (32, 40000, 2, "L4"), {}, k_exl),
        ("P1 exl3 FN 3.05bpw TP4 MTP2 Q8-KV   C24", exl3_fn, (24, 40000, 2, "L4"), {"kv": "q8"}, k_exl),
        ("P1 exl3 FN 3.05bpw TP4 no-MTP       C32", exl3_fn, (32, 40000, 0, "L4"), {}, k_exl),
        ("P2 llama.cpp IQ3_XXS layer split    C24", llama_fn, (24, 40000), {}, None),
        ("P2b llama.cpp ubatch-pipelined [U]  C24", llama_fn, (24, 40000), {"pipelined": True}, None),
        ("P3 Merlin FN W4A16 TP2xPP2 MTP3     C8 ", merlin_fn, (8, 40000, "L4"), {}, k_mer),
        ("P3 Merlin FN W4A16 TP2xPP2 MTP3     C14", merlin_fn, (14, 40000, "L4"), {}, k_mer),
        ("P4 Merlin 27B FP8 + DFlash2/DSpark  C24", merlin_27b, (24, 40000), {}, None),
        ("P4b Merlin 27B W4A16 + drafter      C24", merlin_27b, (24, 40000), {"w4": True}, None),
    ):
        C = args[0]
        b = base_tps(C, 40000)[0]
        raw = dist(fn, *args, **kw)
        cal = calibrated(raw, kc) if kc else raw
        rat_raw = [x / b for x in raw]
        rat = [x / b for x in cal]
        rows.append((lab, rat))
        print(f"{lab}  raw tok/s p50 {pct(raw,50):5.0f} (ratio {pct(rat_raw,50):.2f})  |  calibrated tok/s p10/p50/p90 "
              f"{pct(cal,10):4.0f}/{pct(cal,50):4.0f}/{pct(cal,90):4.0f}  ratio {pct(rat,10):.2f}/{pct(rat,50):.2f}/"
              f"{pct(rat,90):.2f}  P(>=1.3) {sum(r >= 1.3 for r in rat) / len(rat):.2f}")
    for C, k in ((24, 2), (32, 0)):
        comp = {}
        for _ in range(NS):
            for kk, vv in exl3_fn(C, 40000, k, "L4", parts=True).items():
                comp.setdefault(kk, []).append(vv * 1000)
        print(f"   P1 raw step components C{C} k={k}, median ms: " +
              " ".join(f"{kk}={statistics.median(vv):.1f}" for kk, vv in comp.items()))
    print()
    print("== POINTS if shipped inside the v7 pipeline (FORGE C2: +10% tokens = +0.20..0.38 pts, log-extended) [M]")
    for lab, rat in rows:
        for q, qlab in ((1.0, "same quality/token"), (0.73, "AA quality/token 0.73")):
            if lab.startswith(("P2", "P4")) and q != 1.0:
                continue
            pts = [U(0.20, 0.38) * math.log(max(r * q, 1e-3)) / math.log(1.1) for r in rat]
            print(f"   {lab}  {qlab:22s} delta pts p10/p50/p90 = {pct(pts,10):+5.2f} / {pct(pts,50):+5.2f} / "
                  f"{pct(pts,90):+5.2f}")
    need = 69.44 - 35.5
    print(f"\n   gold needs ~+{need:.1f} pts over the expected 35.5 final; at C2 that is a token multiple of "
          f"{1.1 ** (need / 0.28):.1e}: the engine alone is not a gold lever.")
