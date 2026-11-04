"""Multi-turn throughput model for Qwen3.8-27B on 4x L4 (engine track, 2026-10-24).

All inputs are labelled:
  [V] measured on Kaggle / rental L4 in our own runs (see ENDGAME docs)
  [M] modelled here
  [U] unverified / external claim

Engine time per conversation = sum(gen tokens)/decode_rate + sum(recomputed prompt tokens)/prefill_rate,
scaled by the same end-to-end efficiency factor that turns our pure-decode median (476 tok/s)
into the 340 tok/s we actually get over a full single-turn run.
"""
import itertools

DECODE_MTP = 476.0     # [V] v5 commit, pure-decode windows at Running 24, MTP k=2, TP4 FP8
MTP_GAIN = 1.47        # [V] rental L4: MTP2 vs no-spec at C=24 = 1.46 (short) / 1.48 (32K)
PREFILL_2K = 1900.0    # [V] prefill under load with 2048-token budget (1.7-2.1K tok/s)
PREFILL_8K = 3000.0    # [U] guess for --max-num-batched-tokens 8192 (peak seen 6.5K)
EFF = 340.0 / 476.0    # [V] full-run tok/s / pure-decode median (tails, waves, preemption)

ENGINES = {
    # name: (decode tok/s, prefill tok/s, per-turn extra recompute (tokens) beyond new tool output, decode overhead factor)
    "vLLM0.27.1 no-cache MTP2 (today)":        (DECODE_MTP, PREFILL_2K, None, 1.00),
    "vLLM0.27.1 align+MTP2 no-async":          (DECODE_MTP, PREFILL_2K, 800 + 1600, 0.95 * 0.98),
    "vLLM0.27.1 align+MTP2 no-async b8192":    (DECODE_MTP, PREFILL_8K, 800 + 1600, 0.95 * 0.98),
    "vLLM0.27.1 align, MTP off":               (DECODE_MTP / MTP_GAIN, PREFILL_2K, 800, 0.98),
    "vLLM streaming-session MTP2 (in-proc)":   (DECODE_MTP, PREFILL_2K, 1, 1.00),
    "vLLM0.32.0 align+MTP2 (default on)":      (DECODE_MTP, PREFILL_8K, 800 + 1600, 0.98),
    # SGLang: extra_buffer keeps (5+4) fp32 GDN states per running request -> ~16 concurrent instead of 24.
    # Decode/seq at lower concurrency is a bit faster; aggregate ~0.8x of vLLM at C24 [M/U].
    "SGLang0.5.21 extra_buffer+MTP(3/1/4)":    (DECODE_MTP * 0.80, PREFILL_2K, 128 + 64, 1.00),
    # llama.cpp: 4 independent Q4_K_M replicas, 2-6 slots each, append-only slot reuse [M/U].
    "llama.cpp 4x Q4_K_M + draft-mtp":         (240.0 / EFF * 0.9, 600.0 * 4, 1, 1.00),
    "llama.cpp 4x Q4_K_M no spec":             (165.0 / EFF * 0.9, 600.0 * 4, 1, 1.00),
}

SCEN = {
    # name: (turns, task prompt P0, generated per turn G, tool output per turn T)
    "S0 single-turn 40K": (1, 4000, 40000, 0),
    "S1 6 turns x 6K gen": (6, 4000, 6000, 800),
    "S2 10 turns x 3K gen": (10, 4000, 3000, 1000),
    "S3 3 turns x 15K gen": (3, 4000, 15000, 1000),
}


def conv_cost(engine, scen):
    dec, pre, extra, ovh = ENGINES[engine]
    n, p0, g, t = SCEN[scen]
    gen = n * g
    prefill = p0
    for k in range(1, n):
        ctx = p0 + k * (g + t)
        if extra is None:          # no prefix reuse: whole context re-prefilled
            prefill += ctx
        else:
            prefill += min(ctx, t + extra)
    secs = gen / (dec * ovh) + prefill / pre
    return gen, prefill, secs / EFF


if __name__ == "__main__":
    base = {}
    print(f"{'engine':42s} " + " ".join(f"{s:>22s}" for s in SCEN))
    for e in ENGINES:
        cells = []
        for s in SCEN:
            gen, pf, secs = conv_cost(e, s)
            rate = gen / secs
            if e.startswith("vLLM0.27.1 no-cache") and s.startswith("S0"):
                base["single"] = rate
            cells.append(f"{rate:6.0f} t/s pf={pf/1e3:5.1f}K")
        print(f"{e:42s} " + " ".join(f"{c:>22s}" for c in cells))
    print("\nnew-generation tok/s per engine-conversation; 340 t/s = today's single-turn measured rate")
