# Step-cost model for speculative decoding on Kaggle-like 4xL4 TP4, C=24, calibrated on OUR measurements.
# Sources (VERIFIED, files):
#   rental G1 (work_2026-10-07/qwen38/g2_results/results.jsonl): nospec C24 short 419.1 / 32K 270.2 tok/s;
#       MTP k=2 C24 short 613.6 (per-token accept .774) / 32K 400.1 (accept .801)
#   MTP k=3 (G2c run, g2c_gen.txt counters): per-token accept ~0.70, tau3 ~3.10; throughput by phase 543/514/396
#       vs k=2 553/491/399 (QWEN_HYBRID_RESEARCH_2026-10-07.md) -> ratio ~1.00
#   Kaggle v4 commit vllm_server.log: MTP k=2 agg tau 2.44 (per-token .72)
import itertools, math
C = 24
def tps(T, tau): return C * tau / T * 1000.0
res = {}
for ctx, T0, R2, a2 in [("short", 24/419.1*1000, 613.6, .774), ("32K", 24/270.2*1000, 400.1, .801)]:
    tau2 = 1 + 2*a2
    T2 = C*tau2/R2*1000
    delta = (T2 - T0)/2          # cost per extra draft position for MTP (verify 24 tok + 1 MTP pass)
    # k=3 consistency check
    tau3 = 3.10
    R3_pred = tps(T0 + 3*delta, tau3)
    print(f"[{ctx}] T0 {T0:.1f} ms  T2 {T2:.1f} ms  delta/pos {delta:.1f} ms ({delta/T0:.3f} T0)  tau2 {tau2:.2f}  "
          f"MTP3 pred {R3_pred:.0f} vs MTP2 {R2:.0f} (measured ratio ~1.00)")
    rows = []
    for m, D, r, k in itertools.product([3, 5, 8, 10], [5, 10, 15, 20], [0.78, 0.82, 0.85, 0.88], range(2, 8)):
        v = delta - m                      # pure verify cost of 24 extra tokens
        if v <= 0: continue
        TD = T0 + k*v + D
        tauD = 1 + sum(r**i for i in range(1, k+1))
        rows.append((m, D, r, k, tps(TD, tauD)/R2))
    res[ctx] = rows
    # best k per (m,D,r)
    import collections
    best = collections.defaultdict(lambda: (0, None))
    for m, D, r, k, ratio in rows:
        key = (m, D, r)
        if ratio > best[key][0]: best[key] = (ratio, k)
    vals = sorted(b[0] for b in best.values())
    n = len(vals)
    print(f"   best-k ratio DFlash2/MTP2 over {n} (m,D,r) combos: min {vals[0]:.2f} p25 {vals[n//4]:.2f} "
          f"median {vals[n//2]:.2f} p75 {vals[3*n//4]:.2f} max {vals[-1]:.2f}")
    for r in [0.78, 0.82, 0.85, 0.88]:
        sub = [b for kk, b in best.items() if kk[2] == r]
        print(f"   r={r} (tau7={1+sum(r**i for i in range(1,8)):.2f}): best-k ratio range "
              f"{min(s[0] for s in sub):.2f}-{max(s[0] for s in sub):.2f}, best k {sorted(set(s[1] for s in sub))}")
    # k=7 fixed (DSpark must use k>=block 8-1; DFlash2 card uses 7)
    k7 = [x[4] for x in rows if x[3] == 7]
    k7.sort(); n7 = len(k7)
    print(f"   k=7 fixed: min {k7[0]:.2f} median {k7[n7//2]:.2f} max {k7[-1]:.2f}")
# H200 card cross-check: DFlash2 speedup over autoregressive at C=32 vs our MTP2 speedup over AR on L4 C=24
card_c32 = {"GSM8K": 1.45, "MATH-500": 1.30, "HumanEval": 1.16, "MBPP": 1.25, "MT-Bench": 1.01}
card_c8 = {"GSM8K": 2.84, "MATH-500": 2.85, "HumanEval": 2.67, "MBPP": 2.78, "MT-Bench": 2.27}
ours = (613.6/419.1, 400.1/270.2)
print("card DFlash2 vs AR, C=32 H200:", card_c32, "mean", round(sum(card_c32.values())/5, 2))
print("card DFlash2 vs AR, C=8  H200:", card_c8, "mean", round(sum(card_c8.values())/5, 2))
lc = math.log(24/8)/math.log(32/8)
interp = {t: card_c8[t]*(card_c32[t]/card_c8[t])**lc for t in card_c8}
print("log-log interp to C=24:", {t: round(v, 2) for t, v in interp.items()}, "mean", round(sum(interp.values())/5, 2))
print("our MTP2 vs AR on L4 C=24 (short, 32K):", tuple(round(x, 2) for x in ours))
print("implied DFlash2/MTP2 at C=24 if L4 behaved like H200:", {t: round(v/ours[0], 2) for t, v in interp.items()})
