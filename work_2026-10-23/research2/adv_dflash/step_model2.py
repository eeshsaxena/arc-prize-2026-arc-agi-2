# Refined: DFlash2 config from HF (5 SWA layers, window 2048, 8 KV heads x128, bf16, 1.92B params, block 8).
# Draft pass cost D in [10,25] ms (5x5120/17408 layers on ~300 tok + lm_head/top-16 over 7 positions + gathers on PCIe TP4).
# MTP pass cost m in [3,8] ms. Acceptance: geometric r; MTP on our workload behaves like r~0.78 (Kaggle per-position .78/.61);
# card DFlash2/MTP-7 acceptance ratio 1.09-1.20 => r_D ~0.80-0.86 (central 0.82).
# KV-pool penalty: drafter weights ~0.96 GB/GPU + SWA KV ~0.25 GB/GPU vs ~9.6 GB/GPU pool (-12%) at max-len 81920 C24 -> -0..-5% tok/s.
import itertools, random, math, statistics, json
sys_path = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results'
import sys; sys.path.insert(0, sys_path)
from model_v4h import run
C = 24
def tps(T, tau): return C*tau/T*1000
ctxs = {"short": (24/419.1*1000, 613.6, .774), "32K": (24/270.2*1000, 400.1, .801)}
random.seed(1)
def draw(kfixed=None):
    w_short = random.uniform(0.15, 0.35)   # share of decode time spent at short context
    m = random.uniform(3, 8); D = random.uniform(10, 25)
    r = random.triangular(0.77, 0.87, 0.82)
    lc = random.uniform(0.92, 1.02)        # long-context / ARC multiplier on r-derived tau (SWA-2048 drafter, T=0.6)
    kv_pen = random.uniform(0.95, 1.0)
    out = []
    for name, (T0, R2, a2) in ctxs.items():
        tau2 = 1+2*a2; T2 = C*tau2/R2*1000; delta = (T2-T0)/2; v = delta - m
        best = 0
        for k in ([kfixed] if kfixed else range(2, 8)):
            tauD = 1 + (sum(r**i for i in range(1, k+1)))*lc
            ratio = tps(T0 + k*v + D, tauD)/R2
            best = max(best, ratio)
        out.append(best)
    return (w_short*out[0] + (1-w_short)*out[1]) * kv_pen
res = {}
for label, kf in [("DFlash2 best k (if k<7 allowed)", None), ("DFlash2/DSpark k=7 fixed", 7)]:
    xs = sorted(draw(kf) for _ in range(20000))
    n = len(xs)
    q = lambda p: xs[int(p*(n-1))]
    p15 = sum(x >= 1.15 for x in xs)/n; p25 = sum(x >= 1.25 for x in xs)/n
    mean = sum(xs)/n
    res[label] = dict(p05=q(.05), p25=q(.25), median=q(.5), p75=q(.75), p95=q(.95), mean=mean, P_ge_1_15=p15, P_ge_1_25=p25)
    print(label, {k: round(v, 3) for k, v in res[label].items()})
# points: v5 central model, shrink 0.6
kw = dict(T_switch=420, rate_mult=1.38, tok_mult=1.27, route_votes=3)
base = run(R=347, **kw)['E']
def pts(mult): return 0.6*(run(R=347*mult, **kw)['E'] - base)
for label, kf in [("DFlash2 best k (if k<7 allowed)", None), ("DFlash2/DSpark k=7 fixed", 7)]:
    xs = [draw(kf) for _ in range(3000)]
    unconditional = statistics.mean(pts(x) for x in xs)
    gated = statistics.mean(pts(x) if x >= 1.15 else 0.0 for x in xs)   # adopt only if A/B shows >= +15%
    print(f"{label}: E[pts] if always adopted {unconditional:+.2f}; E[pts] with >=15% gate {gated:+.2f}")
