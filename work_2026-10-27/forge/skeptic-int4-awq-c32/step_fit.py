"""Skeptic check for lever int4-awq-c32: does adding streams (C24 -> C32) buy throughput on Kaggle 4xL4
once KV is not starved?  Fit the decode step time on OUR Kaggle vLLM logs (FP8, TP4, MTP k=2, TRITON_ATTN):
    step_ms = a + c * Running + k * (KV tokens resident, millions)
step_ms is recovered from the SpecDecoding line that follows each Engine stats line:
    seq-steps/s = Drafted_throughput / 2  (k=2 drafts per seq per step)  ->  step = Running / (Drafted/2)
Only pure-decode windows are used: prompt throughput 0, Waiting 0, Running unchanged vs the previous window.
Read-only on inputs; writes nothing except stdout (tee'd to step_fit_output.txt)."""
import re, glob, statistics, sys
import numpy as np

R = r'C:/Users/eeshs/Downloads/arc-prize-2026/'
LOGS = {
    'expT_g2c_61K': R + 'work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log',
    'v7_commit': R + 'work_2026-10-23/v4b_v7_commit/vllm_server.log',
    'v6_commit': R + 'work_2026-10-23/v4b_v6_commit/vllm_server.log',
    'v5_commit': R + 'work_2026-10-23/v4b_v5_commit/vllm_server.log',
    'v4_commit': R + 'work_2026-10-23/v4b_v4_commit/vllm_server.log',
    'expF2_A': R + 'work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned.log',
    'expF2_A3': R + 'work_2026-10-27/exp_f_kaggle/out2/expf/server_A3_tuned.log',
    'expF2_A_2': R + 'work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned_2.log',
    'exp1_pilot': R + 'work_2026-10-27/exp1_pilot_kaggle/out/exp1/vllm_server.log',
}
eng = re.compile(r'Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, '
                 r'Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%')
spec = re.compile(r'Mean acceptance length: ([\d.]+).*?Drafted throughput: ([\d.]+) tokens/s')
pool_re = re.compile(r'GPU KV cache size: ([\d,]+) tokens')

rows = []
for name, path in LOGS.items():
    try:
        txt = open(path, encoding='utf-8', errors='replace').read()
    except FileNotFoundError:
        print('missing', name); continue
    # EXP-F v2 logs are kaggle json-lines dumps; strip json escapes cheaply
    txt = txt.replace('\\n', '\n')
    pools = [int(p.replace(',', '')) for p in pool_re.findall(txt)]
    pool = pools[-1] if pools else 1231485
    lines = txt.splitlines()
    prevR = None
    for i, ln in enumerate(lines):
        m = eng.search(ln)
        if not m:
            continue
        P, G, Rn, W, K = float(m[1]), float(m[2]), int(m[3]), int(m[4]), float(m[5])
        s = None
        for j in range(i + 1, min(i + 4, len(lines))):
            s = spec.search(lines[j])
            if s: break
            if eng.search(lines[j]): s = None; break
        ok = s is not None and P == 0.0 and W == 0 and prevR == Rn and Rn >= 3
        prevR = Rn
        if not ok:
            continue
        L, D = float(s[1]), float(s[2])
        if D <= 0: continue
        step = Rn / (D / 2.0) * 1000.0
        if step > 300.0:  # stalled windows (G/R ~1.5 tok/s: engine busy with something not logged as prompt tokens)
            continue
        kvtok = K / 100.0 * pool / 1e6
        rows.append((name, Rn, kvtok, step, L, G))
print('usable pure-decode windows:', len(rows))
by = {}
for r in rows: by.setdefault(r[0], []).append(r)
for k, v in by.items():
    print(f'  {k:14s} n={len(v):4d} R {min(x[1] for x in v)}-{max(x[1] for x in v)}  KV {min(x[2] for x in v):.2f}-{max(x[2] for x in v):.2f}M'
          f'  step median {statistics.median(x[3] for x in v):.1f} ms  accept-len median {statistics.median(x[4] for x in v):.2f}')

def fit(sub, label):
    X = np.array([[1.0, r[1], r[2]] for r in sub]); y = np.array([r[3] for r in sub])
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta; r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    # bootstrap CI
    rng = np.random.default_rng(0); bs = []
    for _ in range(400):
        idx = rng.integers(0, len(sub), len(sub)); b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None); bs.append(b)
    bs = np.array(bs); lo = np.percentile(bs, 5, axis=0); hi = np.percentile(bs, 95, axis=0)
    print(f'{label}: n={len(sub)}  step = {beta[0]:.1f} + {beta[1]:.2f}*R + {beta[2]:.1f}*KV[M tok]   R2={r2:.3f}')
    print(f'      90% CI  a [{lo[0]:.1f},{hi[0]:.1f}]  c [{lo[1]:.2f},{hi[1]:.2f}] ms/seq  k [{lo[2]:.1f},{hi[2]:.1f}] ms/Mtok')
    return beta, bs

print()
b_t, bs_t = fit(by.get('expT_g2c_61K', []), 'EXP-T (real 61K-cap G2c workload, R 3-24)')
allr = [r for r in rows]
b_a, bs_a = fit(allr, 'ALL Kaggle FP8 logs pooled')

# Throughput C24 -> C32 at the v7 operating point: per-stream mean resident context 36.2K (kv_demand_sim: 0.87M at C24)
ctx = 0.87 / 24
print('\nPrediction at v7 operating point (36.2K mean resident ctx/stream), FP8, KV not starved, same acceptance:')
for lab, b, bs in (('EXP-T fit', b_t, bs_t), ('pooled fit', b_a, bs_a)):
    def thr(beta, C):
        st = beta[0] + beta[1] * C + beta[2] * C * ctx
        return C / st
    g = thr(b, 32) / thr(b, 24)
    gs = np.array([thr(x, 32) / thr(x, 24) for x in bs])
    print(f'  {lab}: step C24 {b[0]+b[1]*24+b[2]*24*ctx:.0f} ms, C32 {b[0]+b[1]*32+b[2]*32*ctx:.0f} ms -> tok/s ratio C32/C24 = {g:.3f}'
          f'  (90% boot {np.percentile(gs,5):.3f}-{np.percentile(gs,95):.3f})')
