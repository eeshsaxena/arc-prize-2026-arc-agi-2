"""verify/spec3d V1: refit the MTP2 decode step-time model on KAGGLE 4xL4 logs (not the 10-07 rental).

For every 10 s logger interval with Avg prompt throughput == 0 (pure decode), Waiting == 0, Running >= R_MIN,
step_ms = Running * mean_acceptance_length / gen_tok_s * 1000 ; per-GPU KV GB from the KV usage % with
N = 917.5 blocks/pool, 1600 tok/block, 9 GDN blocks per running seq (el1 accounting, matches 15.03x in the v7 log),
8192 B per token per GPU (16 attention layers x 512 B).
Fit step = a + b * KV_GB (OLS) per log and pooled; compare with the rental el1 fit 70.8 + 11.91 ms/GB.
"""
import re, sys, glob, json
import numpy as np

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
LOGS = sorted(glob.glob(ROOT + "work_2026-10-23/v4b_v*_commit/vllm_server.log")) + \
    sorted(glob.glob(ROOT + "work_2026-10-27/exp_f_kaggle/out/expf/server_*.log")) + \
    [ROOT + "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"]
N_BLK, BLK, G = 917.5, 1600, 9
R_MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 20
re_thr = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                    r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
re_acc = re.compile(r"Mean acceptance length: ([\d.]+)")
pooled = []
for f in LOGS:
    lines = open(f, errors="ignore").read().splitlines()
    pts = []
    for i, l in enumerate(lines):
        m = re_thr.search(l)
        if not m:
            continue
        pt, gt, run, wait, u = float(m[1]), float(m[2]), int(m[3]), int(m[4]), float(m[5]) / 100
        acc = None
        for l2 in lines[i + 1:i + 4]:
            m2 = re_acc.search(l2)
            if m2:
                acc = float(m2[1]); break
        if pt != 0 or wait != 0 or run < R_MIN or acc is None or gt <= 0:
            continue
        ctx_tok = u * N_BLK * BLK - run * G * BLK
        kvgb = ctx_tok * 8192 / 1e9
        step = run * acc / gt * 1000
        pts.append((kvgb, step, run, acc, gt, ctx_tok / run))
    tag = f.replace(ROOT, "")
    if len(pts) < 4:
        print(f"{tag:62s} n={len(pts):3d} (too few)")
        continue
    X = np.array(pts)
    A = np.c_[np.ones(len(X)), X[:, 0]]
    coef, *_ = np.linalg.lstsq(A, X[:, 1], rcond=None)
    print(f"{tag:62s} n={len(pts):3d} KV {X[:,0].min():4.1f}-{X[:,0].max():4.1f} GB ctx/seq {X[:,5].min()/1e3:4.1f}-{X[:,5].max()/1e3:4.1f}K "
          f"acc {X[:,3].mean():.2f} gen {X[:,4].mean():5.0f} tok/s -> step = {coef[0]:6.1f} + {coef[1]:5.2f} ms/GB")
    pooled += [p + (tag,) for p in pts]

X = np.array([p[:6] for p in pooled])
A = np.c_[np.ones(len(X)), X[:, 0]]
coef, *_ = np.linalg.lstsq(A, X[:, 1], rcond=None)
res = X[:, 1] - A @ coef
print(f"\nPOOLED n={len(X)}: step = {coef[0]:.1f} + {coef[1]:.2f} ms/GB (resid sd {res.std():.1f} ms); rental el1: 70.8 + 11.91")
A3 = np.c_[np.ones(len(X)), X[:, 0], X[:, 2]]
c3, *_ = np.linalg.lstsq(A3, X[:, 1], rcond=None)
print(f"POOLED with running term: step = {c3[0]:.1f} + {c3[1]:.2f} ms/GB + {c3[2]:.2f} ms/seq")
# bootstrap the slope
rng = np.random.default_rng(0)
bs = []
for _ in range(2000):
    idx = rng.integers(0, len(X), len(X))
    c, *_ = np.linalg.lstsq(A[idx], X[idx, 1], rcond=None)
    bs.append(c[1])
print(f"slope bootstrap 5-95%: {np.percentile(bs, 5):.2f} .. {np.percentile(bs, 95):.2f} ms/GB")
# binned table
print("\nbinned (pooled):")
for lo in range(0, 14, 2):
    s = X[(X[:, 0] >= lo) & (X[:, 0] < lo + 2)]
    if len(s):
        print(f"  KV {lo:2d}-{lo+2:2d} GB n={len(s):3d} step {s[:,1].mean():6.1f} ms  gen {s[:,4].mean():5.0f} tok/s  run {s[:,2].mean():4.1f} acc {s[:,3].mean():.2f}")
# implied KV share and fix gain using Kaggle slope
for b_fix in (7.94, 9.9):
    for ctx in (24_000, 39_000, 50_000):
        kv = 24 * ctx * 8192 / 1e9
        s0 = coef[0] + coef[1] * kv
        s1 = coef[0] + min(b_fix, coef[1]) * kv
        print(f"  Kaggle fit, fix slope {b_fix}: ctx {ctx//1000}K KV {kv:4.1f} GB step {s0:6.1f} -> {s1:6.1f} ms  gain {s0/s1-1:+.1%}")
