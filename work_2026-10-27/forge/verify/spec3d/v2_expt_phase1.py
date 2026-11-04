"""verify/spec3d V2: the cleanest Kaggle 4xL4 KV sweep we own = EXP-T phase 1 (10-27 05:54-06:41):
24 running, 0 waiting, 0 prompt tok/s, KV usage 43% -> 100%, MTP2, TRITON_ATTN, same engine flags as v7.
Per 10 s interval: step_ms = 24 * mean_acceptance_len / gen_tok_s. Fit step = a + b * KV_GB.
Then: what does the lever's own model (rental fit 70.8 + 11.91; fix slope 7.94) predict for this same sweep?
And what gain does the patch give if the MTP/no-spec slope RATIO (1.69 -> 1.125) transfers to Kaggle's slope?
"""
import re
import numpy as np
F = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"
N_BLK, BLK, G = 917.5, 1600, 9
rt = re.compile(r"(\d\d:\d\d:\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
ra = re.compile(r"Mean acceptance length: ([\d.]+)")
L = open(F, errors="ignore").read().splitlines()
rows = []
for i, l in enumerate(L):
    m = rt.search(l)
    if not m:
        continue
    acc = next((float(ra.search(x)[1]) for x in L[i + 1:i + 4] if ra.search(x)), None)
    rows.append((m[1], float(m[2]), float(m[3]), int(m[4]), int(m[5]), float(m[6]) / 100, acc))
# phase 1: first contiguous block with running 24, waiting 0, pt 0
ph, started = [], False
for r in rows:
    ok = r[1] == 0 and r[3] == 24 and r[4] == 0 and r[6] is not None and r[2] > 0
    if ok:
        ph.append(r); started = True
    elif started and r[4] > 0:
        break
X = []
for t, pt, gt, run, w, u, acc in ph:
    ctx = (u * N_BLK - run * G) * BLK / run
    kv = run * ctx * 8192 / 1e9
    X.append((kv, run * acc / gt * 1000, gt, acc, ctx))
X = np.array(X)
print(f"EXP-T phase 1: n={len(X)} intervals {ph[0][0]} -> {ph[-1][0]}; KV {X[0,0]:.2f} -> {X[-1,0]:.2f} GB/GPU; ctx/seq {X[0,4]/1e3:.1f}K -> {X[-1,4]/1e3:.1f}K")
A = np.c_[np.ones(len(X)), X[:, 0]]
c, *_ = np.linalg.lstsq(A, X[:, 1], rcond=None)
res = X[:, 1] - A @ c
se = np.sqrt(res.var() * np.linalg.inv(A.T @ A)[1, 1])
print(f"Kaggle fit: step = {c[0]:.1f} ms + {c[1]:.2f} ms/GB (slope s.e. {se:.2f}; resid sd {res.std():.1f} ms)")
print(f"  acceptance len mean {X[:,3].mean():.2f} (first quarter {X[:len(X)//4,3].mean():.2f}, last quarter {X[-len(X)//4:,3].mean():.2f})")
for lo, hi in ((2, 3.5), (3.5, 5), (5, 6.5), (6.5, 8), (8, 9.5)):
    s = X[(X[:, 0] >= lo) & (X[:, 0] < hi)]
    if len(s):
        print(f"  KV {lo:3.1f}-{hi:3.1f} GB n={len(s):3d} step {s[:,1].mean():6.1f} ms gen {s[:,2].mean():5.1f} tok/s acc {s[:,3].mean():.2f}")
kv0, kv1 = X[:5, 0].mean(), X[-5:, 0].mean()
st0, st1 = X[:5, 1].mean(), X[-5:, 1].mean()
print(f"\nendpoints (5-interval means): KV {kv0:.2f} GB step {st0:.1f} ms | KV {kv1:.2f} GB step {st1:.1f} ms -> slope {(st1-st0)/(kv1-kv0):.2f} ms/GB")
r0, r1 = 70.8 + 11.91 * kv0, 70.8 + 11.91 * kv1
print(f"lever's rental model predicts step {r0:.1f} -> {r1:.1f} ms (x{r1/r0:.2f}); Kaggle observed x{st1/st0:.2f}")
print(f"KV-term share of the step on Kaggle at 39K (7.67 GB): {c[1]*7.67/(c[0]+c[1]*7.67):.0%} (lever claims 56%)")
print("\nPatch gain on Kaggle under alternative transfer assumptions (decode-only, 24 seqs):")
for name, b_fix in (("lever's absolute fix slope 7.94 (rental units)", 7.94),
                    ("ratio transfer: Kaggle slope x 1.125/1.69", c[1] * 1.125 / 1.69),
                    ("ratio transfer at half effect", c[1] * (1 - 0.5 * (1 - 1.125 / 1.69)))):
    out = []
    for ctx in (12_000, 24_000, 39_000, 50_000):
        kv = 24 * ctx * 8192 / 1e9
        s0 = c[0] + c[1] * kv
        s1 = c[0] + min(b_fix, c[1]) * kv
        out.append(f"{ctx//1000}K {s0/s1-1:+.1%}")
    print(f"  {name:48s} b_fix {min(b_fix, c[1]):5.2f}: " + ", ".join(out))
