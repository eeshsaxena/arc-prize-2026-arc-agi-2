"""WC4: physical (not simulated) price of the warm start's +45,661-token KV pool, from the EXP-T Kaggle 4xL4 run
(48 long G2c outputs, C=24, 61,440 cap). In every 10-s sample with requests WAITING (KV-limited admission or preemption),
let the extra pool admit dN = 45,661 / (mean context per running request) more requests (capped by waiting); decode
throughput scales as running / step, step = a + b * KV_GB/GPU (el1 fit a 70.8 ms, b 11.91 ms/GB). Samples with no
waiting gain nothing (more KV is idle). Preemption-recompute savings are NOT observable in the logs (see wc3 note)."""
import re
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"
POOL, GB = 1219399, 11.8          # EXP-T KV tokens and ~GiB/GPU (log: 'GPU KV cache size: 1,219,399 tokens')
EXTRA = 1277146 - 1231485
A, Bms = 70.8, 11.91
rows = []
for l in open(B, errors="ignore"):
    m = re.search(r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([0-9.]+)%", l)
    if m:
        rows.append(tuple(float(x) for x in m.groups()))
rows = rows[12:]
tot = sum(r[0] for r in rows)
gain = 0.0
nw = 0
for g, run, wait, kv in rows:
    if wait <= 0 or run <= 0:
        continue
    nw += 1
    used = kv / 100 * POOL
    ctx = used / run
    dn = min(wait, EXTRA / max(ctx, 1))
    kvgb = kv / 100 * GB
    kvgb2 = (used + dn * ctx) / POOL * GB
    f = ((run + dn) / (A + Bms * kvgb2)) / (run / (A + Bms * kvgb))
    gain += g * (f - 1)
print(f"{len(rows)} samples, {nw} with waiting>0; physical throughput gain from +{EXTRA:,} KV tokens: {gain / tot:+.2%} of generation")
print("upper bound if every waiting sample gained the full +3.71% concurrency at no step-time cost:",
      f"{sum(r[0] for r in rows if r[2] > 0) * 0.0371 / tot:+.2%}")
