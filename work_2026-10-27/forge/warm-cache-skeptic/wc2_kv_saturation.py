"""WC2: how often does a long Kaggle 4xL4 Qwen run sit KV-limited (KV usage >= 90% with requests waiting)?
That is the regime where the warm start's +3.71% KV pool (WC1) would matter. Inputs: long Kaggle server logs."""
import re, sys
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/"
for p in ("exp_t_kaggle/out/expt/vllm_server.log", "exp1_pilot_kaggle/out/exp1/vllm_server.log"):
    rows = []
    for l in open(B + p, errors="ignore"):
        m = re.search(r"Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([0-9.]+)%", l)
        if m:
            rows.append(tuple(float(x) for x in m.groups()))
    rows = rows[12:]  # skip the first-wave ramp (~2 min)
    n = len(rows)
    hi = [r for r in rows if r[4] >= 90]
    lim = [r for r in rows if r[4] >= 85 and r[3] > 0]
    print(f"{p}: {n} 10-s samples after ramp; KV>=90%: {len(hi)} ({len(hi) / max(n, 1):.0%}); KV>=85% & waiting>0: "
          f"{len(lim)} ({len(lim) / max(n, 1):.0%}); mean KV {sum(r[4] for r in rows) / max(n, 1):.0f}%; max KV {max((r[4] for r in rows), default=0):.0f}%; "
          f"mean running {sum(r[2] for r in rows) / max(n, 1):.1f}; mean gen {sum(r[1] for r in rows) / max(n, 1):.0f} tok/s")
    kvb = {}
    for r in rows:
        kvb.setdefault(int(r[4] // 10) * 10, []).append(r)
    print("   KV decile: samples, mean running, mean waiting, mean gen tok/s:",
          {k: (len(v), round(sum(x[2] for x in v) / len(v), 1), round(sum(x[3] for x in v) / len(v), 1), round(sum(x[1] for x in v) / len(v))) for k, v in sorted(kvb.items())})
