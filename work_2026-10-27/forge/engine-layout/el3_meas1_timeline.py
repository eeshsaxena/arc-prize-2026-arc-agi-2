"""engine-layout EL3: KV-pressure evidence from the MEAS-1 rental run (56 holdout outputs, C=24, think cap 61,440,
answer 6,144, gpu-mem 0.92 -> 1,070 blocks, mamba_cache_mode none) from work_2026-10-27/meas1/metrics.jsonl (read-only)."""
import json, re
P = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/meas1/metrics.jsonl"
rows = []
for l in open(P):
    d = json.loads(l)
    if not d.get("ok"):
        continue
    m = d["m"]
    g = lambda k: sum(v for kk, v in m.items() if kk.startswith("vllm:" + k + "{"))
    rows.append(dict(t=d["t"], run=g("num_requests_running"), wait=g("num_requests_waiting"),
                     kv=g("kv_cache_usage_perc"), pre=g("num_preemptions_total"), gen=g("generation_tokens_total"),
                     prompt=g("prompt_tokens_total"), comp=sum(v for kk, v in m.items() if kk.startswith('vllm:prompt_tokens_by_source_total') and 'local_compute' in kk),
                     done=g("request_success_total")))
t0 = rows[0]["t"]
print(f"{len(rows)} samples over {(rows[-1]['t'] - t0) / 60:.1f} min; final preemptions {rows[-1]['pre']:.0f}; "
      f"generated {rows[-1]['gen'] / 1e6:.2f}M; prompt tokens computed {rows[-1]['comp'] / 1e6:.2f}M")
W = 5 * 60
i = 0
print(" min    run  wait  kv%max  preempt+  gen tok/s  prompt tok/s  finished")
while i < len(rows) - 1:
    j = i
    while j < len(rows) - 1 and rows[j]["t"] - rows[i]["t"] < W:
        j += 1
    a, b = rows[i], rows[j]
    dt = b["t"] - a["t"]
    seg = rows[i:j + 1]
    print(f"{(a['t'] - t0) / 60:5.0f} {sum(r['run'] for r in seg) / len(seg):5.1f} {sum(r['wait'] for r in seg) / len(seg):5.1f} "
          f"{max(r['kv'] for r in seg) * 100:7.1f} {b['pre'] - a['pre']:8.0f} {(b['gen'] - a['gen']) / dt:10.0f} {(b['prompt'] - a['prompt']) / dt:12.0f} {b['done']:9.0f}")
    i = j
