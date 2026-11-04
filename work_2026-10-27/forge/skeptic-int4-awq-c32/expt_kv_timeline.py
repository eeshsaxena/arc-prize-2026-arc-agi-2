"""EXP-T (real Kaggle FP8 C24 run, v7 server flags, 61,440 cap, 48 G2c outputs in 2 synchronised waves):
does FP8 at C=24 hit the KV pool on the real long-context workload?  (The lever's kv_demand_sim says 0% time over pool,
because it de-synchronises streams with random start offsets.)  Also prints per-stream KV headroom for each config."""
import re, json
t = open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log', encoding='utf-8', errors='replace').read()
eng = re.compile(r'(\d\d:\d\d:\d\d) \[loggers.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%')
rows = eng.findall(t)
pool = int(re.findall(r'GPU KV cache size: ([\d,]+)', t)[0].replace(',', ''))
kv = [float(r[5]) for r in rows]
blk = [r for r in rows if int(r[4]) > 0 and int(r[3]) < 24]
blk_after_ramp = [r for r in blk if r[0] > '05:53:00']
print(f'pool {pool:,} tokens; 10-s windows {len(rows)}; KV max {max(kv):.1f}%; windows >=95%: {sum(k >= 95 for k in kv)}')
print(f'KV-blocked windows (Waiting>0, Running<24): {len(blk)}; after the start-up ramp: {len(blk_after_ramp)} (= {len(blk_after_ramp)/6:.0f} min), '
      f'first {blk_after_ramp[0][0]} last {blk_after_ramp[-1][0]}')
seg = [r for r in rows if '06:55:00' <= r[0] <= '07:15:00']
print(f'06:55-07:15 (first-wave forced commits + blocking): mean gen {sum(float(r[2]) for r in seg)/len(seg):.0f} tok/s, '
      f'mean prompt {sum(float(r[1]) for r in seg)/len(seg):.0f} tok/s, mean running {sum(int(r[3]) for r in seg)/len(seg):.1f}')
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
tr = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')] + [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
forced = sum(r['mode'] == 'forced' for r in tr)
print(f'104 real 61K-cap traces: {forced} forced at the cap ({forced/len(tr):.0%}) -> context ~prompt + 61,440 (+answer)')
for lab, p, C in (('FP8 C24 (v7)', 1231485, 24), ('AWQ g32 C32 (QUANT_PLAN 1.48M)', 1.48e6, 32), ('lever sim pool C32 (1.52M)', 1.52e6, 32),
                  ('AWQ C28', 1.48e6, 28), ('AWQ C24', 1.48e6, 24)):
    print(f'  {lab:34s} KV headroom per stream when all {C} are live: {p / C / 1e3:5.1f}K tokens')
