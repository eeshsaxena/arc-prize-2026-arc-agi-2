import json, sys
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/g2_results/'
rows = [json.loads(l) for l in open(B + 'g2.jsonl')]
m = [json.loads(l) for l in open(B + 'g2_metrics.jsonl')]
span = m[-1]['t'] - m[0]['t']
gen = m[-1]['generation_tokens_total']
P0 = sum(r['prompt_tokens'] for r in rows)
recommit = [r for r in rows if r['mode'] in ('forced', 'continued')]
P1 = sum(r['prompt_tokens'] + r['stage1_tokens'] + 20 for r in recommit)
s1 = sum(r['stage1_tokens'] for r in rows); s2 = sum(r.get('stage2_tokens', 0) for r in rows)
print(f'n={len(rows)} recommits={len(recommit)} span={span/60:.1f} min gen_total={gen:.0f} (stage1 {s1} stage2 {s2})')
print(f'initial prefill tokens {P0}  commit re-prefill tokens {P1}  ratio prefill/gen {(P0+P1)/gen:.2f}')
for pf in (1700, 2500, 4000):
    t1 = P1 / pf; t0 = P0 / pf
    print(f'prefill {pf} tok/s: commit prefill {t1/60:.1f} min = {t1/span:.1%} of run; initial prefill {t0/60:.1f} min = {t0/span:.1%}')
# per-request view: capped request at 45K
for P in (2500, 7500):
    for cap in (45056, 61440):
        dec = cap / 400.0  # engine-seconds share at ~400 tok/s aggregate
        re = (P + cap) / 1700.0
        print(f'prompt {P} cap {cap}: decode share {dec:.0f}s, re-prefill {re:.0f}s -> {re/(dec+re+P/1700):.1%} of that request\'s engine time')
