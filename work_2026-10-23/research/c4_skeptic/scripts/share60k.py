import json
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/'
rows = [json.loads(l) for l in open(B + 'g2c_results/g2c_traces.jsonl')]
print(len(rows), rows[0].keys())
for name, rs, gen_rate in (('G2 45K', [json.loads(l) for l in open(B + 'g2_results/g2.jsonl')], 400), ('G2c 60K', rows, 380)):
    P0 = sum(r['prompt_tokens'] for r in rs)
    s1 = sum(r.get('stage1_tokens', 0) for r in rs)
    forced = [r for r in rs if r['mode'] in ('forced', 'continued')]
    P1 = sum(r['prompt_tokens'] + r.get('stage1_tokens', 0) + 20 for r in forced)
    for pf in (1300, 1700, 2500):
        t_gen = s1 / gen_rate; t_p0 = P0 / pf; t_p1 = P1 / pf
        tot = t_gen + t_p0 + t_p1
        print(f'{name} n={len(rs)} forced={len(forced)} pf={pf}: commit re-prefill share {t_p1/tot:.1%}; throughput gain if removed {tot/(tot-t_p1)-1:.1%}')
