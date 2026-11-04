#!/usr/bin/env python3
"""budget_math step 8: does the ROUTING ORDER matter under a binding budget? Empirical re-ranking on G2 (98 NVARC-failed
eval2 outputs, one 45K sample each, real tokens and outcomes) and G2c (48, 60K).
Order A = current harness (tier: NVARC-candidate first, votes asc, prompt tokens asc).
Order B = A but expected output cells >= 600 pushed to the end of each tier (deployable: shape rule from train pairs).
Order C = by expected output cells asc within tier.
For budget fractions f of the set's total tokens, count solves obtained by walking each order. Bootstrap over outputs."""
import json, random, collections
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
CH = json.load(open(B + 'hybrid/rehearsal/ev2_ch.json'))
RF = {r['key']: r for r in json.load(open(B + 'qwen38/route_feats_eval2.json'))}
def shape(g): return (len(g), len(g[0]))
def exp_cells(key):
    tid, ti = key.rsplit('_', 1); t = CH[tid]; ti = int(ti)
    tin = t['test'][ti]['input']
    if all(shape(p['input']) == shape(p['output']) for p in t['train']):
        return len(tin) * len(tin[0])
    outs = {shape(p['output']) for p in t['train']}
    if len(outs) == 1:
        h, w = next(iter(outs)); return h * w
    r = sorted((len(p['output']) * len(p['output'][0])) / (len(p['input']) * len(p['input'][0])) for p in t['train'])
    return len(tin) * len(tin[0]) * r[len(r) // 2]
def load(path, tokf):
    rows = []
    for l in open(path):
        r = json.loads(l)
        v = RF[r['key']].get('top_votes') or 0
        rows.append(dict(key=r['key'], v=v, tier=0 if v > 0 else 1, n=r['prompt_tokens'], tok=tokf(r), ok=bool(r['correct']),
                         cells=exp_cells(r['key'])))
    return rows
sets = {
  'G2 45K (98)': load(B + 'qwen38/g2_results/g2.jsonl', lambda r: r['stage1_tokens'] + (r.get('stage2_tokens') or 0)),
  'G2c 60K (48)': load(B + 'qwen38/g2c_results/g2c_traces.jsonl', lambda r: r['stage1_tokens'] + (r.get('stage2_tokens') or 0)),
}
orders = {
  'A current (tier,votes,prompt)': lambda x: (x['tier'], x['v'], x['n']),
  'B big(>=600 cells) last in tier': lambda x: (x['tier'], x['cells'] >= 600, x['v'], x['n']),
  'C cells asc in tier': lambda x: (x['tier'], x['cells'], x['n']),
  'D cells asc, ignore tier': lambda x: (x['cells'], x['n']),
}
def walk(rows, key, f):
    budget = f * sum(r['tok'] for r in rows); s = 0.0
    for r in sorted(rows, key=key):
        if budget <= 0: break
        fr = min(1.0, budget / r['tok']); budget -= fr * r['tok']; s += fr * r['ok']
    return s
out = {}
for name, rows in sets.items():
    print(f'== {name}: solves {sum(r["ok"] for r in rows)}, big(>=600 cells) {sum(r["cells"] >= 600 for r in rows)} '
          f'solved {sum(r["ok"] for r in rows if r["cells"] >= 600)}; small solved {sum(r["ok"] for r in rows if r["cells"] < 600)}/{sum(r["cells"] < 600 for r in rows)}')
    for f in (0.3, 0.45, 0.6):
        base = walk(rows, orders['A current (tier,votes,prompt)'], f)
        line = []
        for on, ok in orders.items():
            s = walk(rows, ok, f)
            rng = random.Random(3); bs = []
            for _ in range(2000):
                rr = [rng.choice(rows) for _ in rows]
                bs.append(walk(rr, ok, f) - walk(rr, orders['A current (tier,votes,prompt)'], f))
            bs.sort()
            line.append(f'{on[:2]} {s:5.1f} (d {s - base:+4.1f}, 90% [{bs[100]:+.1f},{bs[1900]:+.1f}])')
            out[f'{name}|f={f}|{on}'] = dict(solves=s, d=s - base, d05=bs[100], d95=bs[1900])
        print(f'  budget {int(f * 100)}% of set tokens: ' + ' | '.join(line))
json.dump(out, open('bm8_routing_order.json', 'w'), indent=1)
