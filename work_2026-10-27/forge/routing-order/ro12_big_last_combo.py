#!/usr/bin/env python3
"""routing-order step 12: bm8's 'big (>= 600 expected cells) last inside the candidate tier' rule re-checked with the NEW
holdout, alone and combined with V0WL, REAL walk + task bootstrap and a SMOOTH variant with cand split big/small
(shrunk pooled 61K rates). Per-set evidence printed first."""
import os, sys, random, collections, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ro4_sim as S
T = json.load(open(os.path.join(HERE, 'ro1_table.json')))
out = []
pr = lambda s: (print(s), out.append(s))
for name, pred, qk in (('G2c 61K', lambda r: 'q61' in r and r['q61']['src'] == 'g2c', 'q61'),
                       ('HOLDOUT 61K', lambda r: 'q61' in r and r['q61']['src'] == 'ho', 'q61'),
                       ('G2 45K', lambda r: 'q45' in r, 'q45')):
    rs = [r for r in T if pred(r) and 0 < r['votes'] < 3]
    b = [r for r in rs if r['cells'] >= 600]; s = [r for r in rs if r['cells'] < 600]
    pr(f'{name:12s} cand big {sum(r[qk]["correct"] for r in b)}/{len(b)}  cand small {sum(r[qk]["correct"] for r in s)}/{len(s)}')
long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
v7 = lambda x: (x['v'] == 0, x['v'], x['ptok'])
ORD = {
    'B': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'], x['ptok']),
    'V0WL': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
    'B+V0WL': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
}
q = S.build_queue()
tasks = collections.defaultdict(list)
for it in q:
    tasks[it['task']].append(it)
tl = list(tasks)
for name, key in ORD.items():
    line = f'{name:7s} REAL pts vs v7:'
    for m in (0.88, 1.0, 1.1, 1.2):
        B = S.HALF_TOK * m
        d0 = S.walk(q, key, B)[0] - S.walk(q, v7, B)[0]
        rng = random.Random(9); d = []
        for _ in range(600):
            qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
            d.append(S.walk(qq, key, B)[0] - S.walk(qq, v7, B)[0])
        d.sort()
        line += f'  x{m:.2f} {S.PTS * d0:+.2f} [{S.PTS * d[30]:+.2f},{S.PTS * d[570]:+.2f}]'
    pr(line)
# SMOOTH with cand split
import ro7_throughput as R7
par = R7.smooth(q)
cb = [it for it in q if it['v'] > 0 and it['src'] in ('real61', 'imp45')]
m = sum(it['p'] for it in cb) / len(cb)
grp = {True: [it for it in cb if it['cells'] >= 600], False: [it for it in cb if it['cells'] < 600]}
pb = {k: (sum(it['p'] for it in v) + 4 * m) / (len(v) + 4) for k, v in grp.items()}
pr(f'SMOOTH cand split: big p {pb[True]:.3f} (n {len(grp[True])}), small p {pb[False]:.3f} (n {len(grp[False])})')
qs = R7.apply_smooth(q, par)
for x in qs:
    if x['v'] > 0 and not (x['nv'] == 'solved'):
        x['p'] = pb[x['cells'] >= 600]; x['val'] = x['w'] * x['p']
for name, key in ORD.items():
    pr(f'{name:7s} SMOOTH pts vs v7: ' + '  '.join(
        f'x{mm:.2f} {S.PTS * (S.walk(qs, key, S.HALF_TOK * mm)[0] - S.walk(qs, v7, S.HALF_TOK * mm)[0]):+.2f}' for mm in (0.88, 1.0, 1.1, 1.2)))
open(os.path.join(HERE, 'ro12_big_last_combo_output.txt'), 'w').write('\n'.join(out))
