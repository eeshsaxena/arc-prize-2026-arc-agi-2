"""Per-tier / per-window breakdown of bm4 v3 vs v5 (alpha-scaled points, one public half)."""
import os, sys, json, math, collections
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math')
import bm4_designs as D
M = D.M
A = D.ALPHA
print('alpha', round(A, 3))

def detail(**kw):
    P = dict(D.BASE, **kw)
    nv, reached = D.nv_part(P)
    g = D.CURVE[P['cap']][0] / D.CURVE[45056][0]
    tok1 = D.CURVE[P['cap']][1]
    tokens, gen_min, R = D.budget_tokens(P)
    half = tokens / 2
    q = []
    for o in D.OUT:
        r = reached[o['k']]
        v = o['v'] if r else 0
        if v >= P['rv']:
            continue
        if v > 0: tier, key = 0, 'low'
        else: tier, key = 1, ('blank' if r else 'unr')
        q.append((tier, v, o['pl'], o, key, r and o['st'] == 'solved', r))
    q.sort(key=lambda x: (x[0], x[1], x[2]))
    spent = 0; sweep_left = P['conc'] / 2
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
    cov = {}
    for tier, v, pl, o, key, nvs, r in q:
        p1 = min(P['p_cap'], D.P45[key] * g)
        frac = min(1.0, max(0.0, (half - spent) / tok1))
        val = 0
        if frac > 0:
            spent += frac * tok1; c = frac; pk = p1 * frac if tier == 0 else p1 * frac
        elif sweep_left > 0:
            sweep_left -= 1; c = 0.5; pk = 0.5 * p1
        else:
            c = 0; pk = 0
        cov[o['k']] = c
        if nvs:
            val = -o['w'] * (1 - p1) * c if not o['a1'] else 0
        else:
            val = o['w'] * pk
        agg[key][0] += 1; agg[key][1] += c; agg[key][2] += val
    return nv, agg, cov, tokens

for name, kw in [('v3', dict()), ('T420 45K', dict(S=420, rv=3, sweep_margin=12)), ('v5', dict(S=420, cap=61440, rv=3, sweep_margin=12))]:
    nv, agg, cov, tokens = detail(**kw)
    tot = sum(a[2] for a in agg.values())
    print(f'{name:9s} NVARC {nv:5.2f}  tokens {tokens/1e6:.2f}M  Qwen(alpha) {A*100*tot/120:5.2f}  E {nv + A*100*tot/120:5.2f}')
    for k, a in agg.items():
        print(f'    tier {k:5s} n {a[0]:3d} covered {a[1]:5.1f} pts(alpha) {A*100*a[2]/120:5.2f}')
    if name == 'v3':
        cov3 = cov
# window tasks coverage in v3
P = dict(D.BASE); _, r330 = D.nv_part(P); _, r420 = D.nv_part(dict(P, S=420))
win = [o for o in D.OUT if r420[o['k']] and not r330[o['k']]]
print('window outputs', len(win), 'tasks', len({o['t'] for o in win}), 'tw', round(sum(o['w'] for o in win), 2))
print('v3 Qwen coverage of window outputs', round(sum(cov3.get(o['k'], 0) for o in win), 1))
print('window NVARC status', collections.Counter(o['st'] for o in win))
