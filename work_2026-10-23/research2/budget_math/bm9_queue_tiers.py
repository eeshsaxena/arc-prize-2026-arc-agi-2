#!/usr/bin/env python3
"""budget_math step 9: routed-queue composition per public half (eval2 proxy) and the marginal value of Qwen tokens
per tier: points per 1M Qwen tokens (both halves share the budget, so 1M run tokens = 0.5M per half)."""
import collections, json, os, sys
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm4_designs as D
for S, cap, rv in ((330, 45056, 4), (420, 61440, 3)):
    P = dict(D.BASE, S=S, cap=cap, rv=rv, sweep_margin=12 if S == 420 else 8)
    nv, reached = D.nv_part(P)
    g = D.CURVE[cap][0] / D.CURVE[45056][0]
    tok1 = D.CURVE[cap][1]
    c = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])   # n, weight, expected gain(w*p), a2-only risk weight
    for o in D.OUT:
        r = reached[o['k']]
        v = o['v'] if r else 0
        if v >= rv:
            continue
        key = ('low' if v < 4 else 'high') if v > 0 else ('blank' if r else 'unr')
        st = o['st'] if r else 'unreached'
        p = D.P45[key] * g
        e = c[(key, st)]
        e[0] += 1; e[1] += o['w']
        if r and o['st'] == 'solved':
            e[3] += o['w'] * (0 if o['a1'] else 1)
        else:
            e[2] += o['w'] * p
    tokens, gm, R = D.budget_tokens(P)
    print(f'== T{S} cap {cap} rv{rv}: NVARC part {nv:.2f}; Qwen budget {tokens / 1e6:.2f}M tokens = {tokens / 2 / tok1:.0f} samples per half')
    tot = 0
    for (key, st), (n, w, gain, risk) in sorted(c.items(), key=lambda x: (x[0][0] not in ('low', 'high'), x[0])):
        tot += n
        ptsM = D.ALPHA * 100 / 120 * gain / max(1, n) / (tok1 / 1e6) / 2 if n else 0
        print(f'  tier {key:5s} NVARC {st:9s}: n {n:3d} (cum {tot:3d})  task-wt {w:5.1f}  E[Qwen gain] {D.ALPHA * 100 / 120 * gain:5.2f} pts'
              f'  a2-only risk wt {risk:3.1f}  value {ptsM:5.3f} pts per 1M run tokens')
