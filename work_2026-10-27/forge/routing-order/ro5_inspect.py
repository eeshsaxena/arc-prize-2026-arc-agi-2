#!/usr/bin/env python3
"""routing-order step 5: per-item view of the half queue in the v7 order vs the W (single-test-first) order:
cumulative tokens, realized/imputed value, and which items differ inside the budget window (x0.8 .. x1.3)."""
import os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ro4_sim as S

q = S.build_queue()
v7 = S.ORDERS['v7 (cand v asc, nocand; prompt asc)']
W = S.ORDERS['W: single-test first in tier (w-aware)']
out = []
for name, key in (('v7', v7), ('W', W)):
    seq = sorted(q, key=key)
    cum = 0
    out.append(f'\n== {name} order (budget x1.0 = {S.HALF_TOK / 1e6:.2f}M tokens)')
    for i, it in enumerate(seq[:90]):
        cum += it['tok']
        out.append(f'{i:3d} {it["k"]:12s} v{it["v"]} {"R" if it["reached"] else "U"} nt{it["n_test"]} w{it["w"]:.2f} '
                   f'ptok {it["ptok"]:6d} cells {it["cells"]:6.0f} {it["src"]:12s} p {it["p"]:.2f} nat {it["pn"]:.2f} '
                   f'tok {it["tok"] / 1e3:5.1f}K val {it["val"]:+.2f} cum {cum / S.HALF_TOK:4.2f}')
# tier summary of the queue (expected value per 1M tokens)
g = collections.defaultdict(lambda: [0, 0.0, 0.0])
for it in q:
    t = ('cand v%d' % it['v']) if it['v'] else ('nocand reached' if it['reached'] else 'unreached')
    t += ' nt1' if it['n_test'] == 1 else ' nt2+'
    g[t][0] += 1
    g[t][1] += it['val']
    g[t][2] += it['tok']
out.append('\n== queue tiers: n, value (w-solves), value per 1M tokens')
for t in sorted(g):
    n, v, tok = g[t]
    out.append(f'  {t:22s} n {n:3d}  value {v:5.2f}  per out {v / n:.3f}  per 1M tok {v / tok * 1e6:5.2f}')
txt = '\n'.join(out)
print(txt)
open(os.path.join(HERE, 'ro5_inspect_output.txt'), 'w').write(txt)
