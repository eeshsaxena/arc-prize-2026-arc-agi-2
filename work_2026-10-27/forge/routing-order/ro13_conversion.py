#!/usr/bin/env python3
"""routing-order step 13: the throughput -> points conversion other lenses need, for v7's order and the recommended
orders R1 = B + V0WL and R2 = LF + B (long single-test no-cand first), from the '47 of 56' baseline (x0.88 of bm4's
T420/61K budget). REAL (realized walk) and SMOOTH (shrunk group means, cand split big/small). Points = 0.607 per
w-solve in the public half (100/120 x bm4 ALPHA 0.728)."""
import os, sys, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
    import ro7_throughput as R7
out = []
pr = lambda s: (print(s), out.append(s))
long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
ORD = {
    'v7': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'R1 = B + V0WL': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
    'R2 = LF + B': lambda x: (not long1(x), x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
    'V0W only (a priori)': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
}
q = S.build_queue()
par = R7.smooth(q)
qs = R7.apply_smooth(q, par)
cb = [it for it in q if it['v'] > 0 and it['src'] in ('real61', 'imp45')]
m = sum(it['p'] for it in cb) / len(cb)
pb = {k: (sum(it['p'] for it in cb if (it['cells'] >= 600) == k) + 4 * m) / (sum(1 for it in cb if (it['cells'] >= 600) == k) + 4) for k in (True, False)}
for x in qs:
    if x['v'] > 0 and x['nv'] != 'solved':
        x['p'] = pb[x['cells'] >= 600]; x['val'] = x['w'] * x['p']
B0 = S.HALF_TOK * 0.88
for model, Q in (('SMOOTH', qs), ('REAL', q)):
    ref = S.walk(Q, ORD['v7'], B0)[0]
    pr(f'== {model}: points relative to v7 at the baseline (x0.88); throughput +0/+10/+20/+30/+50%')
    for name, key in ORD.items():
        vals = [S.PTS * (S.walk(Q, key, B0 * f)[0] - ref) for f in (1.0, 1.1, 1.2, 1.3, 1.5)]
        marg = [v - vals[0] for v in vals[1:]]
        pr(f'   {name:22s} ' + ' '.join(f'{v:+6.2f}' for v in vals) + '   | marginal of +10/+20/+30/+50%: ' + ' '.join(f'{v:+.2f}' for v in marg))
open(os.path.join(HERE, 'ro13_conversion_output.txt'), 'w').write('\n'.join(out))
