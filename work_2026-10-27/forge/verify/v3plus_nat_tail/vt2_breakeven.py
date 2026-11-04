#!/usr/bin/env python3
"""Fine grid: E3' minus V0WL (points) vs throughput gain over v7 (x0.88), ship convention (swept v3+ = 0, since a
swept output has not finished naturally and A3 discards a forced grid at >= 3 votes) and ro7's convention.
Also: E3' built on top of R2 (LF + B, routing-order's recommended order) vs R2."""
import sys, os, io, contextlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import vt1_recheck as V
S = V.S
out = []


def pr(s=''):
    print(s)
    out.append(s)


long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
R2 = lambda x: (x['v'] >= 3, not long1(x), x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok'])
R2E = lambda x: (not long1(x), {'cand': 0, 'v0 nt1 long': 0, 'v0 nt1': 1, 'v3+': 2, 'v0 multi': 3}[V.group(x)],
                 x['v'] > 0 and x['cells'] >= 600, x['v'], x['ptok'])
B0 = S.HALF_TOK * 0.88
gains = [i / 100 for i in range(0, 101, 5)]
pr('gain   REAL(ro7sw) REAL(ship) SMOOTH(ro7sw) SMOOTH(ship) | R2-based: REAL(ship) SMOOTH(ship)')
for g in gains:
    b = B0 * (1 + g)
    r = []
    for Q, QE in ((V.q, V.qe), (V.qs, V.qes)):
        for sf in (S.SWEEP_F, 0.0):
            r.append(S.PTS * (V.walk(QE, V.E3P, b, sf)[0] - V.walk(Q, V.V0WL, b)[0]))
    rr = [S.PTS * (V.walk(QE, R2E, b, 0.0)[0] - V.walk(Q, R2, b)[0]) for Q, QE in ((V.q, V.qe), (V.qs, V.qes))]
    pr(f'+{100*g:3.0f}%  ' + '  '.join(f'{x:+9.2f}' for x in r) + '   | ' + '  '.join(f'{x:+9.2f}' for x in rr))
open(os.path.join(HERE, 'vt2_breakeven_output.txt'), 'w').write('\n'.join(out))
