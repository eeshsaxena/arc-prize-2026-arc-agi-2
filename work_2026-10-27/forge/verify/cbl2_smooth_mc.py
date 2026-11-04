#!/usr/bin/env python3
"""verify (skeptic) for lever cand-big-last, step 2.
(a) SMOOTH (ro12 recipe) with the one NVARC-solved a2-only candidate (800d221b_0, val -0.53, which happens to be
    big) neutralised: its val is replaced by the tier-average a2-only loss so the rule's credit comes from size alone.
(b) Hidden-half Monte Carlo: resample eval2 tasks (task bootstrap) into a half queue, draw per-output outcomes from
    posteriors (cand big / cand small / everything else keeps its realized/imputed p as a Bernoulli), realized tokens,
    throughput multiplier from a scenario; report B - v7 points (0.607 per w-solve, ro4 PTS).
Reads only; reuses routing-order/ro4_sim.py + ro7_throughput.py."""
import os, sys, io, contextlib, random, statistics as st
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order'
sys.path.insert(0, RO)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
    import ro7_throughput as R7
HERE = os.path.dirname(os.path.abspath(__file__))
out = []
pr = lambda s='': (print(s), out.append(s))
v7 = lambda x: (x['v'] == 0, x['v'], x['ptok'])
B = lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'], x['ptok'])
q = S.build_queue()

# ---- (a) SMOOTH, as ro12, then with the a2-only artifact neutralised
par = R7.smooth(q)
cb = [it for it in q if it['v'] > 0 and it['src'] in ('real61', 'imp45')]
m = sum(it['p'] for it in cb) / len(cb)
pb = {k: (sum(it['p'] for it in cb if (it['cells'] >= 600) == k) + 4 * m) / (sum(1 for it in cb if (it['cells'] >= 600) == k) + 4) for k in (True, False)}


def smooth_q(neutral):
    qs = R7.apply_smooth(q, par)
    cand = [x for x in qs if x['v'] > 0]
    a2loss = sum(x['val'] for x in cand if x['nv'] == 'solved') / len(cand)   # mean a2-only loss per cand output
    for x in qs:
        if x['v'] > 0 and x['nv'] != 'solved':
            x['p'] = pb[x['cells'] >= 600]; x['val'] = x['w'] * x['p']
        if neutral and x['v'] > 0:
            # remove the size-unrelated a2-only term from every cand output, add the tier-average one back
            if x['nv'] == 'solved':
                x['val'] = a2loss
            else:
                x['val'] += a2loss
    return qs, a2loss


pr(f'SMOOTH cand split (ro12): big p {pb[True]:.3f}, small p {pb[False]:.3f}')
for neutral in (False, True):
    qs, a2 = smooth_q(neutral)
    pr(f'  SMOOTH {"a2-only NEUTRALISED (tier-avg loss %.3f/output)" % a2 if neutral else "as ro12               "}: B vs v7 pts ' +
       '  '.join(f'x{mm:.2f} {S.PTS * (S.walk(qs, B, S.HALF_TOK * mm)[0] - S.walk(qs, v7, S.HALF_TOK * mm)[0]):+.2f}'
                 for mm in (0.80, 0.88, 0.95, 1.0, 1.05, 1.1, 1.2)))
# REAL with the artifact neutralised
qr = [dict(x) for x in q]
cand = [x for x in qr if x['v'] > 0]
a2 = sum(x['val'] for x in cand if x['nv'] == 'solved') / len(cand)
for x in cand:
    x['val'] = a2 if x['nv'] == 'solved' else x['val'] + a2
pr('  REAL   a2-only NEUTRALISED: B vs v7 pts ' + '  '.join(
    f'x{mm:.2f} {S.PTS * (S.walk(qr, B, S.HALF_TOK * mm)[0] - S.walk(qr, v7, S.HALF_TOK * mm)[0]):+.2f}'
    for mm in (0.80, 0.88, 0.95, 1.0, 1.05, 1.1, 1.2)))
pr('  REAL   as ro12           : B vs v7 pts ' + '  '.join(
    f'x{mm:.2f} {S.PTS * (S.walk(q, B, S.HALF_TOK * mm)[0] - S.walk(q, v7, S.HALF_TOK * mm)[0]):+.2f}'
    for mm in (0.80, 0.88, 0.95, 1.0, 1.05, 1.1, 1.2)))

# ---- (b) hidden-half Monte Carlo
tasks = {}
for it in q:
    tasks.setdefault(it['task'], []).append(it)
tl = list(tasks)
PRIORS = {
    # (big a, b), (small a, b): unique 61K cand outcomes big 1/9, small 21/50 (cbl1), Jeffreys
    'data 1/9 vs 21/50': ((1.5, 8.5), (21.5, 29.5)),
    # ro12 SMOOTH point values as tight Betas
    'SMOOTH .172/.428': ((17.2, 82.8), (42.8, 57.2)),
    # weaker gradient (arcprize public-eval by size, GOLD plan: 19% at >=600 vs ~40% below -> ratio ~0.5)
    'ratio 0.5 (.21/.42)': ((8.4, 31.6), (16.8, 23.2)),
    # null: no size effect
    'null (.39/.39)': ((39, 61), (39, 61)),
}
SCEN = {'v7 no-PC  m~U(0.85,1.05)': (0.85, 1.05), 'v7.2 PC  m~U(1.10,1.30)': (1.10, 1.30),
        'pessimist m~U(0.80,0.95)': (0.80, 0.95)}
N = 4000
for pname, ((ab_, bb_), (as_, bs_)) in PRIORS.items():
    for sname, (lo, hi) in SCEN.items():
        rng = random.Random(11)
        res = []
        for _ in range(N):
            pbig = rng.betavariate(ab_, bb_); psm = rng.betavariate(as_, bs_)
            qq = []
            for t in (rng.choice(tl) for _ in tl):
                for it in tasks[t]:
                    x = dict(it)
                    if x['v'] > 0 and x['nv'] == 'solved':
                        x['val'] = a2   # size-neutral a2-only expectation
                    elif x['v'] > 0:
                        p = pbig if x['cells'] >= 600 else psm
                        x['val'] = x['w'] * (1.0 if rng.random() < p else 0.0)
                    else:
                        x['val'] = x['w'] * (1.0 if rng.random() < x['p'] else 0.0)
                    qq.append(x)
            mm = rng.uniform(lo, hi)
            res.append(S.PTS * (S.walk(qq, B, S.HALF_TOK * mm)[0] - S.walk(qq, v7, S.HALF_TOK * mm)[0]))
        res.sort()
        pr(f'MC {pname:20s} {sname:26s}: mean {st.mean(res):+.3f} pts  median {res[N // 2]:+.2f}  90% [{res[int(.05 * N)]:+.2f},{res[int(.95 * N)]:+.2f}]  '
           f'P(>0) {sum(r > 1e-9 for r in res) / N:.2f}  P(<0) {sum(r < -1e-9 for r in res) / N:.2f}  P(>=+0.2) {sum(r >= 0.2 for r in res) / N:.2f}')
open(os.path.join(HERE, 'cbl2_smooth_mc_output.txt'), 'w').write('\n'.join(out))
