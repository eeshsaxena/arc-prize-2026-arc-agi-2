#!/usr/bin/env python3
"""routing-order step 8: the shippable candidates vs v7 AT THE SAME THROUGHPUT, REAL (task-bootstrap 90% CI) and
SMOOTH, multipliers x0.88 (critic's '47 of 56') .. x1.3. Also a leave-the-long-prompt-effect-out variant
(the >= 14K no-candidate group set to the plain single-test no-candidate rate) to price the post-hoc part.
Orders (only the votes 0..2 queue of v7; no new tiers):
  V0W   no-candidate tier: single-test outputs before multi-test ones (a priori: w = 1 vs 1/2)
  V0WL  V0W + single-test no-candidate prompts >= 14K first inside it
  LF    single-test no-candidate prompts >= 14K before EVERYTHING, then v7 with V0W"""
import os, sys, random, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ro4_sim as S
import ro7_throughput as R7

out = []
pr = lambda s: (print(s), out.append(s))
v7 = lambda x: (x['v'] == 0, x['v'], x['ptok'])
long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
ORD = {
    'V0W': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
    'V0WL': lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
    'LF': lambda x: (not long1(x), x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
}
q = S.build_queue()
par = R7.smooth(q)
qs = R7.apply_smooth(q, par)
par_nolong = dict(par)
par_nolong['v0 nt1 long'] = (par['v0 nt1'][0], par['v0 nt1 long'][1] * 0 + par['v0 nt1'][1], par['v0 nt1'][2], 0)
qs_nolong = R7.apply_smooth(q, par_nolong)
tasks = collections.defaultdict(list)
for it in q:
    tasks[it['task']].append(it)
tl = list(tasks)
mults = (0.88, 1.0, 1.1, 1.2, 1.3)
pr('points vs v7 at the SAME throughput (x = Qwen tokens relative to bm4 T420/61K budget)')
pr('order  model                 ' + ''.join(f'      x{m:.2f}           ' for m in mults))
for name, key in ORD.items():
    line_r = f'{name:6s} REAL (90% task-boot) '
    for m in mults:
        B = S.HALF_TOK * m
        d0 = S.walk(q, key, B)[0] - S.walk(q, v7, B)[0]
        rng = random.Random(3)
        d = []
        for _ in range(800):
            qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
            d.append(S.walk(qq, key, B)[0] - S.walk(qq, v7, B)[0])
        d.sort()
        line_r += f' {S.PTS * d0:+.2f} [{S.PTS * d[40]:+.2f},{S.PTS * d[760]:+.2f}]'
    pr(line_r)
    pr(f'{name:6s} SMOOTH               ' + ''.join(
        f' {S.PTS * (S.walk(qs, key, S.HALF_TOK * m)[0] - S.walk(qs, v7, S.HALF_TOK * m)[0]):+.2f}               ' for m in mults))
    pr(f'{name:6s} SMOOTH no-long-effect' + ''.join(
        f' {S.PTS * (S.walk(qs_nolong, key, S.HALF_TOK * m)[0] - S.walk(qs_nolong, v7, S.HALF_TOK * m)[0]):+.2f}               ' for m in mults))
# how many no-candidate outputs each order reaches, and P(order > v7) in the bootstrap at x1.1
pr('\nqueue positions reached (full + swept 12) at x0.88 / x1.1 / x1.3, by group, v7 vs V0WL:')
for name, key in (('v7', v7), ('V0WL', ORD['V0WL'])):
    for m in (0.88, 1.1, 1.3):
        seq = sorted(q, key=key)
        left, n = S.HALF_TOK * m, 0
        for it in seq:
            if left <= 0:
                break
            left -= it['tok']; n += 1
        reach = seq[:n + S.SWEEP_N]
        c = collections.Counter(R7.group(it) for it in reach)
        pr(f'   {name:5s} x{m:.2f}: {n:3d} full + 12 swept -> ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
open(os.path.join(HERE, 'ro8_final_orders_output.txt'), 'w').write('\n'.join(out))
