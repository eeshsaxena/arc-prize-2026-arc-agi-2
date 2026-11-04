#!/usr/bin/env python3
"""Skeptic check 3 for cand-big-last: how much of B's offline gain is the big-grid effect itself?

Two confounds in ro12 (static walk) and sk1/sk2 (dynamic):
  N1. 800d221b_0 (votes 2, 900 cells) is the ONLY NVARC-a2-only-solved output in the cand tier (val -0.53 = Qwen wrong
      loses NVARC's a2). B pushes it past the budget, so B 'gains' by not touching it. Rule B cannot know a task is
      NVARC-solved; the fair expectation spreads the a2-only loss over all cand outputs (1 of 55).
  N2. sk2's SMOOTH-dyn drew trace profiles by nearest prompt length, which imports in-sample length/failure links.
This script: (1) static walk (ro4/ro12 machinery) REAL and SMOOTH, with N1 neutralised (every cand output carries
the tier-average a2 loss); (2) dynamic SMOOTH with N1 neutralised and profiles drawn uniformly from the 104 traces
(so ONLY the m_big multiplier differs between big and small). Points = ro4 PTS 0.607 per w-solve."""
import os, sys, json, random, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sk1_dynamic as K
S, E, T = K.S, K.E, K.T


class R7:   # copy of ro7_throughput.group/smooth/apply_smooth (ro7 has no main guard and rewrites its output on import)
    @staticmethod
    def group(it):
        if it['v'] >= 3:
            return 'v3+'
        if it['v'] > 0:
            return 'cand'
        if it['n_test'] > 1:
            return 'v0 multi'
        return 'v0 nt1 long' if it['ptok'] >= 14000 else 'v0 nt1'

    @staticmethod
    def smooth(q):
        g = collections.defaultdict(list)
        for it in q:
            if it['src'] in ('real61', 'imp45'):
                g[R7.group(it)].append(it)
        par = {}
        allv0 = [it for k, v in g.items() if k.startswith('v0') for it in v]
        m0 = sum(it['p'] for it in allv0) / len(allv0)
        for k, v in g.items():
            n = len(v); a = 4.0
            m = m0 if k.startswith('v0') else sum(it['p'] for it in v) / n
            par[k] = ((sum(it['p'] for it in v) + a * m) / (n + a), sum(it['tok'] for it in v) / n,
                      sum(it['pn'] for it in v) / n, n)
        return par

    @staticmethod
    def apply_smooth(q, par):
        qq = []
        for it in q:
            x = dict(it); k = R7.group(it)
            if k != 'v3+' and not (it['v'] > 0 and it['nv'] == 'solved'):
                p, tok, pn, n = par[k]
                x['p'], x['tok'], x['pn'] = p, tok, pn
                x['val'] = x['w'] * p
            qq.append(x)
        return qq

v7, B = K.ORD['v7'], K.ORD['B']
out = []
pr = lambda s: (print(s, flush=True), out.append(s))


def neutral(q):
    qq = [dict(x) for x in q]
    cand = [x for x in qq if 0 < x['v'] < 3]
    loss = sum(x['val'] for x in cand if x['nv'] == 'solved') / len(cand)
    for x in cand:
        if x['nv'] == 'solved':
            x['val'] = 0.0
        x['val'] += loss
    return qq, loss


q = S.build_queue()
qn, loss = neutral(q)
pr(f'a2-only loss spread over cand tier: {loss:+.4f} w per cand output (was -0.53 on 800d221b_0 alone)')
par = R7.smooth(q)
cb = [it for it in q if it['v'] > 0 and it['src'] in ('real61', 'imp45')]
m = sum(it['p'] for it in cb) / len(cb)
grp = {True: [it for it in cb if it['cells'] >= 600], False: [it for it in cb if it['cells'] < 600]}
pb = {k: (sum(it['p'] for it in v) + 4 * m) / (len(v) + 4) for k, v in grp.items()}
qs = R7.apply_smooth(q, par)
for x in qs:
    if x['v'] > 0 and not (x['nv'] == 'solved'):
        x['p'] = pb[x['cells'] >= 600]; x['val'] = x['w'] * x['p']
qsn, _ = neutral(qs)
mults = (0.80, 0.84, 0.88, 0.92, 0.96, 1.0, 1.05, 1.1, 1.2)
pr('(1) static walk, B - v7 points by throughput multiplier')
pr('    ' + ' '.join(f' x{x:.2f}' for x in mults))
for name, Q in (('REAL as ro12', q), ('REAL N1-neutral', qn), ('SMOOTH as ro12', qs), ('SMOOTH N1-neutral', qsn)):
    pr(f'    {name:18s}' + ' '.join(f'{S.PTS * (S.walk(Q, B, S.HALF_TOK * x)[0] - S.walk(Q, v7, S.HALF_TOK * x)[0]):+6.2f}' for x in mults))

# (2) dynamic, uniform profiles, N1 neutral
PROF = E.PROF


def uni_profile(it, rng, m_big):
    big = it['v'] > 0 and it['cells'] >= 600
    p = dict(rng.choice(PROF))
    mult = (m_big if big else 1.0) if it['v'] > 0 else 0.57
    ok = p['ok'] and rng.random() < mult
    return dict(k=it['k'], P=int(it['ptok']) + 60, w=it['w'], v=it['v'], real=False, sm=True, L=p['L'], A=p['A'],
                ok=ok, mult=mult, u=rng.random(), cand=0 < it['v'] < 3, lossu=rng.random())


A2 = 1 / 55 * 0.5 / 1.0   # P(output is NVARC a2-only solved) ~ 1/55; loss applies only if Qwen grid wrong


def outcome(pr_, cut, natural):
    ok = pr_['ok'] if natural else (pr_['u'] < E.pf(cut) * pr_['mult'])
    v = pr_['w'] * ok
    if pr_['cand'] and pr_['lossu'] < 1 / 55 and not ok:   # this output happens to be a2-only NVARC-solved
        v = -pr_['w']
    elif pr_['cand'] and pr_['lossu'] < 1 / 55:
        v = 0.0
    return v


K.outcome = outcome
MB = {}
K.make_profile = lambda it, rng: uni_profile(it, rng, MB['m'])
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
pr('(2) dynamic SMOOTH, uniform profiles, N1 neutral; B - v7 points mean +- sem')
for mb in (0.42, 0.6, 1.0):
    MB['m'] = mb
    line = f'    m_big {mb:.2f}:'
    for label, kw in (('x0.80', dict(speed=0.80)), ('x0.88', dict(speed=0.88)), ('x1.00', dict(speed=1.0)),
                      ('x1.12', dict(speed=1.12)), ('pc', dict(pc=True))):
        d = [S.PTS * (K.run(q, B, s, **kw)[0] - K.run(q, v7, s, **kw)[0]) for s in range(NS)]
        a = [K.run(q, v7, s, **kw)[1] for s in range(0, NS, 10)]
        line += f'  {label} {st.mean(d):+.2f}+-{st.pstdev(d) / len(d) ** .5:.2f} (adm {st.mean(a):.0f})'
    pr(line)
open(os.path.join(HERE, 'sk3_neutral_output.txt'), 'w').write('\n'.join(out))
