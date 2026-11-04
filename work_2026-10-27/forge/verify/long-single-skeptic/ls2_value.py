#!/usr/bin/env python3
"""Skeptic of lever 'long-single-test-first' (r2), step 2: the VALUE, recomputed with the lever's own machinery
(ro4_sim.build_queue / walk; ro7 SMOOTH copied here because importing ro7_throughput rewrites its output file).

Questions:
  1. Reproduce R2 - R1 (the lever's increment over r1) and R2 - v7, SMOOTH and REAL, x0.88..x1.3.
  2. Break-even: R2 - R1 as a function of the long group's true rate p_long, with tokens linked to p
     (tok = pn*28K + (1-pn)*63K, pn = (p - 0.05)/0.63: natural precision 0.68, forced lottery 0.05; at p 0.42 this
     gives 42K vs the group's realized 40K).
  3. Prevalence: the hidden half may hold 2-3 such outputs (ARC-AGI-2 training rate 2.2%) instead of eval2's 5:
     average over all subsets of 3 (and 2) of the 5 long items, the others removed from the queue.
  4. Cost unit 'det' (tokens + PW x (prompt + forced re-prefill)), PW 0.17 / 0.30: long prompts cost more prefill.
Writes ls2_value_output.txt next to this script."""
import io, os, sys, contextlib, collections, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/'
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, RO)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
out = []
pr = lambda s='': (print(s), out.append(s))


def group(it):   # == ro7_throughput.group
    if it['v'] >= 3:
        return 'v3+'
    if it['v'] > 0:
        return 'cand'
    if it['n_test'] > 1:
        return 'v0 multi'
    return 'v0 nt1 long' if it['ptok'] >= 14000 else 'v0 nt1'


def smooth(q):   # == ro7_throughput.smooth
    g = collections.defaultdict(list)
    for it in q:
        if it['src'] in ('real61', 'imp45'):
            g[group(it)].append(it)
    par = {}
    allv0 = [it for k, v in g.items() if k.startswith('v0') for it in v]
    m0 = sum(it['p'] for it in allv0) / len(allv0)
    for k, v in g.items():
        n = len(v)
        m = m0 if k.startswith('v0') else sum(it['p'] for it in v) / n
        p = (sum(it['p'] for it in v) + 4.0 * m) / (n + 4.0)
        par[k] = (p, sum(it['tok'] for it in v) / n, sum(it['pn'] for it in v) / n, n)
    return par


def apply_smooth(q, par):   # == ro7_throughput.apply_smooth (no v3+ extension)
    qq = []
    for it in q:
        x = dict(it)
        k = group(it)
        if k != 'v3+' and not (it['v'] > 0 and it['nv'] == 'solved'):
            p, tok, pn, n = par[k]
            x['p'], x['tok'], x['pn'] = p, tok, pn
            x['val'] = x['w'] * p
        qq.append(x)
    return qq


def big_split(qs, q):   # == ro13: cand split big/small, shrunk to the cand mean
    cb = [it for it in q if it['v'] > 0 and it['src'] in ('real61', 'imp45')]
    m = sum(it['p'] for it in cb) / len(cb)
    pb = {k: (sum(it['p'] for it in cb if (it['cells'] >= 600) == k) + 4 * m) /
          (sum(1 for it in cb if (it['cells'] >= 600) == k) + 4) for k in (True, False)}
    for x in qs:
        if x['v'] > 0 and x['nv'] != 'solved':
            x['p'] = pb[x['cells'] >= 600]; x['val'] = x['w'] * x['p']
    return pb


def set_det(items, pw):
    for it in items:
        re = (1 - it['pn']) * (it['ptok'] + 61440) if it['v'] < 3 else 0.0
        it['det'] = it['tok'] + pw * (it['ptok'] + re)


long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
ORD = {
    'v7': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'R1': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
    'R2': lambda x: (not long1(x), x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
}
MULTS = (0.88, 1.0, 1.1, 1.2, 1.3)
q = S.build_queue()
par = S.json.loads(S.json.dumps(smooth(q)))
qs = apply_smooth(q, par)
pb = big_split(qs, q)
pr(f'SMOOTH params: ' + ', '.join(f'{k} p {v[0]:.3f} tok {v[1] / 1e3:.1f}K pn {v[2]:.2f} n {v[3]}' for k, v in sorted(par.items()))
   + f'; cand big/small p {pb[True]:.3f}/{pb[False]:.3f}')
B0 = S.HALF_TOK   # x1.0 = bm4 T420/61K budget; MULTS scale it (x0.88 = the '47 of 56' baseline)


def budget_for(Q, cost):
    """'tok': bm4 budget x1.0. 'det': the det budget that lets v7 cover the same outputs as the tok walk."""
    if cost == 'tok':
        return B0
    seq = sorted(Q, key=ORD['v7'])
    g0, cov0 = S.walk(Q, ORD['v7'], B0, 'tok')
    n = int(cov0)
    return sum(it['det'] for it in seq[:n]) + (cov0 - n) * seq[n]['det']


def diffs(Q, cost='tok'):
    B = budget_for(Q, cost)
    res = {}
    for m in MULTS:
        w = {k: S.walk(Q, f, B * m, cost)[0] for k, f in ORD.items()}
        res[m] = (S.PTS * (w['R2'] - w['R1']), S.PTS * (w['R2'] - w['v7']), S.PTS * (w['R1'] - w['v7']))
    return res


def line(lab, res, idx=0):
    return f'   {lab:44s}' + ''.join(f' {res[m][idx]:+6.2f}' for m in MULTS)


pr('\n1. reproduce: points, columns = throughput x' + ' x'.join(f'{m:.2f}' for m in MULTS))
for model, Q in (('SMOOTH', qs), ('REAL', q)):
    r = diffs(Q)
    pr(line(f'{model} R2 - R1 (lever increment)', r, 0))
    pr(line(f'{model} R2 - v7', r, 1))
    pr(line(f'{model} R1 - v7', r, 2))

# 2. break-even on p_long (SMOOTH, tokens linked to p)


def with_plong(Q, p, keep=None):
    pn = min(1.0, max(0.0, (p - 0.05) / 0.63))
    tok = pn * 28000 + (1 - pn) * 63000
    QQ = []
    for x in Q:
        if long1(x):
            if keep is not None and x['k'] not in keep:
                continue
            x = dict(x, p=p, pn=pn, tok=tok, val=x['w'] * p)
        QQ.append(dict(x))
    return QQ


PS = (0.05, 0.10, 0.15, 0.20, 0.28, 0.35, 0.42, 0.50, 0.60, 0.70)
LONGK = [x['k'] for x in q if long1(x)]
pr(f'\n2. SMOOTH R2 - R1 points vs the long group\'s true rate p_long (tokens linked to p); long items {LONGK}')
for cost, pw in (('tok', None), ('det', 0.17), ('det', 0.30)):
    for nkeep in (5, 3, 2):
        pr(f'   cost {cost}{"" if pw is None else f" PW {pw}"}, {nkeep} long outputs per half'
           + ('' if nkeep == 5 else ' (mean over subsets)') + ':  p_long ->  ' + '  '.join(f'{p:.2f}' for p in PS))
        for m in MULTS:
            vals = []
            for p in PS:
                subs = [None] if nkeep == 5 else list(itertools.combinations(LONGK, nkeep))
                acc = []
                for sub in subs:
                    QQ = with_plong(qs, p, set(sub) if sub else None)
                    if pw is not None:
                        set_det(QQ, pw)
                    B = budget_for(QQ, cost) * m
                    acc.append(S.PTS * (S.walk(QQ, ORD['R2'], B, cost)[0] - S.walk(QQ, ORD['R1'], B, cost)[0]))
                vals.append(sum(acc) / len(acc))
            pr(f'      x{m:.2f}  ' + '  '.join(f'{v:+.2f}' for v in vals))
open(os.path.join(HERE, 'ls2_value_output.txt'), 'w').write('\n'.join(out))

# 3. the lever alone on top of v7 (if r1 does not ship): long single-test no-cand first, then exactly v7
ORD['LF-only'] = lambda x: (not long1(x), x['v'] == 0, x['v'], x['ptok'])
pr('\n3. SMOOTH (LF-only = long first, then v7) - v7, cost tok; p_long -> ' + '  '.join(f'{p:.2f}' for p in PS))
for nkeep in (5, 3):
    pr(f'   {nkeep} long outputs per half')
    for m in MULTS:
        vals = []
        for p in PS:
            subs = [None] if nkeep == 5 else list(itertools.combinations(LONGK, nkeep))
            acc = []
            for sub in subs:
                QQ = with_plong(qs, p, set(sub) if sub else None)
                B = S.HALF_TOK * m
                acc.append(S.PTS * (S.walk(QQ, ORD['LF-only'], B)[0] - S.walk(QQ, ORD['v7'], B)[0]))
            vals.append(sum(acc) / len(acc))
        pr(f'      x{m:.2f}  ' + '  '.join(f'{v:+.2f}' for v in vals))

# 4. REAL (realized / imputed outcomes) task bootstrap of R2 - R1 and LF-only - v7
import random
tasks = collections.defaultdict(list)
for it in q:
    tasks[it['task']].append(it)
tl = list(tasks)
pr('\n4. REAL task-bootstrap (1,000x): mean, 5/50/95%, P(> +0.2 pts)')
for lab, a, b in (('R2 - R1', 'R2', 'R1'), ('LF-only - v7', 'LF-only', 'v7')):
    for m in (0.88, 1.0, 1.1):
        rng = random.Random(11)
        d = []
        for _ in range(1000):
            qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
            B = S.HALF_TOK * m
            d.append(S.PTS * (S.walk(qq, ORD[a], B)[0] - S.walk(qq, ORD[b], B)[0]))
        d.sort()
        pr(f'   {lab:13s} x{m:.2f}: mean {sum(d) / len(d):+.2f}  [{d[50]:+.2f}, {d[500]:+.2f}, {d[950]:+.2f}]  '
           f'P(>0.2) {sum(x > 0.2 for x in d) / len(d):.2f}  P(<0) {sum(x < 0 for x in d) / len(d):.2f}')
open(os.path.join(HERE, 'ls2_value_output.txt'), 'w').write('\n'.join(out))
