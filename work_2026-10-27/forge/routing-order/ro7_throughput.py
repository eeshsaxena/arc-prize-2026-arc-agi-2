#!/usr/bin/env python3
"""routing-order step 7: the points value of +x% Qwen throughput, per routing order, on the T420 half queue.
Two outcome models:
  REAL   = realized / imputed per-output outcomes (ro4), lumpy;
  SMOOTH = group means with Beta shrinkage (a = 4 toward the parent tier), per output w kept:
           cand (votes 1-2) = one group (no feature predicts within it out of sample: ro6 AUC 0.41);
           no-candidate groups: nt1 & prompt >= 14K / nt1 & < 14K / multi-test;
           votes >= 3 (extension only): P(natural AND correct) for NVARC-failed, loss P(natural AND wrong) x w for
           NVARC a2-only solves; no forced commit (A3 discards it), so a forced trace costs the cap only.
Orders: v7; V0W (no-cand tier: single-test first); V0WL (no-cand: single-test >= 14K prompt first, then single-test,
then multi-test); E3 (V0WL + votes >= 3 natural-only routed after the cand tier); E3' (votes >= 3 after the good
no-cand groups, before multi-test no-cand).
Budget multipliers are relative to bm4's T420/61K budget (2.743M tokens per half: v7 covers ~53 + 12 swept);
the critic's '47 of 56 covered' corresponds to x0.88."""
import json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ro4_sim as S

out = []
pr = lambda s: (print(s), out.append(s))


def group(it):
    if it['v'] >= 3:
        return 'v3+'
    if it['v'] > 0:
        return 'cand'
    if it['n_test'] > 1:
        return 'v0 multi'
    return 'v0 nt1 long' if it['ptok'] >= 14000 else 'v0 nt1'


def smooth(q):
    """per-group (p_correct, tokens, p_natural) with shrinkage; data = the queue's own realized/imputed outcomes
    (NVARC-solved priors excluded from the rate fit)."""
    g = collections.defaultdict(list)
    for it in q:
        if it['src'] in ('real61', 'imp45'):
            g[group(it)].append(it)
    par = {}
    allv0 = [it for k, v in g.items() if k.startswith('v0') for it in v]
    m0 = sum(it['p'] for it in allv0) / len(allv0)
    for k, v in g.items():
        n = len(v)
        a = 4.0
        m = m0 if k.startswith('v0') else sum(it['p'] for it in v) / n
        p = (sum(it['p'] for it in v) + a * m) / (n + a)
        tok = sum(it['tok'] for it in v) / n
        pn = sum(it['pn'] for it in v) / n
        par[k] = (p, tok, pn, n)
    return par


def apply_smooth(q, par, hi_par=None):
    qq = []
    for it in q:
        x = dict(it)
        k = group(it)
        if k == 'v3+':
            pass   # value already set by ro4 rules from realized/imputed outcomes; smoothed separately below
        elif not (it['v'] > 0 and it['nv'] == 'solved'):
            p, tok, pn, n = par[k]
            x['p'], x['tok'], x['pn'] = p, tok, pn
            x['val'] = x['w'] * p
        qq.append(x)
    if hi_par:
        for x in qq:
            if group(x) == 'v3+':
                pnc, pnw, tok = hi_par[x['nv'] == 'solved']
                x['tok'] = tok
                x['val'] = (-x['w'] * pnw if x['a2_only'] else 0.0) if x['nv'] == 'solved' else x['w'] * pnc
    return qq


v7 = lambda x: (x['v'] == 0 and x['v'] < 3, x['v'] >= 3, x['v'], x['ptok'])
ORD = {
    'v7': v7,
    'V0W': lambda x: (x['v'] >= 3, x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
    'V0WL': lambda x: (x['v'] >= 3, x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not (x['v'] == 0 and x['ptok'] >= 14000), x['v'], x['ptok']),
    'E3: V0WL + v3+ after cand': lambda x: ({'cand': 0, 'v3+': 1, 'v0 nt1 long': 2, 'v0 nt1': 3, 'v0 multi': 4}[group(x)], x['v'], x['ptok']),
    "E3': v3+ after good v0": lambda x: ({'cand': 0, 'v0 nt1 long': 1, 'v0 nt1': 2, 'v3+': 3, 'v0 multi': 4}[group(x)], x['v'], x['ptok']),
}

q = S.build_queue()
qe = S.build_queue(extend_v3=True, extend_v4=True)
par = smooth(q)
pr('SMOOTH group parameters (p, tokens, p_natural, n traced):')
for k, v in sorted(par.items()):
    pr(f'   {k:12s} p {v[0]:.3f} tok {v[1] / 1e3:5.1f}K nat {v[2]:.2f} n {v[3]}')
# v3+ parameters from the traced NVARC-failed votes>=3 outputs (61K real + 45K via IMP), and NVARC-solved prior
hi = [it for it in qe if group(it) == 'v3+' and it['nv'] in ('failed',) and it['src'] in ('real61', 'imp45')]
pnc = sum(it['p'] * it['pn'] if it['src'] == 'imp45' else it['p'] * it['pn'] for it in hi) / len(hi)
tok_hi = sum(it['tok'] for it in hi) / len(hi)
PNW_SOLVED = 0.5 * (1 - 0.70)   # NVARC-solved: P(natural) ~0.5 (prior) x natural-wrong share (natural precision 26/41 61K, 16/25 G2 -> ~0.65-0.70)
pr(f'v3+ NVARC-failed traced n {len(hi)}: P(natural AND correct) {pnc:.3f}, tokens (no commit) {tok_hi / 1e3:.1f}K; '
   f'NVARC-solved a2-only loss P(natural AND wrong) {PNW_SOLVED:.2f}')
cnt = collections.Counter((group(it), it['nv']) for it in qe)
pr('extended queue composition per half: ' + ', '.join(f'{k[0]}/{k[1]} {v}' for k, v in sorted(cnt.items())))
qs = apply_smooth(q, par)
qes = apply_smooth(qe, par, {False: (pnc, 0.0, tok_hi), True: (0.0, PNW_SOLVED, tok_hi)})
# per-group value per 1M tokens (SMOOTH)
pr('\nSMOOTH value per 1M tokens by group (w-weighted):')
gg = collections.defaultdict(lambda: [0, 0.0, 0.0])
for it in qes:
    k = group(it)
    gg[k][0] += 1; gg[k][1] += it['val']; gg[k][2] += it['tok']
for k, (n, v, tok) in sorted(gg.items(), key=lambda kv: -kv[1][1] / kv[1][2]):
    pr(f'   {k:12s} n {n:3d} value {v:5.2f} w-solves  per output {v / n:.3f}  per 1M tok {v / tok * 1e6:5.2f}  '
       f'= {S.PTS * v / tok * 1e6:.2f} pts per 1M half-tokens')

for model, Q, QE in (('REAL', q, qe), ('SMOOTH', qs, qes)):
    pr(f'\n===== {model}: w-solves per half (points = x {S.PTS:.3f}); columns = throughput multiplier')
    mults = (0.88, 1.0, 1.1, 1.2, 1.3, 1.5)
    pr('   order                         ' + ' '.join(f'   x{m:.2f}' for m in mults))
    base_pts = {}
    for name, key in ORD.items():
        qq = QE if name.startswith('E3') else Q
        vals = [S.walk(qq, key, S.HALF_TOK * m)[0] for m in mults]
        base_pts[name] = vals
        pr(f'   {name:30s}' + ' '.join(f'{v:8.2f}' for v in vals))
    pr('   -- points vs v7 at x0.88 (the "47 of 56" baseline):')
    ref = base_pts['v7'][0]
    for name, vals in base_pts.items():
        pr(f'   {name:30s}' + ' '.join(f'{S.PTS * (v - ref):+8.2f}' for v in vals))
    pr('   -- marginal points of +10/+20/+30% throughput from x0.88 within each order:')
    for name in base_pts:
        qq = QE if name.startswith('E3') else Q
        b = S.walk(qq, ORD[name], S.HALF_TOK * 0.88)[0]
        r = [S.PTS * (S.walk(qq, ORD[name], S.HALF_TOK * 0.88 * m)[0] - b) for m in (1.1, 1.2, 1.3)]
        pr(f'   {name:30s} +10% {r[0]:+.2f}  +20% {r[1]:+.2f}  +30% {r[2]:+.2f} pts')
open(os.path.join(HERE, 'ro7_throughput_output.txt'), 'w').write('\n'.join(out))
