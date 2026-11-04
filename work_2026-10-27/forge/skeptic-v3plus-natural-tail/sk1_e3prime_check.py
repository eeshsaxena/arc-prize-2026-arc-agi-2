#!/usr/bin/env python3
"""skeptic of lever v3plus-natural-only-tail (E3' = votes>=3 natural-only after the single-test no-cand outputs).

Re-uses routing-order/ro4_sim (import only; it writes nothing on import) and copies ro7's group / smooth /
apply_smooth / order keys verbatim (ro7 itself writes its output file on import, so it is NOT imported).

Checks:
 A. E3' - V0WL in POINTS on a fine throughput grid (x = bm4 T420/61K budget units; v7 realized = x0.88), ro7 rules.
 B. same, but a v3+ output that falls in the deadline-sweep zone is worth 0 (the lever's own ship: the sweep skips
    votes>=3 and merge() drops any non-natural answer at votes>=3), ro7 credits it 0.5 x value.
 C. sensitivity: P(natural AND correct | NVARC-failed) 0.35 (lever's own gate floor) / P(natural AND wrong | a2-only)
    0.25 (gate ceiling).
 D. bootstrap (resample the v3+ outputs, 2000x) of E3' - V0WL at x1.144 (= v7 x0.88 * 1.30) and x1.30.
 E. expected value over realistic throughput: v7 x0.88 times EXP-P real-cap gain (verify/skeptic readouts) with
    EXP-F v2 = no gain (HANDOFF 09:53 UTC).
"""
import os, sys, random, collections, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
RO = os.path.join(HERE, '..', 'routing-order')
sys.path.insert(0, RO)
import ro4_sim as S

out = []
pr = lambda s='': (print(s), out.append(s))


def group(it):
    if it['v'] >= 3:
        return 'v3+'
    if it['v'] > 0:
        return 'cand'
    if it['n_test'] > 1:
        return 'v0 multi'
    return 'v0 nt1 long' if it['ptok'] >= 14000 else 'v0 nt1'


def smooth(q):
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
            pass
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


V0WL = lambda x: (x['v'] >= 3, x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not (x['v'] == 0 and x['ptok'] >= 14000), x['v'], x['ptok'])
E3P = lambda x: ({'cand': 0, 'v0 nt1 long': 1, 'v0 nt1': 2, 'v3+': 3, 'v0 multi': 4}[group(x)], x['v'], x['ptok'])


def walk(items, key, budget, sweep_v3_zero=False):
    """ro4_sim.walk, with an option that a v3+ item reached only by the deadline sweep (or cut mid-trace) is worth 0."""
    seq = sorted(items, key=key)
    left, g, swept = budget, 0.0, 0
    for it in seq:
        c = it['tok']
        hi = it['v'] >= 3
        if left > 0:
            f = min(1.0, left / c)
            left -= f * c
            if f < 1.0:
                swept += 1
                g += (0.0 if (hi and sweep_v3_zero) else f * it['val'])
            else:
                g += it['val']
        elif swept < S.SWEEP_N:
            swept += 1
            g += 0.0 if (hi and sweep_v3_zero) else S.SWEEP_F * it['val']
        else:
            break
    return g


q = S.build_queue()
qe = S.build_queue(extend_v3=True, extend_v4=True)
par = smooth(q)
hi = [it for it in qe if group(it) == 'v3+' and it['nv'] == 'failed' and it['src'] in ('real61', 'imp45')]
PNC = sum(it['p'] * it['pn'] for it in hi) / len(hi)
TOK_HI = sum(it['tok'] for it in hi) / len(hi)
PNW = 0.15
pr(f'reproduce ro7: v3+ failed traced n {len(hi)} P(nat&correct) {PNC:.3f} tok {TOK_HI / 1e3:.1f}K; PTS {S.PTS:.3f}; '
   f'HALF_TOK {S.HALF_TOK / 1e6:.3f}M')
real61 = [it for it in hi if it['src'] == 'real61']
pr(f'   of which real61 n {len(real61)}: natural&correct {sum(it["p"] * it["pn"] for it in real61):.0f}; '
   f'imp45 n {len(hi) - len(real61)}: imputed P(nat&correct) mean {sum(it["p"] * it["pn"] for it in hi if it["src"] == "imp45") / max(1, len(hi) - len(real61)):.3f}')


def models(pnc=PNC, pnw=PNW):
    qs = apply_smooth(q, par)
    qes = apply_smooth(qe, par, {False: (pnc, 0.0, TOK_HI), True: (0.0, pnw, TOK_HI)})
    return {'REAL': (q, qe), 'SMOOTH': (qs, qes)}


MULTS = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.144, 1.20, 1.25, 1.30, 1.40, 1.50)


def diff_row(Q, QE, m, sweep0):
    b = S.HALF_TOK * m
    return S.PTS * (walk(QE, E3P, b, sweep0) - walk(Q, V0WL, b, False))


for title, kw, sweep0 in (('A. ro7 rules (swept v3+ credited 0.5 x value)', {}, False),
                          ('B. swept / cut v3+ worth 0 (lever ship: sweep skips v3+, merge drops non-natural)', {}, True),
                          ('C1. B + P(nat&correct|failed) = 0.35 (gate floor)', {'pnc': 0.35}, True),
                          ('C2. B + P(nat&wrong|a2-only) = 0.25 (gate ceiling)', {'pnw': 0.25}, True)):
    pr(f'\n== {title}: E3\' - V0WL in public points per half (x = bm4 budget units; v7 realized x0.88)')
    pr('   x       ' + ' '.join(f'{m:6.3f}' for m in MULTS))
    for name, (Q, QE) in models(**kw).items():
        pr(f'   {name:7s} ' + ' '.join(f'{diff_row(Q, QE, m, sweep0):+6.2f}' for m in MULTS))

pr('\n   NOTE: lever trigger "+30% throughput" from v7 realized x0.88 = x1.144; ro7 evidence quoted at x1.30 = +48% '
   'and x1.50 = +70% over v7.')
pr(f'   ro7 REAL x1.30: E3\' 19.85 - V0WL 19.50 = 0.35 w-solves = {0.35 * S.PTS:.2f} pts (lever quotes "+0.35"); '
   f'x1.50: 22.04 - 20.95 = 1.09 w-solves = {1.09 * S.PTS:.2f} pts (lever quotes "+1.09").')

# D. bootstrap over the v3+ outputs (NVARC-failed traced and solved), REAL model, swept v3+ = 0
pr('\n== D. bootstrap of E3\' - V0WL (REAL outcomes, swept v3+ = 0): resample the 46 v3+ queue outputs, 2000x')
rng = random.Random(7)
base_items = [it for it in qe if group(it) != 'v3+']
v3 = [it for it in qe if group(it) == 'v3+']
for m in (1.0, 1.144, 1.30, 1.50):
    b = S.HALF_TOK * m
    ref = walk(q, V0WL, b)
    ds = []
    for _ in range(2000):
        samp = [dict(rng.choice(v3)) for _ in v3]
        ds.append(S.PTS * (walk(base_items + samp, E3P, b, True) - ref))
    ds.sort()
    pr(f'   x{m:.3f}: mean {statistics.mean(ds):+.2f}  90% [{ds[100]:+.2f}, {ds[1900]:+.2f}]  P(> +0.2) {sum(d > 0.2 for d in ds) / len(ds):.2f}  P(< 0) {sum(d < 0 for d in ds) / len(ds):.2f}')

# E. expected value over realistic throughput (EXP-F v2 = no gain; EXP-P real-cap readouts)
pr('\n== E. EV over realistic throughput (v7 realized x0.88; EXP-F v2 measured NO GAIN 09:53 UTC)')
scen = [
    ('EXP-P fails / not shipped', 1.00, 0.35),
    ('EXP-P real +5% (verify C hit .60)', 1.05, 0.20),
    ('EXP-P real +12% (verify C hit .97; sk1 B mean +12.6%)', 1.12, 0.25),
    ('EXP-P real +18% (el7 best, hit .97 no penalty)', 1.18, 0.12),
    ('+18% PC x +15% spec-3D x +1.8% cache x +7% NCCL (all best cases, unbuilt)', 1.18 * 1.15 * 1.018 * 1.07, 0.08),
]
for name, (Q, QE) in models().items():
    for sweep0 in (False, True):
        ev = 0.0
        parts = []
        for lab, g, p in scen:
            d = diff_row(Q, QE, 0.88 * g, sweep0)
            ev += p * d
            parts.append(f'x{0.88 * g:.3f}:{d:+.2f}')
        pr(f'   {name:6s} sweep-v3+={"0" if sweep0 else "0.5"}: EV {ev:+.3f} pts   ' + '  '.join(parts))
pr('   scenario weights: ' + ', '.join(f'{lab} p={p}' for lab, _, p in scen))

open(os.path.join(HERE, 'sk1_e3prime_check_output.txt'), 'w').write('\n'.join(out))
