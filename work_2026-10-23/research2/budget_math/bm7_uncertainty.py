#!/usr/bin/env python3
"""budget_math step 7: parametric + data bootstrap of the design model (bm4) and the 40/45 requirements (bm6).

Each draw resamples: G2 tier rates (by-tier bootstrap of the 98 G2 outputs), the G2c cap curve and tokens (bootstrap of
the 48 G2c outputs), rho ~ U[0.25, 0.80] (fit CI 0.25-0.55, pairs-only 0.8), R45 ~ U[340, 400], RREL(60K) ~ U[0.88, 0.95],
NVARC time exponent gamma ~ N(0.70, 0.13) clipped [0.45, 1.0], and the v3 true mean ~ N(33.0, 1.5) used to re-calibrate alpha.
Reported: median and 10-90% band of the expected public score E (a single-draw MEAN), and P(one draw >= x) with an
independent per-run draw sd of 2.45 (endgame plan)."""
import collections, json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, HERE)
import bm4_designs as D  # noqa: E402

B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/'
rf = {r['key']: r for r in json.load(open(B + 'route_feats_eval2.json'))}
g2 = [json.loads(l) for l in open(B + 'g2_results/g2.jsonl')]
TIER = collections.defaultdict(list)
for r in g2:
    v = rf[r['key']].get('top_votes') or 0
    t = 'blank' if rf[r['key']]['status'] == 'blank' else ('low' if v < 4 else 'high')
    TIER[t].append(bool(r['correct']))
tr = {json.loads(l)['key']: json.loads(l) for l in open(B + 'g2c_results/g2c_traces.jsonl')}
rp = collections.defaultdict(dict)
for l in open(B + 'g2c_results/g2c_replay.jsonl'):
    r = json.loads(l)
    rp[r['key']][r['cap']] = r
CAPS = [24576, 32768, 40960, 49152, 55296, 61440]
PER = {}
for k, t in tr.items():
    row = {}
    for c in CAPS:
        if c == 61440:
            row[c] = (t['correct'], t['stage1_tokens'] + (t.get('stage2_tokens') or 0))
            continue
        r = rp[k].get(c)
        if r is None and t['mode'] == 'natural' and t['stage1_tokens'] <= c:
            r = {'correct': t['correct'], 'tokens': t['stage1_tokens']}
        row[c] = None if r is None else (r['correct'], r.get('tokens', c))
    PER[k] = row
KEYS = list(PER)
ORIG = dict(P45=dict(D.P45), CURVE=dict(D.CURVE), RREL=dict(D.RREL), BASE=dict(D.BASE))


def curve_from(keys):
    cur = {}
    for c in CAPS:
        v = [PER[k][c] for k in keys if PER[k][c] is not None]
        cur[c] = (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v))
    p40, t40 = cur[40960]
    p48, t48 = cur[49152]
    f = (45056 - 40960) / (49152 - 40960)
    cur[45056] = (p40 + f * (p48 - p40), 42951)
    cur[16384] = (cur[24576][0] * 17600 / max(1, cur[24576][1]), 17600)
    return cur


def draw(rng):
    P45 = dict(ORIG['P45'])
    for t, ys in TIER.items():
        s = [rng.choice(ys) for _ in ys]
        P45[t] = (sum(s) + 0.5) / (len(s) + 1)
    P45['unr'] = P45['blank'] * rng.uniform(0.8, 1.1)
    cur = curve_from([rng.choice(KEYS) for _ in KEYS])
    if cur[45056][0] <= 0.02:
        cur[45056] = (0.02, 42951)
    rrel = dict(ORIG['RREL'])
    rrel[61440] = rng.uniform(0.88, 0.95)
    base = dict(ORIG['BASE'])
    base['R45'] = rng.uniform(340, 400)
    base['rho'] = rng.uniform(0.25, 0.80)
    base['gamma'] = min(1.0, max(0.45, rng.gauss(0.70, 0.13)))
    return P45, cur, rrel, base, rng.gauss(33.0, 1.5)


DESIGNS = {
    'v3 (T330 45K rv4)': dict(),
    'v5 (T420 60K rv3)': dict(S=420, cap=61440, rv=3, sweep_margin=12),
    'T420 45K rv3': dict(S=420, rv=3, sweep_margin=12),
    'T420 2x32K vote': dict(S=420, k=2, cap=32768, rv=3, sweep_margin=12),
    'T420 3x16K vote': dict(S=420, k=3, cap=16384, rv=3, sweep_margin=12),
    'T420 60K rv=all': dict(S=420, cap=61440, rv=99, sweep_margin=12),
    'T330 45K rv=all': dict(rv=99),
    'T330 45K 2nd sample no-cand': dict(second_nocand=True),
    'v5 + abort@32K M=1': dict(S=420, cap=61440, rv=3, sweep_margin=12, p_mult=14 / 15, tok_mult=2.050 / 2.617),
    'v5 + early-stop stable K=2': dict(S=420, cap=61440, rv=3, sweep_margin=12, p_mult=7 / 15, tok_mult=0.842),
    'v5 DEEP x1.5': dict(S=420, cap=61440, rv=3, sweep_margin=12, p_mult=1.5),
    'v5 DEEP x2 (T390)': dict(S=390, cap=61440, rv=3, sweep_margin=12, p_mult=2.0),
    'v5 FAST x1.5': dict(S=420, cap=61440, rv=3, sweep_margin=12, r_mult=1.5, refill=True),
    'v5 FAST x3': dict(S=420, cap=61440, rv=3, sweep_margin=12, r_mult=3.0, refill=True),
}

if __name__ == '__main__':
    rng = random.Random(7)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    res = collections.defaultdict(list)
    deltas = collections.defaultdict(list)
    for i in range(N):
        P45, cur, rrel, base, v3mean = draw(rng)
        D.P45.clear(); D.P45.update(P45)
        D.CURVE.clear(); D.CURVE.update(cur)
        D.RREL.clear(); D.RREL.update(rrel)
        D.BASE.clear(); D.BASE.update(base)
        r0 = D.run(alpha=1.0)
        alpha = max(0.2, (v3mean - r0['nv']) / max(0.1, r0['q']))
        Ev5 = None
        for name, kw in DESIGNS.items():
            E = D.run(alpha=alpha, **kw)['E']
            res[name].append(E)
            if name.startswith('v5 (T420'):
                Ev5 = E
        for name in DESIGNS:
            deltas[name].append(res[name][-1] - Ev5)
        res['_alpha'].append(alpha)
    D.P45.clear(); D.P45.update(ORIG['P45']); D.CURVE.clear(); D.CURVE.update(ORIG['CURVE'])
    D.RREL.clear(); D.RREL.update(ORIG['RREL']); D.BASE.clear(); D.BASE.update(ORIG['BASE'])
    q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
    def p_ge(xs, x, sd=2.45):
        return sum(0.5 * (1 - math.erf((x - e) / (sd * math.sqrt(2)))) for e in xs) / len(xs)
    a = res.pop('_alpha')
    print(f'draws {N}; alpha median {q(a, .5):.2f} 10-90% [{q(a, .1):.2f}, {q(a, .9):.2f}]')
    print(f'{"design":34s} {"E med":>6s} {"10%":>6s} {"90%":>6s} | {"dE vs v5 med":>12s} {"10%":>6s} {"90%":>6s} {"P(d>0)":>6s} | P(draw>=35) >=40  >=45')
    summ = {}
    for name in DESIGNS:
        xs = res[name]
        ds = deltas[name]
        pd = sum(1 for d in ds if d > 0) / len(ds)
        summ[name] = dict(E_med=q(xs, .5), E10=q(xs, .1), E90=q(xs, .9), d_med=q(ds, .5), d10=q(ds, .1), d90=q(ds, .9),
                          P_d_gt0=pd, P35=p_ge(xs, 35), P40=p_ge(xs, 40), P45=p_ge(xs, 45))
        s = summ[name]
        print(f'{name:34s} {s["E_med"]:6.2f} {s["E10"]:6.2f} {s["E90"]:6.2f} | {s["d_med"]:12.2f} {s["d10"]:6.2f} {s["d90"]:6.2f} {pd:6.2f} | '
              f'{s["P35"]:.2f}  {s["P40"]:.2f}  {s["P45"]:.3f}')
    json.dump(summ, open(os.path.join(HERE, 'bm7_uncertainty.json'), 'w'), indent=1)
