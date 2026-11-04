#!/usr/bin/env python3
"""Skeptic re-check of lever 'v3plus-natural-only-tail' (E3': votes>=3 natural-only after single-test no-cand).
Reuses routing-order/ro4_sim.py (imported, read-only; no files written there) and re-implements ro7's smooth()
/apply_smooth() (ro7 rewrites its own output file on import, so it is NOT imported).
Checks:
 A. v3+ NVARC-failed Qwen outcomes (61K realized, 45K, pooled; G2c vs MEAS-1 holdout split).
 B. E3' minus V0WL in POINTS at throughput gains measured from the real v7 baseline (x0.88 of bm4's budget),
    under (i) ro7's sweep convention (swept v3+ worth 0.5 x val) and (ii) the lever's ship design
    (sweep skips votes>=3 -> a swept v3+ output yields 0).
 C. Tokens needed (and throughput gain needed) before the first v3+ output is admitted in E3'.
 D. Sensitivity to P(natural AND correct | v3+ failed)."""
import sys, os, io, contextlib, collections, json
sys.dont_write_bytecode = True
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order'
sys.path.insert(0, RO)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def pr(s=''):
    print(s)
    out.append(s)


def group(it):
    if it['v'] >= 3:
        return 'v3+'
    if it['v'] > 0:
        return 'cand'
    if it['n_test'] > 1:
        return 'v0 multi'
    return 'v0 nt1 long' if it['ptok'] >= 14000 else 'v0 nt1'


def smooth(q):   # same logic as ro7.smooth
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
        par[k] = (p, sum(it['tok'] for it in v) / n, sum(it['pn'] for it in v) / n, n)
    return par


def apply_smooth(q, par, hi_par=None):   # same logic as ro7.apply_smooth
    qq = []
    for it in q:
        x = dict(it)
        k = group(it)
        if k != 'v3+' and not (it['v'] > 0 and it['nv'] == 'solved'):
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


def walk(items, key, budget, v3_sweep_f=None):
    """ro4 walk; v3_sweep_f = value fraction for a swept (in flight at the sweep) v3+ output."""
    if v3_sweep_f is None:
        v3_sweep_f = S.SWEEP_F
    seq = sorted(items, key=key)
    left, g, swept, v3_adm, v3_val, v3_sweep_val = budget, 0.0, 0, 0.0, 0.0, 0.0
    for it in seq:
        c = it['tok']
        if left > 0:
            f = min(1.0, left / c)
            left -= f * c
            g += f * it['val']
            if group(it) == 'v3+':
                v3_adm += f
                v3_val += f * it['val']
            if f < 1.0:
                swept += 1
        elif swept < S.SWEEP_N:
            swept += 1
            sf = v3_sweep_f if group(it) == 'v3+' else S.SWEEP_F
            g += sf * it['val']
            if group(it) == 'v3+':
                v3_sweep_val += sf * it['val']
        else:
            break
    return g, v3_adm, v3_val, v3_sweep_val


def V0WL(x):
    return (x['v'] >= 3, x['v'] == 0, x['v'] == 0 and x['n_test'] > 1,
            not (x['v'] == 0 and x['ptok'] >= 14000), x['v'], x['ptok'])


def E3P(x):
    return ({'cand': 0, 'v0 nt1 long': 1, 'v0 nt1': 2, 'v3+': 3, 'v0 multi': 4}[group(x)], x['v'], x['ptok'])


def nc(qq):
    return qq['mode'] == 'natural' and bool(qq['correct'])


# ---------------- A. outcomes
T = {r['key']: r for r in json.load(open(os.path.join(RO, 'ro1_table.json')))}
fail = [r for r in T.values() if r['votes'] >= 3 and r['nv'] == 'failed']
pr(f'A. eval2 NVARC-failed outputs with votes>=3: {len(fail)}')
r61 = [r for r in fail if r.get('q61')]
r45 = [r for r in fail if r.get('q45')]
src_txt = []
for s in ('g2c', 'ho'):
    sub = [r for r in r61 if r['q61'].get('src') == s]
    src_txt.append(f'{s} {sum(nc(r["q61"]) for r in sub)}/{len(sub)}')
pr(f'   61K traced {len(r61)}: natural-correct {sum(nc(r["q61"]) for r in r61)}; by source: ' + ', '.join(src_txt))
pr(f'   45K traced {len(r45)}: natural-correct {sum(nc(r["q45"]) for r in r45)}; natural (any) '
   f'{sum(r["q45"]["mode"] == "natural" for r in r45)}; any-correct {sum(bool(r["q45"]["correct"]) for r in r45)}')
both = [r for r in fail if r.get('q61') and r.get('q45')]
pr(f'   outputs with both: {len(both)}: ' + ', '.join(
    f'{r["key"]} 61K {"NC" if nc(r["q61"]) else "x"} / 45K {"NC" if nc(r["q45"]) else "x"}' for r in both))
pr(f'   untraced: {[r["key"] for r in fail if not r.get("q61") and not r.get("q45")]}')
pr('   per-sample pooled natural-correct (61K+45K samples): '
   f'{sum(nc(r["q61"]) for r in r61) + sum(nc(r["q45"]) for r in r45)}/{len(r61) + len(r45)}')

# ---------------- queues (ro7 construction)
q = S.build_queue()
qe = S.build_queue(extend_v3=True, extend_v4=True)
par = smooth(q)
hi = [it for it in qe if group(it) == 'v3+' and it['nv'] == 'failed' and it['src'] in ('real61', 'imp45')]
pnc = sum(it['p'] * it['pn'] for it in hi) / len(hi)
tok_hi = sum(it['tok'] for it in hi) / len(hi)
pr(f'   ro7 in-queue v3+ failed traced n {len(hi)} ({dict(collections.Counter(it["src"] for it in hi))}): '
   f'P(nat AND correct) {pnc:.3f}, tok {tok_hi/1e3:.1f}K')
pr('   v3+ per half (nv, a2_only): ' + str(dict(collections.Counter((it['nv'], it['a2_only']) for it in qe if group(it) == 'v3+'))))
PNW = 0.15


def qs_with(pnc_):
    return apply_smooth(qe, par, {False: (pnc_, 0.0, tok_hi), True: (0.0, PNW, tok_hi)})


qes = qs_with(pnc)
qs = apply_smooth(q, par)

# ---------------- C. reach
B0 = S.HALF_TOK * 0.88
pr(f'\nC. reach (budget per half: bm4 {S.HALF_TOK/1e6:.3f}M; v7 baseline x0.88 = {B0/1e6:.3f}M)')
for name, Q in (('REAL', qe), ('SMOOTH', qes)):
    seq = sorted(Q, key=E3P)
    groups = [group(i) for i in seq]
    i3 = groups.index('v3+')
    tok = sum(it['tok'] for it in seq[:i3])
    tok_sw = sum(it['tok'] for it in seq[:max(0, i3 - S.SWEEP_N)])
    pr(f'   {name}: {i3} outputs / {tok/1e6:.3f}M tokens ahead of the first v3+ in E3\' = x{tok / S.HALF_TOK:.2f} of bm4 '
       f'= throughput +{100 * (tok / B0 - 1):.0f}% over v7; the 12-output sweep first touches v3+ at +{100 * (tok_sw / B0 - 1):.0f}%')

# ---------------- B. E3' minus V0WL in points
gains = (0.0, 0.10, 0.20, 0.30, 0.40, 0.48, 0.60, 0.70)
pr('\nB. E3\' minus V0WL, PUBLIC points (x0.607 per w-solve); columns = throughput gain over the v7 baseline (x0.88)')
pr('   ' + ' ' * 46 + ' '.join(f'{"+%d%%" % round(100 * g):>7s}' for g in gains))
for name, Q, QE in (('REAL', q, qe), ('SMOOTH', qs, qes)):
    for conv, sf in (('ro7 sweep (v3+ swept at 0.5 x val)', S.SWEEP_F), ('ship: sweep skips v3+ (swept v3+ = 0)', 0.0)):
        row = []
        for g in gains:
            b = B0 * (1 + g)
            row.append(S.PTS * (walk(QE, E3P, b, sf)[0] - walk(Q, V0WL, b)[0]))
        pr(f'   {name:6s} {conv:39s}' + ' '.join(f'{v:+7.2f}' for v in row))
    for mult in (1.2, 1.3, 1.5):
        b = S.HALF_TOK * mult
        g, adm, val, sv = walk(QE, E3P, b)
        g0 = walk(Q, V0WL, b)[0]
        pr(f'   {name} at ro7 table x{mult} (= +{100 * (mult / 0.88 - 1):.0f}% over v7): E3\'-V0WL {g - g0:+.2f} w-solves = '
           f'{S.PTS * (g - g0):+.2f} pts; v3+ admitted {adm:.1f}, v3+ in-budget value {val:.2f} w, v3+ sweep-credited {sv:.2f} w')

# ---------------- D. sensitivity to the v3+ rate (SMOOTH, ship convention)
pr('\nD. SMOOTH, ship convention: E3\'-V0WL points vs P(natural AND correct | v3+ failed)')
pr('   p_nc   ' + ' '.join(f'{"+%d%%" % round(100 * g):>7s}' for g in gains))
for p_ in (0.20, 0.25, 0.30, 0.36, 0.40, 0.482, 0.60):
    QE = qs_with(p_)
    pr(f'   {p_:.3f} ' + ' '.join(
        f'{S.PTS * (walk(QE, E3P, B0 * (1 + g), 0.0)[0] - walk(qs, V0WL, B0 * (1 + g))[0]):+7.2f}' for g in gains))
open(os.path.join(HERE, 'vt1_recheck_output.txt'), 'w').write('\n'.join(out))
