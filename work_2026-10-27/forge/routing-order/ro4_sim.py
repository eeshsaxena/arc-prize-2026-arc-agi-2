#!/usr/bin/env python3
"""routing-order step 4: walk the hidden-half queue (eval2 proxy, T420 / 61,440 / rv3 = version 7) under a
token budget, with REAL per-output Qwen outcomes where we have them, and compare deployable orders.

Queue per half (bm4/bm9 machinery, T420 reached map): 55 low-vote (votes 1-2) + 25 reached no-candidate + 46
unreached (votes 0) = 126 outputs. Each output carries an outcome:
  * 61K trace (G2c 48 + MEAS-1 holdout 56): realized correct / natural / tokens (s1 + s2)          [V]
  * only a G2 45K trace (30): expectation from the 68 G2->61K pairs by G2 class (ro4 IMPUTE)       [V calib]
  * no trace (NVARC-solved outputs, 5 others): tier mean; NVARC-solved: P = 0.33 * 1.43 (bm4 P45 'solved' x g)  [M]
Merge (v7): votes 0 -> attempt_1; votes 1-2 -> attempt_2 (a2-only NVARC solve lost if Qwen wrong);
votes >= 3 (only in the extension) -> only a NATURAL Qwen answer replaces attempt_2 (A3).
Budget: bm4 T420/61K Qwen tokens per half = 2.743M completion tokens (5.486M per run, R 350 tok/s); after it runs
out, the next conc/2 = 12 outputs per half are swept at 0.5 x their value (bm4 convention).
Points: public LB = 100/120 x ALPHA (0.728, bm4 calibration) x w-solves gained in the half = 0.607 per w-solve.
Cost unit: 'tok' = completion tokens (bm4-consistent); 'det' = tokens + PW x (prompt + forced re-prefill), budget
scaled so v7 covers the same outputs.
Bootstrap: resample the 126 queue outputs with replacement (2,000x), report the order's gain vs v7 with 90% CI."""
import json, os, sys, random, collections, math
HERE = os.path.dirname(os.path.abspath(__file__))
BM = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math/'
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, BM)
import bm4_designs as D

T = {r['key']: r for r in json.load(open(os.path.join(HERE, 'ro1_table.json')))}
P = dict(D.BASE, S=420, cap=61440, rv=3, sweep_margin=12)
NV, REACHED = D.nv_part(P)
TOK_RUN, _, _ = D.budget_tokens(P)
HALF_TOK = TOK_RUN / 2
PTS = 100 / 120 * D.ALPHA
SWEEP_N, SWEEP_F = 12, 0.5
PW = float(os.environ.get('RO_PW', '0.17'))

# ---- imputation table: G2 class -> 61K (p correct, tokens, p natural); 68 pairs
pairs = collections.defaultdict(list)
for r in T.values():
    if 'q61' in r and 'q45' in r:
        a = r['q45']
        pairs[(a['mode'] == 'natural', a['correct'])].append(r['q61'])
IMP = {k: (sum(q['correct'] for q in v) / len(v), sum(q['s1'] + q['s2'] for q in v) / len(v),
           sum(q['mode'] == 'natural' for q in v) / len(v)) for k, v in pairs.items()}
q61 = [r for r in T.values() if 'q61' in r]


def tier_mean(pred):
    s = [r['q61'] for r in q61 if pred(r)]
    return (sum(q['correct'] for q in s) / len(s), sum(q['s1'] + q['s2'] for q in s) / len(s),
            sum(q['mode'] == 'natural' for q in s) / len(s))


TM = {'cand': tier_mean(lambda r: 0 < r['votes'] < 3), 'nocand': tier_mean(lambda r: r['votes'] == 0),
      'v3+': tier_mean(lambda r: r['votes'] >= 3)}
P_SOLVED = min(0.9, D.P45['solved'] * D.CURVE[61440][0] / D.CURVE[45056][0])


def outcome(r):
    """(p_correct, tokens, p_natural, source)"""
    if 'q61' in r:
        q = r['q61']
        return float(q['correct']), q['s1'] + q['s2'], float(q['mode'] == 'natural'), 'real61'
    if 'q45' in r:
        a = r['q45']
        p, t, n = IMP[(a['mode'] == 'natural', a['correct'])]
        return p, t, n, 'imp45'
    if r['nv'] == 'solved':
        return P_SOLVED, TM['cand'][1], 0.5, 'solved-prior'
    m = TM['cand' if 0 < r['votes'] < 3 else ('nocand' if r['votes'] == 0 else 'v3+')]
    return m[0], m[1], m[2], 'tier-mean'


def build_queue(extend_v3=False, extend_v4=False):
    q = []
    for o in D.OUT:
        r = T[o['k']]
        reached = REACHED[o['k']]
        v = r['votes'] if reached else 0
        hi = (v == 3 and extend_v3) or (v >= 4 and extend_v4)
        if v >= 3 and not hi:
            continue
        p, tok, pn, src = outcome(r)
        nv = r['nv'] if reached else ('unreached-' + r['nv'])
        it = dict(k=o['k'], task=r['task'], v=v, w=r['w'], n_test=r['n_test'], ptok=r['ptok'], cells=r['cells'],
                  shape=r['shape_kind'], n_train=r['n_train'], n_grids=r['n_grids'] if reached else 0,
                  kg_margin=r['kg_margin'] if reached else 0, reached=reached, nv=nv, a1_ok=r['a1_ok'] and reached,
                  a2_only=r['a2_only'] and reached, p=p, pn=pn, tok=tok, src=src)
        if hi:   # A3: only a natural answer is used, so no forced commit: forced traces stop at the cap
            it['tok'] = pn * min(tok, 61440) + (1 - pn) * 61440 if src != 'real61' else (
                tok if r['q61']['mode'] == 'natural' else 61440)
            it['re'] = 0.0
        else:
            it['re'] = (1 - pn) * (r['ptok'] + 61440)    # forced commit re-prefill (expected)
        it['det'] = it['tok'] + PW * (it['ptok'] + it['re'])
        # value of one completed sample
        if v >= 3:
            if r['nv'] == 'solved':
                val = -it['w'] * (pn * (1 - p) if it['a2_only'] else 0.0)
            else:
                # P(correct AND natural): realized -> exact; else approx p * natural-precision share
                val = it['w'] * (p * pn if src != 'real61' else p * pn)
        elif v > 0 and r['nv'] == 'solved':
            val = -it['w'] * (1 - p) if it['a2_only'] else 0.0
        else:
            val = it['w'] * p
        it['val'] = val
        q.append(it)
    return q


def walk(items, order_key, budget, cost='tok', dyn_sib=None):
    """Static order walk; returns (w-solves gained, outputs fully covered)."""
    seq = sorted(items, key=order_key) if order_key else list(items)
    if dyn_sib:
        seq = dyn_sib(seq)
    left, g, cov, swept = budget, 0.0, 0, 0
    for it in seq:
        c = it[cost]
        if left > 0:
            f = min(1.0, left / c)
            left -= f * c
            g += f * it['val']
            cov += f
            if f < 1.0:
                swept += 1
        elif swept < SWEEP_N:
            swept += 1
            g += SWEEP_F * it['val']
        else:
            break
    return g, cov


def sib_defer(latency=12):
    """Dynamic: the 2nd+ output of a multi-test task waits until the first is decided (latency = queue items admitted
    meanwhile ~ one concurrency wave per half); then natural -> keep its slot right away, forced -> to the very end."""
    def f(seq):
        firsts, later = [], collections.defaultdict(list)
        seen = set()
        for it in seq:
            (later[it['task']].append(it) if it['task'] in seen else firsts.append(it))
            seen.add(it['task'])
        out, pending, tail = [], [], []
        for i, it in enumerate(firsts):
            out.append(it)
            for sib in later.get(it['task'], []):
                pending.append((i + latency, it, sib))
            ready = [x for x in pending if x[0] <= i]
            for x in ready:
                pending.remove(x)
                (out.append(x[2]) if x[1]['pn'] >= 0.5 else tail.append(x[2]))
        for x in pending:
            (out.append(x[2]) if x[1]['pn'] >= 0.5 else tail.append(x[2]))
        return out + tail
    return f


ORDERS = {
    'v7 (cand v asc, nocand; prompt asc)': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'B: big>=600 last in tier (bm8, pre-registered 10-23)': lambda x: (x['v'] == 0, x['cells'] >= 600, x['v'], x['ptok']),
    'W: single-test first in tier (w-aware)': lambda x: (x['v'] == 0, x['n_test'] > 1, x['v'], x['ptok']),
    'BW: big last, then multi-test last, in tier': lambda x: (x['v'] == 0, x['cells'] >= 600, x['n_test'] > 1, x['v'], x['ptok']),
    'P: cand prompt asc (ignore v1/v2)': lambda x: (x['v'] == 0, x['ptok']),
    'PW: cand prompt/w asc': lambda x: (x['v'] == 0, x['ptok'] / x['w']),
}


def prior_score(x):
    """A-priori value/cost score (no fitting on these outcomes): tier rate from G2 45K x big-grid factor from
    G2 45K (6/31 vs 20/67 -> 0.65x) x w / expected tokens (constant)."""
    base = (16 / 49) if x['v'] > 0 else (7 / 39)
    big = 0.65 if x['cells'] >= 600 else 1.0
    return -(base * big * x['w'])


ORDERS['S0: a-priori score (G2 rates x big 0.65 x w), global'] = prior_score

if __name__ == '__main__':
    out = []
    pr = lambda s: (print(s), out.append(s))
    q = build_queue()
    src = collections.Counter(it['src'] for it in q)
    tiers = collections.Counter('cand' if it['v'] > 0 else ('nocand-reached' if it['reached'] else 'unreached') for it in q)
    pr(f'queue per half {len(q)} {dict(tiers)}; outcome sources {dict(src)}; IMP {json.dumps({str(k): [round(x, 3) for x in v] for k, v in IMP.items()})}')
    pr(f'budget per half {HALF_TOK / 1e6:.3f}M tokens; PTS per w-solve {PTS:.3f}; PW {PW}')
    v7 = ORDERS['v7 (cand v asc, nocand; prompt asc)']
    for cost in ('tok', 'det'):
        if cost == 'det':
            seq = sorted(q, key=v7)
            # scale: same covered outputs as the token walk
            g0, cov0 = walk(q, v7, HALF_TOK, 'tok')
            n = int(cov0)
            budget = sum(it['det'] for it in seq[:n]) + (cov0 - n) * seq[n]['det']
        else:
            budget = HALF_TOK
        pr(f'\n===== cost unit {cost}, budget {budget / 1e6:.3f}M')
        for mult in (0.8, 1.0, 1.1, 1.2, 1.3, 1.5):
            B = budget * mult
            base, cov = walk(q, v7, B, cost)
            line = f'  thru x{mult:.1f}: v7 w-solves {base:5.2f} (cov {cov:5.1f})'
            pr(line)
            for name, key in list(ORDERS.items())[1:] + [('SIB: v7 + sibling deferral', None)]:
                ds = sib_defer() if name.startswith('SIB') else None
                kk = v7 if ds else key
                g, c = walk(q, kk, B, cost, ds)
                rng = random.Random(7)
                d = []
                for _ in range(1000):
                    qq = [rng.choice(q) for _ in q]
                    d.append(walk(qq, kk, B, cost, ds)[0] - walk(qq, v7, B, cost)[0])
                d.sort()
                pr(f'      {name:58s} {g:5.2f}  d {g - base:+5.2f} w = {PTS * (g - base):+5.2f} pts  90% [{PTS * d[50]:+.2f},{PTS * d[950]:+.2f}]  cov {c:5.1f}')
            # oracle bound: realized value per cost, descending (not deployable)
            og, oc = walk(q, lambda x: -x['val'] / x[cost], B, cost)
            pr(f'      {"ORACLE (realized value/cost; NOT deployable)":58s} {og:5.2f}  d {og - base:+5.2f} w = {PTS * (og - base):+5.2f} pts')
    open(os.path.join(HERE, f'ro4_sim_output_pw{PW}.txt'), 'w').write('\n'.join(out))
