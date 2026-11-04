#!/usr/bin/env python3
"""verify (skeptic) for lever cand-big-last, step 1: queue composition + the big-vs-small evidence de-duplicated.
Reads only; reuses routing-order/ro4_sim.py (build_queue, walk) and ro1_table.json."""
import os, sys, io, contextlib, collections, json, math
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order'
sys.path.insert(0, RO)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S
HERE = os.path.dirname(os.path.abspath(__file__))
out = []
pr = lambda s='': (print(s), out.append(s))
T = json.load(open(os.path.join(RO, 'ro1_table.json')))


def fisher_one_sided(a, n1, c, n2):
    """P(X <= a) for X = solves among group1 (size n1) under hypergeometric with total solves a+c."""
    K, N = a + c, n1 + n2
    tot = math.comb(N, n1)
    return sum(math.comb(K, x) * math.comb(N - K, n1 - x) for x in range(0, a + 1)) / tot


# ---- (1) de-duplicated evidence, V100 votes (as in ro12) and the queue's T420 votes
pr('== (1) cand tier (votes 1-2) big >= 600 vs small, UNIQUE outputs (61K outcome preferred, else 45K)')
for lab, vf in (('V100 votes', lambda r: r['votes']), ):
    rows = [r for r in T if 0 < vf(r) < 3 and ('q61' in r or 'q45' in r)]
    for kind in ('61K only', '61K else 45K', '45K only'):
        def oc(r):
            if kind == '61K only':
                return r['q61']['correct'] if 'q61' in r else None
            if kind == '45K only':
                return r['q45']['correct'] if 'q45' in r else None
            return r['q61']['correct'] if 'q61' in r else r['q45']['correct']
        b = [oc(r) for r in rows if r['cells'] >= 600 and oc(r) is not None]
        s = [oc(r) for r in rows if r['cells'] < 600 and oc(r) is not None]
        p = fisher_one_sided(sum(b), len(b), sum(s), len(s))
        pr(f'   {lab} {kind:12s}: big {sum(b)}/{len(b)} ({sum(b)/max(1,len(b)):.2f})  small {sum(s)}/{len(s)} ({sum(s)/max(1,len(s)):.2f})  Fisher one-sided p {p:.3f}')
# by task (outputs of the same task are correlated)
rows = [r for r in T if 0 < r['votes'] < 3 and 'q61' in r]
big_tasks = collections.Counter(r['task'] for r in rows if r['cells'] >= 600)
pr(f'   61K big cand outputs come from {len(big_tasks)} distinct tasks: {dict(big_tasks)}')
for r in sorted([r for r in T if 0 < r['votes'] < 3 and r['cells'] >= 600], key=lambda r: r['key']):
    pr(f'     {r["key"]:12s} v{r["votes"]} cells {r["cells"]:6.0f} kind {r["shape_kind"]} ptok {r["ptok"]:6d} nv {r["nv"]:7s} '
       f'q61 {r["q61"]["correct"] if "q61" in r else "-"!s:5s} ({r["q61"]["src"] if "q61" in r else ""}) q45 {r["q45"]["correct"] if "q45" in r else "-"!s:5s}')

# ---- (2) the half queue as the walk sees it
q = S.build_queue()
v7 = lambda x: (x['v'] == 0, x['v'], x['ptok'])
B = lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'], x['ptok'])
cand = [x for x in q if x['v'] > 0]
pr(f'\n== (2) half queue {len(q)}; cand tier {len(cand)}; big cand {sum(x["cells"] >= 600 for x in cand)}')
for name, key in (('v7', v7), ('B', B)):
    seq = sorted(q, key=key)
    pr(f'-- {name} order, cand tier + first 6 no-cand (pos key v cells ptok src p val tok)')
    cum = 0
    for i, x in enumerate(seq[:61]):
        cum += x['tok']
        pr(f'   {i:3d} {x["k"]:12s} v{x["v"]} cells {x["cells"]:6.0f} ptok {x["ptok"]:6d} {x["src"]:12s} p {x["p"]:.2f} '
           f'val {x["val"]:+.2f} tok {x["tok"]/1e3:5.1f}K cum {cum/1e6:5.2f}M {"BIG" if x["cells"] >= 600 and x["v"] > 0 else ""}')
pr(f'   HALF_TOK {S.HALF_TOK/1e6:.3f}M; x0.88 = {0.88*S.HALF_TOK/1e6:.3f}M, x1.0 = {S.HALF_TOK/1e6:.3f}M')

# ---- (3) decomposition of B's REAL gain at several budgets: per output contribution
def contrib(seq, budget):
    left, sw, res = budget, 0, {}
    for it in seq:
        c = it['tok']
        if left > 0:
            f = min(1.0, left / c); left -= f * c; res[it['k']] = f
            if f < 1: sw += 1
        elif sw < S.SWEEP_N:
            sw += 1; res[it['k']] = S.SWEEP_F
        else:
            res[it['k']] = 0.0
    return res
pr('\n== (3) which outputs change value under B (REAL), gain = sum (fB - f7) * val')
for m in (0.80, 0.88, 0.95, 1.0, 1.1):
    bud = S.HALF_TOK * m
    c7 = contrib(sorted(q, key=v7), bud); cB = contrib(sorted(q, key=B), bud)
    tot = 0; lines = []
    for x in q:
        d = (cB.get(x['k'], 0) - c7.get(x['k'], 0)) * x['val']
        if abs(cB.get(x['k'], 0) - c7.get(x['k'], 0)) > 1e-9:
            lines.append(f'{x["k"]}(v{x["v"]},{"big" if x["cells"]>=600 else "sm"},val {x["val"]:.2f},f {c7.get(x["k"],0):.2f}->{cB.get(x["k"],0):.2f})')
        tot += d
    pr(f'   x{m:.2f}: d w-solves {tot:+.2f} = {S.PTS*tot:+.2f} pts; changed: ' + '; '.join(lines))
open(os.path.join(HERE, 'cbl1_queue_stats_output.txt'), 'w').write('\n'.join(out))
