"""skeptic: value of the no-candidate reorder when only the first k no-cand outputs per half are admitted, late, at a
cap_time-reduced cap c (tb3 REALQ: v7 admits 0 no-cand per half, +PC ~2.9, +PC+sw6/ad10/f1.0 ~5.9, x1.25+PC ~14).
Per-output value at cap c: realized 61K traces -> the replay at c (natural finish <= c counts as is); 45K-only (imp45)
-> G2 trace if natural finish <= c else (forced lottery 0.07); no trace -> tier mean x CURVE ratio.
Orders on the ro4 per-half queue (votes 0 part only): v7 (prompt asc), V0W, V0WL. A-priori variant: every no-cand output
gets the same p (pooled), so only w differs. Points = 0.607 per w-solve (ro4 PTS)."""
import os, sys, json, random, collections
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/')
import ro4_sim as S
T = S.T
q = [it for it in S.build_queue() if it['v'] == 0]
long1 = lambda x: x['n_test'] == 1 and x['ptok'] >= 14000
ORD = {'v7': lambda x: x['ptok'],
       'V0W': lambda x: (x['n_test'] > 1, x['ptok']),
       'V0WL': lambda x: (x['n_test'] > 1, not long1(x), x['ptok'])}
FORCED = 0.07  # tb3: forced-commit solve rate for cuts >= 24K (24/343 replays)

def p_at(it, c):
    r = T[it['k']]
    if r.get('q61'):
        q61 = r['q61']
        if q61['mode'] == 'natural' and q61['s1'] <= c:
            return float(q61['correct'])
        rep = q61.get('rep') or {}
        ks = [int(k) for k in rep if int(k) <= c]
        if ks:
            return float(rep[str(max(ks))]['correct'])
        return FORCED
    if r.get('q45') and r['q45'].get('mode'):
        a = r['q45']
        if a['mode'] in ('natural', 'continued') and a['s1'] <= c:
            return float(a['correct'])
        return FORCED
    return it['p'] * S.D.CURVE[24576 if c < 32768 else 32768][0] / S.D.CURVE[61440][0]

def gain(items, order, k, c, apriori=None):
    seq = sorted(items, key=ORD[order])
    tot, left = 0.0, k
    for it in seq:
        if left <= 0:
            break
        f = min(1.0, left)
        p = apriori if apriori is not None else p_at(it, c)
        tot += f * it['w'] * p
        left -= f
    return tot

pool = {c: sum(p_at(it, c) for it in q) / len(q) for c in (24576, 32768, 61440)}
print('no-cand per-half queue', len(q), 'outputs; pooled p at 24K/32K/61K:', {c: round(v, 3) for c, v in pool.items()})
tasks = collections.defaultdict(list)
for it in q:
    tasks[it['task']].append(it)
tl = list(tasks)
for k in (2.9, 5.9, 14.3):
    for c in (24576, 32768, 61440):
        row = f'k {k:4.1f} per half, cap {c:5d}:'
        for o in ('V0W', 'V0WL'):
            d = gain(q, o, k, c) - gain(q, 'v7', k, c)
            da = gain(q, o, k, c, pool[c]) - gain(q, 'v7', k, c, pool[c])
            rng = random.Random(5); bs = []
            for _ in range(1000):
                qq = [x for t in (rng.choice(tl) for _ in tl) for x in tasks[t]]
                bs.append(gain(qq, o, k, c) - gain(qq, 'v7', k, c))
            bs.sort()
            row += f'  {o}: data {S.PTS*d:+.2f} [{S.PTS*bs[50]:+.2f},{S.PTS*bs[950]:+.2f}] a-priori {S.PTS*da:+.2f} |'
        print(row)
print('\nfirst 6 no-cand outputs per order (key, n_test, ptok, p@24K, p@32K, p@61K):')
for o in ORD:
    print(' ', o, [(it['k'], it['n_test'], it['ptok'], round(p_at(it, 24576), 2), round(p_at(it, 32768), 2), round(p_at(it, 61440), 2)) for it in sorted(q, key=ORD[o])[:6]])
