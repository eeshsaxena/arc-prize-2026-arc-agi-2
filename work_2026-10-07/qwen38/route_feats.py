#!/usr/bin/env python3
"""Per-output NVARC confidence features on the eval2 dumps, to choose which outputs a hybrid
routes to Qwen. Label = solved by the notebook's selection (attempt_1 probmul, attempt_2 kgmon)."""
import os, bz2, pickle, json
import numpy as np
ROOT = os.path.expanduser('~/arc-prize-2026')
sol = json.load(open(ROOT + '/TRM/kaggle/combined/arc-agi_evaluation2_solutions.json'))
dr = {}
for store in ('/scratch-qwen/out', '/scratch-qwen/out_missing'):
    for fn in os.listdir(ROOT + store):
        if fn.startswith('_'):
            continue
        try:
            with bz2.BZ2File(os.path.join(ROOT + store, fn)) as f:
                outs = pickle.load(f)
        except Exception:
            continue
        d = dr.setdefault(fn.split('.')[0], {})
        for i, s in enumerate(outs):
            d['%s%s.out%d' % (store, fn, i)] = s
H = lambda g: tuple(map(tuple, g))
def groups(gs):
    sc = {}
    for g in gs.values():
        sc.setdefault(H(g['solution']), [[], g['solution']])[0].append(g)
    return list(sc.values())
def kg(gs): return len(gs) - np.mean([np.mean(g['score_aug']) for g in gs])
def pm(gs, b=3):
    return np.sum([b - g['beam_score'] for g in gs]) + np.mean([np.sum([b - s for s in g['score_aug']]) for g in gs])
eq = lambda a, b: np.asarray(a).shape == np.asarray(b).shape and bool((np.asarray(a) == np.asarray(b)).all())
rows = []
for tid, outs in sol.items():
    for ti, gold in enumerate(outs):
        gs = dr.get('%s_%d' % (tid, ti))
        r = {'key': '%s_%d' % (tid, ti)}
        if not gs:
            r.update(status='blank', n_grids=0, top_votes=0, kg_margin=0.0, kg_top=-99.0); rows.append(r); continue
        G = groups(gs)
        k = sorted(((kg(s), s, o) for s, o in G), key=lambda x: -x[0])
        p = sorted(((pm(s), o) for s, o in G), key=lambda x: -x[0])
        a1 = p[0][1]; a2 = k[0][2] if not eq(k[0][2], a1) else (p[1][1] if len(p) > 1 else None)
        s1, s2 = eq(a1, gold), (a2 is not None and eq(a2, gold))
        r.update(status='solved' if (s1 or s2) else 'failed', a1_ok=s1, a2_only=(s2 and not s1),
                 n_grids=len(G), top_votes=len(k[0][1]), kg_top=round(float(k[0][0]), 3),
                 kg_margin=round(float(k[0][0] - (k[1][0] if len(k) > 1 else 0.0)), 3))
        rows.append(r)
json.dump(rows, open(os.path.expanduser('~/route_feats.json'), 'w'))
st = [r['status'] for r in rows]
print('outputs', len(rows), {s: st.count(s) for s in set(st)}, 'a2-only solves', sum(r.get('a2_only', False) for r in rows))
print('top_votes of solved:', sorted(r['top_votes'] for r in rows if r['status'] == 'solved'))
print('top_votes of failed:', sorted(r['top_votes'] for r in rows if r['status'] == 'failed'))
for thr in (4, 6, 8, 10, 12, 14, 16):
    low = [r for r in rows if r['top_votes'] < thr]
    print(f'route top_votes<{thr}: {len(low)} outputs | failed/blank {sum(r["status"]!="solved" for r in low)} | solved {sum(r["status"]=="solved" for r in low)} (a1 {sum(bool(r.get("a1_ok")) for r in low)}, a2-only {sum(bool(r.get("a2_only")) for r in low)})')
