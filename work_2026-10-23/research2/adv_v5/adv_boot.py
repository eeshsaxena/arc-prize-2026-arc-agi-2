"""Adversarial bootstrap of v5 (T420, true 61,440 cap, rv3, sweep 12) minus v3 (T330, 45K, rv4) in E (one public half).
Differences from bm7: (1) NVARC part from a TASK-LEVEL bootstrap of eval2 on the Kaggle per-task-seconds map (dev120)
with V100 or Kaggle-kgmon labels (50/50), not a point estimate from gamma; (2) reached sets for the Qwen tiers use the
Kaggle-seconds map; (3) wider throughput penalty at 81,920 (RREL60 ~ U[0.80, 0.95]) and wider unreached-tier rate
(blank x U[0.6, 1.5]); (4) overlap of v3-Qwen and v5-NVARC solves on window tasks (U[0, 0.4] pts);
(5) v5-only long-context failure risk p ~ U[0, 0.04] costing the whole v5 Qwen part."""
import os, sys, json, random, collections, math, importlib.util
os.environ['BM4_QUIET'] = '1'
BM = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/budget_math'
sys.path.insert(0, BM)
import bm4_designs as D
import bm7_uncertainty as U
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
M = D.M
R2 = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/'
K = json.load(open(R2 + 'kaggle_nvarc_fullcost_eval2_times.json'))
sec = {t: v['seconds'] for t, v in K['finished'].items()}
_T = sum(sec[t] for t in M.order); _c = 0; KMAP = {}
for t in M.order:
    _c += sec[t]; KMAP[t] = _c / _T
GMAP = M.time_frac_map
import nv_boot as NB   # prints its own summary on import
V5 = dict(S=420, cap=61440, rv=3, sweep_margin=12)
rng = random.Random(23)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
rows = []
for i in range(N):
    P45, cur, rrel, base, v3mean = U.draw(rng)
    P45['unr'] = P45['blank'] * rng.uniform(0.6, 1.5)
    rrel[61440] = rng.uniform(0.80, 0.95)
    base['R45'] = rng.uniform(330, 400)
    usek = rng.random() < 0.5
    M.time_frac_map = (lambda g: KMAP) if usek else GMAP
    D.P45.clear(); D.P45.update(P45); D.CURVE.clear(); D.CURVE.update(cur)
    D.RREL.clear(); D.RREL.update(rrel); D.BASE.clear(); D.BASE.update(base)
    r3 = D.run(alpha=1.0); r5 = D.run(alpha=1.0, **V5)
    alpha = max(0.2, (v3mean - r3['nv']) / max(0.1, r3['q']))
    dq = alpha * (r5['q'] - r3['q'])
    # NVARC delta: task bootstrap
    s = [rng.choice(NB.tasks) for _ in NB.tasks]
    L = NB.labV if rng.random() < 0.5 else NB.labK
    dnv = 28.98 * (NB.keep(s, L, 420) - NB.keep(s, L, 330))
    ov = rng.uniform(0.0, 0.4)
    pf = rng.uniform(0.0, 0.04)
    q5 = alpha * r5['q']
    d = dnv + dq - ov - pf * q5
    rows.append(dict(d=d, dnv=dnv, dq=dq, alpha=alpha, usek=usek))
M.time_frac_map = GMAP
q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
for key in ('d', 'dnv', 'dq'):
    xs = [r[key] for r in rows]
    print(f'{key:4s} mean {sum(xs)/len(xs):+.2f} med {q(xs,.5):+.2f} 10% {q(xs,.1):+.2f} 90% {q(xs,.9):+.2f} 5% {q(xs,.05):+.2f}  P(<0) {sum(x<0 for x in xs)/len(xs):.3f}  P(<1) {sum(x<1 for x in xs)/len(xs):.3f}')
for usek in (True, False):
    xs = [r['dq'] for r in rows if r['usek'] == usek]
    print(f'  dq with {"Kaggle-seconds" if usek else "gamma"} map: mean {sum(xs)/len(xs):+.2f} 10% {q(xs,.1):+.2f} 90% {q(xs,.9):+.2f}')
d = [r['d'] for r in rows]
for shrink in (1.0, 0.8, 0.6):
    print(f'shrink x{shrink}: mean {shrink*sum(d)/len(d):+.2f}  P(true delta >= 1) {sum(shrink*x >= 1 for x in d)/len(d):.2f}')
json.dump(rows, open(os.path.join(HERE, 'adv_boot_rows.json'), 'w'))
