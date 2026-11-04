"""NVARC T330->T420 keep delta on eval2 with Kaggle per-task seconds (argszeroreg dev120, stock full-cost NVARC 4xL4),
two label sets (our V100 per-output labels, + blank 0.06; Kaggle run's own selected top-2 'score_kgmon' set),
task-level bootstrap. Points = nv_mean 28.98 x keep delta (hidden NVARC full-run mean)."""
import json, importlib.util, random, collections, ast, re
spec = importlib.util.spec_from_file_location('m4h', 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results/model_v4h.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
R2 = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/'
K = json.load(open(R2 + 'kaggle_nvarc_fullcost_eval2_times.json'))
sec = {t: v['seconds'] for t, v in K['finished'].items()}
lines = open(R2 + 'raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt', encoding='utf-8', errors='replace').read().splitlines()
ia = [i for i, l in enumerate(lines) if "35.5/117 ('score_kgmon')" in l][0]
kg = ast.literal_eval(lines[ia - 1].strip())   # set printed just before 'acc: 35.5/117 (score_kgmon)'
assert '8e5c0c38_1' in kg and len(kg) == 48, len(kg)
ntest = collections.Counter(o['t'] for o in M.OUT)
labV = collections.defaultdict(float); labK = collections.defaultdict(float)
for o in M.OUT:
    labV[o['t']] += o['w'] * (1.0 if o['st'] == 'solved' else (0.06 if o['st'] == 'blank' else 0.0))
    if o['k'] in kg: labK[o['t']] += o['w']
print('task-weight solved: V100(+blank .06)', round(sum(labV.values()), 2), '| Kaggle kgmon', round(sum(labK.values()), 2))
ew = {t: M.ew(M.ch[t]) for t in M.ch}
tasks = list(M.ch)
def keep(sample, lab, S):
    order = sorted(sample, key=lambda t: ew[t])
    T = sum(sec[t] for t in order); f = (S - 5) / 640
    c = 0; num = 0
    for t in order:
        c += sec[t]
        if c / T <= f + 1e-9: num += lab[t]
    den = sum(lab[t] for t in order)
    return num / den if den else 0.0
for name, lab in (('V100', labV), ('Kaggle', labK)):
    ks = {S: keep(tasks, lab, S) for S in (330, 360, 390, 420, 450, 480)}
    print(name, {S: round(v, 3) for S, v in ks.items()}, ' delta330->420 pts', round(28.98 * (ks[420] - ks[330]), 2))
rng = random.Random(11)
for name, lab in (('V100', labV), ('Kaggle', labK), ('mix', None)):
    ds = []
    for i in range(4000):
        s = [rng.choice(tasks) for _ in tasks]
        L = lab if lab is not None else (labV if rng.random() < 0.5 else labK)
        ds.append(28.98 * (keep(s, L, 420) - keep(s, L, 330)))
    ds.sort(); q = lambda p: ds[int(p * (len(ds) - 1))]
    print(f'{name:6s} bootstrap NVARC gain pts: mean {sum(ds)/len(ds):.2f} med {q(.5):.2f} 10% {q(.1):.2f} 90% {q(.9):.2f} 5% {q(.05):.2f} P(<1) {sum(d<1 for d in ds)/len(ds):.2f}')
