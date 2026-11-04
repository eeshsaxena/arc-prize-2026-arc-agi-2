"""Adversarial recompute of NVARC keep at T_switch using Kaggle per-task times (argszeroreg dev120 v2)
and three label sets: V100 per-output, Kaggle kgmon top-2 (printed set, log line 17208), Kaggle any-candidate."""
import json, re, random, collections
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
R2 = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/'
ch = json.load(open(B + 'hybrid/rehearsal/ev2_ch.json'))
stt = json.load(open(B + 'qwen38/nvarc_eval2_peroutput.json'))
kt = json.load(open(R2 + 'kaggle_nvarc_fullcost_eval2_times.json'))
sec = {k: v['seconds'] for k, v in kt['finished'].items()}
log = open(R2 + 'raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt', encoding='utf-8', errors='replace').read().split('\n')
idx = [i for i, l in enumerate(log) if "acc:" in l and "/117" in l]
print('acc lines:', [log[i].strip() for i in idx])
pm = eval(log[idx[0] - 1].strip())   # probmul_3 top-2 set
kg = eval(log[idx[1] - 1].strip())   # kgmon top-2 correct set
assert 'kgmon' in log[idx[1]]
ntest = {t: len(ch[t]['test']) for t in ch}

def ntok(g): return len(g) * (len(g[0]) + 1) if len(g) else 0
def ew(task):
    tt = sum(ntok(p['input']) + ntok(p['output']) for p in task['train'])
    r = sorted(ntok(p['output']) / max(1, ntok(p['input'])) for p in task['train'])
    ratio = r[len(r) // 2]
    te = sum(ntok(t['input']) * (1 + ratio) for t in task['test'])
    return tt * 16 + te * 8 * len(task['test'])
order = sorted(ch, key=lambda k: ew(ch[k]))

# label sets: task -> solved weight (sum over outputs of 1/n)
def lab_v100(): return {t: sum(1 / ntest[t] for i in range(ntest[t]) if stt[f'{t}_{i}'] == 'solved') for t in ch}
def lab_set(S):
    d = collections.defaultdict(float)
    for k in S:
        t, i = k.rsplit('_', 1); d[t] += 1 / ntest[t]
    return {t: d.get(t, 0.0) for t in ch}
def lab_cand():
    c = kt['tasks_with_correct_candidate']
    return {t: (len(c[t]) / ntest[t] if t in c else 0.0) for t in ch}
LAB = dict(v100=lab_v100(), kg_top2=lab_set(kg), pm_top2=lab_set(pm), cand=lab_cand())
for n, L in LAB.items(): print(f'{n:8s} total task-solves {sum(L.values()):.2f}')

def keep(L, T, tasks=None, total=640.0, setup=5.0):
    tasks = order if tasks is None else tasks
    tw = [sec[t] for t in tasks]; S = sum(tw); f = (T - setup) / total
    c = 0; got = 0; full = sum(L[t] for t in tasks)
    for t, x in zip(tasks, tw):
        c += x
        if c / S <= f + 1e-9: got += L[t]
    return got / full if full else float('nan'), got, full

Ts = (330, 360, 390, 420, 450, 480, 540)
for n, L in LAB.items():
    row = [f'T{T} {keep(L, T)[0]:.3f}' for T in Ts]
    print(f'{n:8s}', ' | '.join(row))
# solves in each window, in task units (eval2 = one half)
for n, L in LAB.items():
    a = keep(L, 330); b = keep(L, 420); c = keep(L, 480)
    print(f'{n:8s} window 330-420: {b[1]-a[1]:.2f} task-solves (of {a[2]:.1f}); 420-480: {c[1]-b[1]:.2f}')
# which tasks fall in window 330-420 (kg labels)
f330 = (330 - 5) / 640; f420 = (420 - 5) / 640
tw = [sec[t] for t in order]; S = sum(tw); c = 0
print('tasks completing in (330,420] window; kg label / v100 label / v100 statuses / seconds:')
for t, x in zip(order, tw):
    c += x
    if f330 < c / S <= f420:
        print('  ', t, f'{LAB["kg_top2"][t]:.2f}', f'{LAB["v100"][t]:.2f}', [stt[f"{t}_{i}"] for i in range(ntest[t])], x)
# V100-blank outputs that Kaggle solves
bl = [k for k, v in stt.items() if v == 'blank']
print('V100-blank outputs:', len(bl), 'Kaggle kg-solved among them:', sum(1 for k in bl if k in kg))
print('V100-solved outputs:', sum(1 for v in stt.values() if v == 'solved'), 'also Kaggle kg-solved:', sum(1 for k, v in stt.items() if v == 'solved' and k in kg))
# bootstrap delta keep (330->420) and NVARC points at nv_mean 28.98, resampling tasks
random.seed(0)
for n in ('v100', 'kg_top2', 'cand'):
    L = LAB[n]; ds = []
    for _ in range(4000):
        samp = [random.choice(order) for _ in order]
        samp.sort(key=lambda k: ew(ch[k]))
        k1 = keep(L, 330, samp)[0]; k2 = keep(L, 420, samp)[0]
        if k1 == k1: ds.append(k2 - k1)
    ds.sort(); m = sum(ds) / len(ds)
    print(f'{n:8s} bootstrap dkeep 330->420 mean {m:.3f} 90% [{ds[int(.05*len(ds))]:.3f},{ds[int(.95*len(ds))]:.3f}] -> NVARC pts x28.98: {28.98*m:.2f} [{28.98*ds[int(.05*len(ds))]:.2f},{28.98*ds[int(.95*len(ds))]:.2f}]')
# sensitivity: total minutes 600/680 (hidden set heavier or lighter than 2x eval2)
for tot in (600, 640, 680):
    k1 = keep(LAB['kg_top2'], 330, total=tot)[0]; k2 = keep(LAB['kg_top2'], 420, total=tot)[0]
    print(f'total {tot}: kg keep {k1:.3f} -> {k2:.3f}  d {k2-k1:.3f}')
print('2x eval2 Kaggle minutes / 4 workers:', 2 * S / 4 / 60)
