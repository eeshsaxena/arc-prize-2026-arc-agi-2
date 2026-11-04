"""time-budget lens, part 1b: the repo's T_switch models are step functions of the queue position (N/2 - j), so
single-point deltas jump. Smooth them by averaging E over a grid of engine rates (R x [0.85..1.15]) and handoff
times (10..16 min), then (i) the value of a Qwen minute and (ii) the T_switch curve vs engine speed s, plus a
task bootstrap of d(390-420) in the Kaggle-labels model (adv_tswitch scaffold)."""
import sys, random
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
import model_v4h as M
import model_kaggle_labels as K
import model_kaggle_labels_b as KB

V5 = dict(rate_mult=1.38, tok_mult=1.27, R=347, route_votes=3)
V5P = dict(rate_mult=1.15, tok_mult=1.27, R=347, route_votes=3)
RG = [0.85 + 0.03 * i for i in range(11)]
HG = [10, 11, 12, 13, 14, 15, 16]
outB = KB.build_b(); tmK = K.kaggle_tm(M.order)


def smooth(f, T, kw, s=1.0, dh=0.0):
    v = [f(T, **dict(kw, R=kw['R'] * s * r, handoff=h - dh)) for r in RG for h in HG]
    return sum(v) / len(v)


fb = lambda T, **kw: KB.run(outB, tmK, T_switch=T, **kw)['E']
fm = lambda T, **kw: M.run(T_switch=T, **kw)['E']

print('== value of +1 Qwen minute at T420 (smoothed; slope over dh = -5..+5 min)')
for name, f in (('model_v4h', fm), ('kaggle_labels_b', fb)):
    for ctx, kw in (('v5', V5), ('v5 pess', V5P)):
        for s in (1.0, 1.25):
            a, b = smooth(f, 420, kw, s, -5), smooth(f, 420, kw, s, 5)
            print(f'  {name:16s} {ctx:8s} speed x{s:.2f}: {(b - a) / 10:.4f} pts/min (model scale), '
                  f'x0.6 haircut {(b - a) / 10 * 0.6:.4f}')

print('\n== smoothed T_switch curves')
Ts = (360, 375, 390, 405, 420, 435, 450)
for name, f in (('model_v4h', fm), ('kaggle_labels_b', fb)):
    for ctx, kw in (('v5', V5), ('v5 pess', V5P)):
        for s in (1.0, 1.15, 1.30):
            es = {T: smooth(f, T, kw, s) for T in Ts}
            best = max(es, key=es.get)
            print(f'  {name:16s} {ctx:8s} x{s:.2f} ' + ' '.join(f'{T}:{es[T]:.2f}' for T in Ts)
                  + f' | best {best} | d390-420 {es[390] - es[420]:+.2f}')

# task bootstrap of d(390 - 420) in the Kaggle-labels model (same resampling as adv_tswitch)
print('\n== task bootstrap (kaggle_labels_b, v5 context), d(390-420), smoothed over R grid only')
tasks = list(M.ch.keys()); by_t = {}
for o in outB:
    by_t.setdefault(o['t'], []).append(o)
random.seed(7)
res = {1.0: [], 1.25: []}
for b in range(300):
    samp = [random.choice(tasks) for _ in tasks]; bo = []; meta = {}
    for j, t in enumerate(samp):
        tid = f'{t}#{j}'
        for o in by_t[t]:
            o2 = dict(o); o2['t'] = tid; bo.append(o2)
        meta[tid] = (K.sec[t], M.ew(M.ch[t]))
    order = sorted(meta, key=lambda x: meta[x][1]); Tt = sum(meta[x][0] for x in order); c = 0; tmb = {}
    for x in order:
        c += meta[x][0]; tmb[x] = c / Tt
    if not any(o['st'] == 'solved' for o in bo):
        continue
    for s in res:
        d = 0.0
        for r in RG[::2]:
            kw = dict(V5, R=V5['R'] * s * r)
            d += KB.run(bo, tmb, T_switch=390, **kw)['E'] - KB.run(bo, tmb, T_switch=420, **kw)['E']
        res[s].append(d / len(RG[::2]))
for s, v in res.items():
    v.sort(); n = len(v)
    print(f'  speed x{s:.2f}: d390-420 mean {sum(v) / n:+.2f} median {v[n // 2]:+.2f} 90% [{v[int(.05 * n)]:+.2f},'
          f'{v[int(.95 * n)]:+.2f}] P(<0) {sum(1 for x in v if x < 0) / n:.2f}; x0.6 mean {0.6 * sum(v) / n:+.2f}')
