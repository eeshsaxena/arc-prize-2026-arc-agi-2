"""time-budget lens, part 4: the NVARC side of the T_switch trade, measured directly instead of through a time map.
Hidden-set proxy = 240 tasks bootstrapped from eval2 (Kaggle stock full-config per-task seconds, argszeroreg dev120
v2; outputs solved = kgmon top-2 labels from the same run, 48 outputs), cheap-first by the lux proxy, 4 ranks with
v7's start offsets. A task counts if it COMPLETES by T (a task in decode at T keeps partial candidates: counted at
half weight, the in-training one at 0). Public points = 100/120 * solved output weight / 2 (half the tasks are
public). Prints NVARC public points at T = 360..450 and the marginal pts/min around 405, to compare with the Qwen
marginal value from tb3 (0.074 solves/min at x1.0, 0.105 with prefix caching; x 0.31 pts/solve)."""
import json, random, re, sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
import model_v4h as M
import model_kaggle_labels as K

NB = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/'
txt = open(NB + 'raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt', encoding='utf-8', errors='replace').read()
TR = {m.group(1): float(m.group(2)) for m in re.finditer(
    r"training stats for puzzle (\w+): TrainOutput\(global_step=\d+, training_loss=[^,]+, metrics=\{.train_runtime.: ([0-9.]+)", txt)}
TOT = K.sec
EW = {k: M.ew(M.ch[k]) for k in TOT}
SOLV = {}
for o in M.OUT:
    SOLV[o['t']] = SOLV.get(o['t'], 0.0) + (o['w'] if o['k'] in K.KG else 0.0)
keys = [k for k in TOT if k in TR]
OFFS = [108, 163, 208, 250]
Ts = list(range(330, 481, 15))


def completions(tasks):
    order = sorted(tasks, key=lambda k: EW[k]); t = OFFS[:]; ev = []
    for k in order:
        r = min(range(4), key=lambda i: t[i])
        s = t[r]; ev.append((s, s + TR[k], s + TOT[k], k)); t[r] = s + TOT[k]
    return ev


def pts_at(ev, T):
    E = T * 60; v = 0.0
    for s, tr_end, end, k in ev:
        if s > E:
            continue
        if end <= E:
            v += SOLV[k]
        elif tr_end <= E:
            v += 0.5 * SOLV[k]
    return 100 / 120 * v / 2


random.seed(5)
acc = {T: [] for T in Ts}
for it in range(3000):
    tasks = [random.choice(keys) for _ in range(240)]
    ev = completions(tasks)
    for T in Ts:
        acc[T].append(pts_at(ev, T))
mean = {T: sum(v) / len(v) for T, v in acc.items()}
print('NVARC public pts (proxy scale) at T: ' + ' '.join(f'{T}:{mean[T]:.2f}' for T in Ts))
full = sum(SOLV[k] for k in keys) * 100 / 120
print(f'eval2 full-run NVARC (kgmon top-2) = {full:.2f} pts on one half; repo anchors NVARC mean 28.98 -> scale x{28.98 / full:.2f}')
sc = 28.98 / full
for a, b in ((360, 390), (390, 420), (420, 450)):
    d = [x - y for x, y in zip(acc[b], acc[a])]
    d.sort(); n = len(d)
    print(f'  NVARC gain {a}->{b}: mean {sum(d) / n:+.3f} pts ({sum(d) / n * sc:+.3f} anchored) = '
          f'{sum(d) / n / (b - a):.4f} pts/min ({sum(d) / n * sc / (b - a):.4f} anchored); 90% [{d[int(.05 * n)]:+.2f},{d[int(.95 * n)]:+.2f}]')
q1, q2 = 0.074 * 0.31, 0.105 * 0.31
print(f'Qwen marginal (tb3): {q1:.4f} pts/min at v7 speed, {q2:.4f} with prefix caching (model scale; x0.6 haircut '
      f'{0.6 * q1:.4f} / {0.6 * q2:.4f})')
