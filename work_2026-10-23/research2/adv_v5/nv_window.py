"""Adversarial check of the T_switch 330->420 NVARC gain: which eval2 tasks fall in the window, with which labels."""
import json, importlib.util, random, math, collections
spec = importlib.util.spec_from_file_location('m4h', 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results/model_v4h.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
K = json.load(open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/kaggle_nvarc_fullcost_eval2_times.json'))
sec = {t: v['seconds'] for t, v in K['finished'].items()}
cand = K['tasks_with_correct_candidate']
order = M.order
print('tasks', len(order), 'with kaggle secs', sum(t in sec for t in order))
T = sum(sec[t] for t in order)
cum = 0; frac = {}
for t in order:
    cum += sec[t]; frac[t] = cum / T
# task-level V100 labels: weight per task = solved outputs / n
lab = collections.defaultdict(float); blank = collections.defaultdict(float)
for o in M.OUT:
    if o['st'] == 'solved': lab[o['t']] += o['w']
    if o['st'] == 'blank': blank[o['t']] += o['w']
full = sum(lab.values()); print('V100 solved task-weight', round(full, 2), 'blank tw', round(sum(blank.values()), 2))
def f(S): return (S - 5) / 640
for S in (330, 360, 390, 420, 450, 480):
    keep = sum(lab[t] for t in order if frac[t] <= f(S)) / full
    keepb = sum(lab[t] + 0.06 * blank[t] for t in order if frac[t] <= f(S)) / sum(lab[t] + 0.06 * blank[t] for t in order)
    nreach = sum(1 for t in order if frac[t] <= f(S))
    print(f'S {S} f {f(S):.3f} reached {nreach:3d} keep(V100) {keep:.3f} keep(+blank .06) {keepb:.3f}')
print('\nwindow tasks (330 < t <= 420):')
win = [t for t in order if f(330) < frac[t] <= f(420)]
for t in win:
    print(f'  {t} frac {frac[t]:.3f} secs {sec[t]:6.0f} V100 solved_tw {lab[t]:.2f} blank_tw {blank[t]:.2f} kaggle_cand {cand.get(t)}')
print('n window tasks', len(win), 'V100 solved tw in window', round(sum(lab[t] for t in win), 2), 'kaggle-cand tasks', sum(1 for t in win if t in cand))
# per-rank solve rates
idx = {t: i for i, t in enumerate(order)}
print('\nV100 solve rate by cheap-first decile (12 tasks each):')
for d in range(10):
    ts = order[d * 12:(d + 1) * 12]
    print(f'  decile {d} frac_end {frac[ts[-1]]:.3f} V100 tw {sum(lab[t] for t in ts):.2f} kaggle-cand {sum(1 for t in ts if t in cand)}')
