"""time-budget lens, part 1: re-use the repo's T_switch models (research/own_results/model_v4h.py and
research2/adv_tswitch/model_kaggle_labels_b.py) to answer two questions:
 (a) what is one Qwen minute worth in public points (the repo's own conversion), at T 420, v5/v7 context;
 (b) does a faster Qwen engine (+15 / +30 % tok/s) move the optimal T_switch?
Read-only on the repo; prints only."""
import sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
import model_v4h as M
import model_kaggle_labels as K
import model_kaggle_labels_b as KB

V5 = dict(rate_mult=1.38, tok_mult=1.27, R=347, route_votes=3)     # the repo's v5 = true-60K context
V5P = dict(rate_mult=1.15, tok_mult=1.27, R=347, route_votes=3)    # its pessimistic twin
Ts = (330, 360, 390, 420, 450, 480)

outB = KB.build_b(); tmK = K.kaggle_tm(M.order)

def e_b(T, **kw):
    return KB.run(outB, tmK, T_switch=T, **kw)['E']

def e_m(T, **kw):
    return M.run(T_switch=T, **kw)['E']

print('== (a) value of one Qwen minute at T420 (finite difference over handoff 14 -> 4 min, i.e. +10 Qwen min)')
for name, f in (('model_v4h', e_m), ('kaggle_labels_b', e_b)):
    for ctx, kw in (('v5', V5), ('v5 pess', V5P)):
        base = f(420, **kw)
        plus10 = f(420, **dict(kw, handoff=4))
        minus10 = f(420, **dict(kw, handoff=24))
        print(f'  {name:16s} {ctx:8s} E {base:6.2f}  +10 Qwen min {plus10 - base:+.3f}  -10 min {minus10 - base:+.3f}'
              f'  => {(plus10 - minus10) / 20:.4f} pts/min (model scale); x0.6 haircut {(plus10 - minus10) / 20 * 0.6:.4f}')

print('\n== (b) optimal T_switch vs Qwen engine speed (R x s); rows = model/context, cols = T')
for name, f in (('model_v4h', e_m), ('kaggle_labels_b', e_b)):
    for ctx, kw in (('v5', V5), ('v5 pess', V5P)):
        for s in (1.0, 1.15, 1.30):
            k2 = dict(kw, R=kw['R'] * s)
            es = {T: f(T, **k2) for T in Ts}
            best = max(es, key=es.get)
            print(f'  {name:16s} {ctx:8s} speed x{s:.2f} ' + ' '.join(f'{T}:{es[T]:.2f}' for T in Ts)
                  + f' | best {best} | d390-420 {es[390] - es[420]:+.2f} d360-420 {es[360] - es[420]:+.2f}')
