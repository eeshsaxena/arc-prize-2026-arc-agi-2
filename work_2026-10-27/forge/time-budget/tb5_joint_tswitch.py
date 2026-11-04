"""time-budget lens, part 5: joint T_switch curve with (a) NVARC public points measured directly from the Kaggle
per-task times + kgmon labels (tb4, anchored to the stock NVARC mean 28.98) and (b) Qwen solves from the tb3
discrete-time sim on the REALISTIC v7 queue routed at that T (reach map from the same Kaggle times; labels = Kaggle
kgmon top-2, blank-solved not routed, blank-unsolved v=0), Qwen starting at T + 8.5 min.
Engines: v7 (x1.0), v7.2-like (prefix caching), and a +25 % engine. Points: 0.31 per solve (repo, bm10), haircut 0.6
for the low end (v7 realised 34.72 vs model 38.9). NVARC part is not haircut (anchored to the LB)."""
import random, sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/time-budget')
import tb3_qwen_phase_sim as S
import tb4_nvarc_marginal as N4      # runs its bootstrap on import (prints); reuse its helpers
import model_kaggle_labels as K

OUTKG = K.build_out(99, 0)
Ts = (360, 390, 420, 450, 480)
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 40

# NVARC public points at T (tb4 machinery, 1500 bootstrap draws)
random.seed(9)
nv = {T: 0.0 for T in Ts}
for it in range(1500):
    ev = N4.completions([random.choice(N4.keys) for _ in range(240)])
    for T in Ts:
        nv[T] += N4.pts_at(ev, T) / 1500
sc = 28.98 / (sum(N4.SOLV[k] for k in N4.keys) * 100 / 120)
nv = {T: v * sc for T, v in nv.items()}

ENG = [('v7', dict()), ('v7 + PC', dict(pc=True)),
       ('v7.2 + EOR retune (PC, sweep 6, admit 10, f1.0)', dict(pc=True, sweep_m=6, admit_m=10, factor=1.0)),
       ('engine x1.25 + PC + EOR', dict(pc=True, sweep_m=6, admit_m=10, factor=1.0, speed=1.25))]
print('\nNVARC public pts (anchored): ' + ' '.join(f'{T}:{nv[T]:.2f}' for T in Ts))
for name, kw in ENG:
    q = {}
    for T in Ts:
        rt = S.routed_at(T, OUTKG)
        rs = [S.run(s, realq=True, tsw=T, routed=rt, **kw) for s in range(NR)]
        q[T] = sum(r['solves'] for r in rs) / NR
    line = []
    for hc in (1.0, 0.6):
        E = {T: nv[T] + 0.31 * hc * q[T] for T in Ts}
        best = max(E, key=E.get)
        line.append(f'haircut {hc}: ' + ' '.join(f'{T}:{E[T]:.2f}' for T in Ts) + f' best {best}')
    print(f'{name:50s} Qwen solves ' + ' '.join(f'{T}:{q[T]:.1f}' for T in Ts))
    for l in line:
        print('    ' + l)
