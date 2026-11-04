import sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
def row(name, **kw):
    E = {T: M.run(T_switch=T, **kw) for T in (240, 300, 330, 360, 420, 480)}
    print(f'{name:38s} nv_keep330 {E[330]["nv_keep"]:.3f} E: ' + ' '.join(f'{T}:{E[T]["E"]:.2f}' for T in E) +
          f' | d420 {E[420]["E"]-E[330]["E"]:+.2f} d240 {E[240]["E"]-E[330]["E"]:+.2f}')
row('base')
row('gamma 1.2', gamma=1.2)
row('gamma 1.4', gamma=1.4)
row('blank_solve 0.20', blank_solve=0.20)
row('nv_full_min 600 (tracker upper bound)', nv_full_min=600)
row('nv_full_min 700 (slow infra)', nv_full_min=700)
row('nv_full_min 450 (faster NVARC)', nv_full_min=450)
row('alpha 0.66 (calibrate E330 to 31.5)', alpha=0.66)
row('R 300', R=300)
row('rates .25/.14', p0=0.25, p1=0.14, p_unr=0.14)
row('Qwen optimistic rates .40/.25', p0=0.40, p1=0.25, p_unr=0.25)
row('alpha 1.3 + gamma 1.2', alpha=1.3, gamma=1.2)
row('p_unr .25 (unreached easier)', p_unr=0.25)
