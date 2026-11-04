import sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
for g in (0.4, 0.5, 0.67):
    E = {T: M.run(T_switch=T, gamma=g) for T in (240, 300, 330, 360, 420, 480, 540)}
    print(f'gamma {g}: nv_keep330 {E[330]["nv_keep"]}', ' '.join(f'{T}:{E[T]["E"]:.2f}' for T in E))
