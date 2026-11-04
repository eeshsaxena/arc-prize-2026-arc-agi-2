import sys, json
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
print('reproduce T_switch sweep (E at gamma .8 | 1.0 | .6):')
for T in (240,270,300,330,360,390,420,450,480,540):
    print(T, M.run(T_switch=T)['E'], M.run(T_switch=T,gamma=1.0)['E'], M.run(T_switch=T,gamma=0.6)['E'])
# decomposition of 330 -> 420 NVARC gain
for g in (0.6,0.8,1.0):
    tm = M.time_frac_map(g)
    f330=(330-5)/640; f420=(420-5)/640
    win=[o for o in M.OUT if f330 < tm[o['t']] <= f420+1e-9]
    solved=sum(o['w'] for o in win if o['st']=='solved')
    blank=sum(o['w'] for o in win if o['st']=='blank')
    full=sum(o['w']*(1.0 if o['st']=='solved' else (0.06 if o['st']=='blank' else 0)) for o in M.OUT)
    tasks=sorted({o['t'] for o in win if o['st']=='solved'})
    print(f'gamma {g}: window outputs {len(win)}; solved task-weight {solved:.2f} ({tasks}); blank weight {blank:.2f} -> blank contrib {0.06*blank:.2f}; full {full:.2f}; '
          f'nv pts from solved {28.98*solved/full:.2f}, from blank_solve {28.98*0.06*blank/full:.2f}')
