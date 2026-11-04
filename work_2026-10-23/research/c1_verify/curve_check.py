import json
c=json.load(open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results/eval2_cheapfirst_curve.json'))
tot=sum(r[3] for r in c); print('tasks',len(c),'task-score',round(tot,2),'outputs',sum(r[2] for r in c))
for f in (0.3,0.4,0.45,0.5,0.508,0.55,0.6,0.648,0.7):
    k=sum(r[3] for r in c if r[1]<=f+1e-9)
    print(f, round(k,2), f'{100*k/tot:.1f}%')
print('solved tasks by cum work frac:')
for r in c:
    if r[3]>0: print(f'  {r[0]} {r[1]:.3f} n{r[2]} sc{r[3]:.2f}')
