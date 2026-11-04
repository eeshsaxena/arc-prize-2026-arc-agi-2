import json, collections
B='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
ch=json.load(open(B+'hybrid/rehearsal/ev2_ch.json'))
st=json.load(open(B+'qwen38/nvarc_eval2_peroutput.json'))
rf={r['key']:r for r in json.load(open(B+'qwen38/route_feats_eval2.json'))}
def ntok(g): return len(g)*(len(g[0])+1) if len(g) else 0
def ew(task):
    tt=sum(ntok(p['input'])+ntok(p['output']) for p in task['train'])
    r=sorted(ntok(p['output'])/max(1,ntok(p['input'])) for p in task['train']); ratio=r[len(r)//2]
    te=sum(ntok(t['input'])*(1+ratio) for t in task['test'])
    return tt*16+te*8*len(task['test'])
order=sorted(ch, key=lambda k: ew(ch[k]))
W=sum(ew(ch[k]) for k in order)
cum=0; rows=[]
for k in order:
    cum+=ew(ch[k]); n=len(ch[k]['test'])
    sc=sum(st.get(f'{k}_{i}')=='solved' for i in range(n))/n
    rows.append((k,cum/W,n,sc,[st.get(f'{k}_{i}') for i in range(n)]))
tot_sc=sum(r[3] for r in rows); tot_out=sum(r[2] for r in rows)
print('eval2 V100 NVARC task-score %.2f/120 = %.1f%%, outputs solved %d/172'%(tot_sc,100*tot_sc/120,sum(s=='solved' for s in st.values())))
for f in [0.3,0.4,0.45,0.5,0.55,0.6,0.7,0.8,0.9,1.0]:
    done=[r for r in rows if r[1]<=f+1e-9]
    print(f'work frac {f:.2f}: tasks {len(done):3d}/120  outputs {sum(r[2] for r in done):3d}/{tot_out}  task-score kept {sum(r[3] for r in done):5.2f}/{tot_sc:.2f} ({100*sum(r[3] for r in done)/tot_sc:.0f}%)  blanks among done {sum(x=="blank" for r in done for x in r[4])}')
# fraction of work in multi-output tasks etc
# outputs per task dist
print('outputs/task', collections.Counter(len(t['test']) for t in ch.values()))
json.dump([[r[0],r[1],r[2],r[3]] for r in rows], open('eval2_cheapfirst_curve.json','w'))
