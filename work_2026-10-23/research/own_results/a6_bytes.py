import json
B='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
sol=json.load(open(B+'hybrid/rehearsal/ev2_sol.json'))
ch=json.load(open(B+'hybrid/rehearsal/ev2_ch.json'))
nv=json.load(open(B+'hybrid/rehearsal/nvarc_submission.json'))
bs=[len(json.dumps(g)) for t in sol for g in sol[t]]
print('eval2 outputs',len(bs),'sum sol bytes',sum(bs),'mean',sum(bs)/len(bs))
# test input bytes (proxy when output size unknown)
bi=[len(json.dumps(x['input'])) for t in ch for x in ch[t]['test']]
print('mean test-input bytes',sum(bi)/len(bi))
# V100 eval2 nvarc submission: real vs placeholder
real=sum(1 for t in nv for e in nv[t] for a in ('attempt_1','attempt_2') if e[a]!=[[0]])
print('V100 nvarc_submission bytes',len(json.dumps(nv)),'real attempts',real,'of',2*sum(len(v) for v in nv.values()))
full2=sum(2*b for b in bs); print('all-real (2 grids/output, solution-size) bytes eval2 ~',full2, ' x2 for 240 tasks ~', 2*full2)
# per-task overhead: '"xxxxxxxx": [' + '{"attempt_1": ' + ', "attempt_2": ' + '}'
ovh=len(json.dumps({t:[{"attempt_1":[[0]],"attempt_2":[[0]]} for _ in sol[t]] for t in sol}))
print('all-placeholder eval2 bytes',ovh)
# cheap-first cut: bytes of outputs of reached tasks by work fraction
def ntok(g): return len(g)*(len(g[0])+1) if len(g) else 0
def ew(task):
    tt=sum(ntok(p['input'])+ntok(p['output']) for p in task['train'])
    r=sorted(ntok(p['output'])/max(1,ntok(p['input'])) for p in task['train']); ratio=r[len(r)//2]
    te=sum(ntok(t['input'])*(1+ratio) for t in task['test'])
    return tt*16+te*8*len(task['test'])
order=sorted(ch,key=lambda k:ew(ch[k])); W=sum(ew(ch[k]) for k in order); c=0; cum={}
for k in order: c+=ew(ch[k]); cum[k]=c/W
tot=sum(bs)
for f in (0.3,0.4,0.45,0.5,0.6,0.7,1.0):
    b=sum(len(json.dumps(g)) for t in sol if cum[t]<=f+1e-9 for g in sol[t])
    n=sum(len(sol[t]) for t in sol if cum[t]<=f+1e-9)
    print(f'f={f}: reached outputs {n}, share of solution bytes {b/tot:.2f}')
