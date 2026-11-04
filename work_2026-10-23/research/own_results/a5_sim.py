"""Eval2-as-hidden-proxy simulation of the v4h hybrid (NVARC cheap-first cut + Qwen on low-vote/no-candidate).
Expected-value model, per-task scoring on 120 tasks (= one public-LB half)."""
import json, sys
B='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
ch=json.load(open(B+'hybrid/rehearsal/ev2_ch.json'))
stt=json.load(open(B+'qwen38/nvarc_eval2_peroutput.json'))
rf={r['key']:r for r in json.load(open(B+'qwen38/route_feats_eval2.json'))}
def ntok(g): return len(g)*(len(g[0])+1) if len(g) else 0
def ew(task):
    tt=sum(ntok(p['input'])+ntok(p['output']) for p in task['train'])
    r=sorted(ntok(p['output'])/max(1,ntok(p['input'])) for p in task['train']); ratio=r[len(r)//2]
    te=sum(ntok(t['input'])*(1+ratio) for t in task['test'])
    return tt*16+te*8*len(task['test'])
order=sorted(ch, key=lambda k: ew(ch[k])); W=sum(ew(ch[k]) for k in order)
cumf={}; c=0
for k in order: c+=ew(ch[k]); cumf[k]=c/W
# prompt length proxy for Qwen (JSON chars/3.0 ~ tokens); only used for ordering
def plen(t,i):
    s=sum(ntok(p['input'])+ntok(p['output']) for p in ch[t]['train'])+ntok(ch[t]['test'][i]['input'])
    return s*2.6
outs=[]
for t in ch:
    n=len(ch[t]['test'])
    for i in range(n):
        k=f'{t}_{i}'; r=rf[k]
        outs.append(dict(k=k,t=t,w=1.0/n,st=stt[k],v=r.get('top_votes') or 0,a1=r.get('a1_ok',False),pl=plen(t,i),cf=cumf[t]))
NV_FULL=sum(o['w'] for o in outs if o['st']=='solved')
def sim(f=0.5, N_half=75, p0=0.33, p1=0.18, p_unreached=0.18, route_votes=4, disp=True, verbose=False):
    nv=0.0; q=[]
    for o in outs:
        reached=o['cf']<=f+1e-9
        if reached:
            if o['st']=='solved': nv+=o['w']
            v=o['v']
        else:
            v=0
        if v<route_votes:
            if v==0: p=p1 if reached else p_unreached
            else: p=p0
            q.append(((1 if v==0 else 0), v, o['pl'], o, reached, p))
    q.sort(key=lambda x:(x[0],x[1],x[2]))
    gain=0.0; n_t0=sum(1 for x in q if x[0]==0)
    for j,(tier,v,pl,o,reached,p) in enumerate(q):
        frac=min(1.0,max(0.0,N_half-j))
        if frac<=0: break
        solved_nv = reached and o['st']=='solved'
        if not solved_nv: gain+=frac*o['w']*p
        elif disp and not o['a1']:  # NVARC right only via attempt_2: Qwen replaces it unless Qwen is also right
            gain-=frac*o['w']*(1-p)
    return dict(f=f,N_half=N_half,queue=len(q),tier0=n_t0,nvarc_pts=100*nv/120,nv_kept=nv/NV_FULL,qwen_pts=100*gain/120)
if __name__=='__main__':
    print('NVARC full (V100 eval2) %.2f pts'%(100*NV_FULL/120))
    for f in (0.40,0.45,0.50):
        for N in (50,60,67,75,80,90):
            print(sim(f=f,N_half=N))
