"""Per-model analysis of arcprize ARC-AGI-2 public-eval per-attempt data (2 independent samples per test output).
Outputs: n outputs, pass@1 (attempt_1), pass@2, mean completion tokens/attempt, solves per 1M tokens for 1 vs 2 samples,
agreement signal (both attempts same answer -> P(correct)), shorter-vs-longer attempt accuracy, accuracy by length tercile."""
import json, sys, os, glob, statistics as st, collections
import hashlib
D=sys.argv[1]
SOL=json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/kaggle/combined/arc-agi_evaluation2_solutions.json'))
def H(a): return hashlib.md5(json.dumps(a).encode()).hexdigest()[:12]
SH={(t,i):H(g) for t,v in SOL.items() for i,g in enumerate(v)}
models=sys.argv[2:] or [os.path.basename(f)[:-6] for f in sorted(glob.glob(os.path.join(D,'*.jsonl')))]
hdr=f"{'model':44s} {'nOut':>4s} {'p@1':>5s} {'p@2':>5s} {'gain2':>5s} {'tok/att':>7s} {'s/M 1x':>6s} {'s/M 2x':>6s} | {'agree':>5s} {'Pc|agr':>6s} {'Pc|dis':>6s} | {'shortOK':>7s} {'longOK':>6s} | {'T1':>4s} {'T2':>4s} {'T3':>4s} | {'capHit':>6s}"
print(hdr)
for m in models:
    fn=os.path.join(D,m+'.jsonl')
    if not os.path.exists(fn) or os.path.getsize(fn)==0: continue
    rows=[json.loads(l) for l in open(fn)]
    by=collections.defaultdict(dict)
    for r in rows:
        if r.get('missing'): continue
        k=(r['task'],r['pair'])
        if k in SH: r['correct']=(r['ans']==SH[k])
        by[(r['task'],r['pair'])][r['att']]=r
    outs=[v for v in by.values() if 'attempt_1' in v and 'attempt_2' in v]
    if len(outs)<20: continue
    n=len(outs)
    c1=sum(bool(v['attempt_1']['correct']) for v in outs)
    c2=sum(bool(v['attempt_1']['correct']) or bool(v['attempt_2']['correct']) for v in outs)
    toks=[a['ctok'] or 0 for v in outs for a in (v['attempt_1'],v['attempt_2'])]
    mt=st.mean(toks)
    # tokens: per output 1 attempt vs 2 attempts
    s1=c1/(n*mt)*1e6; s2=c2/(2*n*mt)*1e6
    agree=[v for v in outs if v['attempt_1']['ans'] and v['attempt_1']['ans']==v['attempt_2']['ans']]
    dis=[v for v in outs if v not in agree]
    pa=sum(bool(v['attempt_1']['correct']) for v in agree)/max(1,len(agree))
    pd=sum(bool(v['attempt_1']['correct']) or bool(v['attempt_2']['correct']) for v in dis)/max(1,len(dis))
    # shorter vs longer attempt (only where exactly one is correct or both evaluated)
    sh=lo=0; nn=0
    for v in outs:
        a,b=v['attempt_1'],v['attempt_2']
        if a['ctok'] is None or b['ctok'] is None or a['ctok']==b['ctok']: continue
        s_,l_=(a,b) if a['ctok']<b['ctok'] else (b,a)
        nn+=1; sh+=bool(s_['correct']); lo+=bool(l_['correct'])
    # accuracy by global length tercile (per attempt)
    atts=[a for v in outs for a in (v['attempt_1'],v['attempt_2']) if a['ctok'] is not None]
    q=sorted(a['ctok'] for a in atts); t1,t2=q[len(q)//3],q[2*len(q)//3]
    T=[[a for a in atts if a['ctok']<=t1],[a for a in atts if t1<a['ctok']<=t2],[a for a in atts if a['ctok']>t2]]
    accT=[sum(bool(a['correct']) for a in t)/max(1,len(t)) for t in T]
    mx=max(q); caphit=sum(1 for a in atts if a['ctok']>=0.97*mx)/len(atts)
    print(f"{m:44s} {n:4d} {c1/n:5.3f} {c2/n:5.3f} {c2/max(1,c1):5.2f} {mt:7.0f} {s1:6.2f} {s2:6.2f} | {len(agree)/n:5.2f} {pa:6.3f} {pd:6.3f} | {sh/max(1,nn):7.3f} {lo/max(1,nn):6.3f} | {accT[0]:4.2f} {accT[1]:4.2f} {accT[2]:4.2f} | {caphit:6.3f}")
