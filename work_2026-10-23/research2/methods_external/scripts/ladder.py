"""NOTE: gemini-3-flash completion_tokens appear to exclude reasoning (~1.3K/attempt) -> token comparisons for it are invalid.
Budget ladders on arcprize ARC-AGI-2 public eval: for each model family, compare at matched tokens
(a) 1 sample at a higher budget (pass@1 at level L+1) vs (b) 2 samples at the lower budget (pass@2 at level L),
restricted to outputs present in both levels. Also short-1@2: run 2 samples, keep the one that finishes first
(cost = 2*min(len1,len2)), vs 1 sample (cost len1)."""
import json, os, sys, hashlib, collections
D=sys.argv[1]
SOL=json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/kaggle/combined/arc-agi_evaluation2_solutions.json'))
H=lambda a: hashlib.md5(json.dumps(a).encode()).hexdigest()[:12]
SH={(t,i):H(g) for t,v in SOL.items() for i,g in enumerate(v)}
def load(m):
    fn=os.path.join(D,m+'.jsonl')
    if not os.path.exists(fn) or os.path.getsize(fn)==0: return None
    by=collections.defaultdict(dict)
    for l in open(fn):
        r=json.loads(l)
        if r.get('missing') or r.get('ctok') is None: continue
        k=(r['task'],r['pair']); r['correct']=(r['ans']==SH.get(k)); by[k][r['att']]=r
    return {k:v for k,v in by.items() if len(v)==2}
FAM={
 'opus-4.5':['claude-opus-4-5-20251101-thinking-1k','claude-opus-4-5-20251101-thinking-8k','claude-opus-4-5-20251101-thinking-16k','claude-opus-4-5-20251101-thinking-32k','claude-opus-4-5-20251101-thinking-64k'],
 'opus-4.6':['claude-opus-4-6-thinking-120K-low','claude-opus-4-6-thinking-120K-high'],
 'gpt-5.2':['gpt-5-2-2025-12-11-thinking-low','gpt-5-2-2025-12-11-thinking-medium','gpt-5-2-2025-12-11-thinking-high','gpt-5-2-2025-12-11-thinking-xhigh'],
 'gpt-5.4-mini':['gpt-5-4-mini-low','gpt-5-4-mini-medium','gpt-5-4-mini-high','gpt-5-4-mini-xhigh'],
 'gpt-5.4-nano':['gpt-5-4-nano-low','gpt-5-4-nano-medium','gpt-5-4-nano-high','gpt-5-4-nano-xhigh'],
 'gemini-3-flash':['gemini-3-flash-preview-thinking-minimal','gemini-3-flash-preview-thinking-low','gemini-3-flash-preview-thinking-medium','gemini-3-flash-preview-thinking-high'],
 'gpt-5.4':['gpt-5-4-low','gpt-5-4-medium','gpt-5-4-high'],
 'sonnet-4.5':['claude-sonnet-4-5-20250929-thinking-1k','claude-sonnet-4-5-20250929-thinking-8k','claude-sonnet-4-5-20250929-thinking-16k','claude-sonnet-4-5-20250929-thinking-32k'],
 'haiku-4.5':['claude-haiku-4-5-20251001-thinking-1k','claude-haiku-4-5-20251001-thinking-8k','claude-haiku-4-5-20251001-thinking-16k','claude-haiku-4-5-20251001-thinking-32k'],
 'gpt-5.1':['gpt-5-1-2025-11-13-thinking-low','gpt-5-1-2025-11-13-thinking-medium','gpt-5-1-2025-11-13-thinking-high'],
}
for fam,ms in FAM.items():
    data=[(m,load(m)) for m in ms]; data=[(m,d) for m,d in data if d]
    if len(data)<1: continue
    print('==',fam)
    for m,d in data:
        n=len(d); p1=sum(v['attempt_1']['correct'] for v in d.values())/n
        p2=sum(v['attempt_1']['correct'] or v['attempt_2']['correct'] for v in d.values())/n
        t=sum(v['attempt_1']['ctok'] for v in d.values())/n
        # short-1@2
        s12=sum((v['attempt_1'] if v['attempt_1']['ctok']<=v['attempt_2']['ctok'] else v['attempt_2'])['correct'] for v in d.values())/n
        ts=sum(2*min(v['attempt_1']['ctok'],v['attempt_2']['ctok']) for v in d.values())/n
        print(f"  {m:45s} n={n:3d} pass@1={p1:.3f} @{t:6.0f}tok  pass@2={p2:.3f} @{2*t:6.0f}tok  short1@2={s12:.3f} @{ts:6.0f}tok | solves/Mtok: 1x {p1/t*1e6:5.1f} 2x {p2/(2*t)*1e6:5.1f} s1@2 {s12/ts*1e6:5.1f}")
    for (ma,da),(mb,db) in zip(data,data[1:]):
        ks=[k for k in da if k in db]; n=len(ks)
        if n<20: continue
        p2a=sum(da[k]['attempt_1']['correct'] or da[k]['attempt_2']['correct'] for k in ks)/n
        ta=sum(da[k]['attempt_1']['ctok']+da[k]['attempt_2']['ctok'] for k in ks)/n
        p1b=sum(db[k]['attempt_1']['correct'] for k in ks)/n
        p1bb=sum((db[k]['attempt_1']['correct']+db[k]['attempt_2']['correct'])/2 for k in ks)/n
        tb=sum((db[k]['attempt_1']['ctok']+db[k]['attempt_2']['ctok'])/2 for k in ks)/n
        print(f"    2x {ma.split('-')[-1]:>8s}: {p2a:.3f} @{ta:6.0f}  vs  1x {mb.split('-')[-1]:>8s}: {p1bb:.3f} @{tb:6.0f}   (n={n})")
