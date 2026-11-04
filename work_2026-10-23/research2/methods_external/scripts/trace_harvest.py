"""Offline analysis of our G2c Qwen3.8 traces (48 eval2 outputs NVARC failed, 60K cap):
(a) does the correct test grid already appear inside the reasoning (in-trace candidates)?
(b) where does it first appear (fraction of trace) -> early-exit headroom;
(c) 'Wait'/'But'/'Actually' frequency; grid-echo share of tokens (chars proxy)."""
import json, re, sys, collections
TR=sys.argv[1]; SOL=sys.argv[2]
sols=json.load(open(SOL))
rs=[json.loads(l) for l in open(TR,encoding='utf-8')]
LABEL=re.compile(r'^\s*(?:row|r|line|Row|R)?\s*\d{1,2}\s*[:\)\]=\-]\s*')
def rows_from_line(line):
    s=line.strip()
    if not s: return None
    s2=LABEL.sub('',s) if re.match(r'^\s*(?:row|r|line|Row|R)\s*\d',s) or re.match(r'^\s*\d{1,2}\s*:',s) else s
    s2=s2.strip().rstrip(',')
    if not re.fullmatch(r'[\[\]\d,\s]+',s2): return None
    # one-line JSON grid
    if s2.count('[')>=2 and s2.startswith('[['):
        try:
            g=json.loads(s2)
            if isinstance(g,list) and all(isinstance(r,list) for r in g): return ('grid',g)
        except Exception: pass
    digs=re.findall(r'\d+',s2)
    if not digs or any(len(d)>1 for d in digs):
        # compact row like 0012300
        if re.fullmatch(r'\d{2,30}',s2.replace(' ','')) and ',' not in s2 and ' ' not in s2.strip():
            return ('row',[int(c) for c in s2.strip()])
        return None
    return ('row',[int(d) for d in digs])
def grids_in(text):
    out=[]  # (pos, grid)
    pos=0; cur=[]; curpos=None
    for line in text.split('\n'):
        r=rows_from_line(line)
        if r and r[0]=='grid':
            if cur: out.append((curpos,cur)); cur=[]
            out.append((pos,r[1]))
        elif r and r[0]=='row':
            if cur and len(r[1])!=len(cur[0]):
                out.append((curpos,cur)); cur=[]
            if not cur: curpos=pos
            cur.append(r[1])
        else:
            if cur: out.append((curpos,cur)); cur=[]
        pos+=len(line)+1
    if cur: out.append((curpos,cur))
    return out
def contains(block,sol):
    h,w=len(sol),len(sol[0])
    if not block or len(block[0])!=w: return False
    for i in range(len(block)-h+1):
        if block[i:i+h]==sol: return True
    return False
res=[]
for r in rs:
    tid,ti=r['key'].rsplit('_',1); sol=sols[tid][int(ti)]
    text=r['stage1_text']
    think=text.split('</think>')[0]
    L=len(think)
    gs=grids_in(think)
    exact=[p for p,g in gs if g==sol]
    cont=[p for p,g in gs if contains(g,sol)]
    shaped=[g for p,g in gs if len(g)==len(sol) and len(g[0])==len(sol[0])]
    # distinct shaped candidates, last & most frequent
    cnt=collections.Counter(json.dumps(g) for g in shaped)
    last=shaped[-1] if shaped else None
    mf=json.loads(cnt.most_common(1)[0][0]) if cnt else None
    waits=len(re.findall(r'\bWait\b',think)); buts=len(re.findall(r'\bBut\b',think)); acts=len(re.findall(r'\bActually\b',think))
    gridchars=sum(len(json.dumps(g)) for p,g in gs)
    res.append(dict(key=r['key'],mode=r['mode'],correct=r['correct'],tok=r['stage1_tokens'],L=L,
        first_exact=(exact[0]/L if exact else None),first_cont=(cont[0]/L if cont else None),
        n_exact=len(exact),n_shaped=len(shaped),n_distinct=len(cnt),last_ok=(last==sol),mf_ok=(mf==sol),
        waits=waits,buts=buts,acts=acts,waits_per_10k=round(waits/max(1,r['stage1_tokens'])*1e4,1),gridfrac=round(gridchars/max(1,L),3)))
for x in res: print(json.dumps(x))
def s(f,sub): return sum(1 for x in sub if f(x))
nat=[x for x in res if x['mode']=='natural']; frc=[x for x in res if x['mode']!='natural']
print('N',len(res),'natural',len(nat),'correct',s(lambda x:x['correct'],nat),'| forced',len(frc),'correct',s(lambda x:x['correct'],frc))
for name,sub in [('natural',nat),('forced',frc)]:
    print(name,'correct-grid exact in thinking:',s(lambda x:x['first_exact'] is not None,sub),'contained:',s(lambda x:x['first_cont'] is not None,sub),
          '| among WRONG final:',s(lambda x:(not x['correct']) and x['first_cont'] is not None,sub),'/',s(lambda x:not x['correct'],sub),
          '| last-shaped ok:',s(lambda x:x['last_ok'],sub),'most-freq ok:',s(lambda x:x['mf_ok'],sub))
fr=[x['first_cont'] for x in nat if x['correct'] and x['first_cont'] is not None]
print('natural-correct: first appearance of correct grid as fraction of thinking chars:',sorted(round(f,2) for f in fr))
toks=[(x['tok'],x['first_cont']) for x in nat if x['correct'] and x['first_cont'] is not None]
print('tokens saved if stop at first appearance (chars-proportional):',round(sum(t*(1-f) for t,f in toks)),'of',sum(t for t,f in toks))
import statistics as st
print('Wait per 10k tok: natural',st.median([x['waits_per_10k'] for x in nat]),'forced',st.median([x['waits_per_10k'] for x in frc]))
print('grid-char fraction of thinking: median',st.median([x['gridfrac'] for x in res]))
