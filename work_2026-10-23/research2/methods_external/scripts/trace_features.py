"""Offline features of our 48 G2c Qwen3.8 traces (60K cap, eval2 outputs NVARC failed):
(1) share of thinking chars in lines with >=2 coordinate/row/col/grid-row refs (manual cell bookkeeping a REPL would do);
(2) AUC of simple text features at partial lengths (16K/24K/32K) for predicting eventual correctness among unfinished traces;
(3) repetition-loop check on the last 20% of each trace (zlib ratio, dup lines);
(4) token accounting natural vs forced."""
import json,re,sys,zlib,statistics as st
rs=[json.loads(l) for l in open(sys.argv[1],encoding='utf-8')]
pat=re.compile(r'\(\d+\s*,\s*\d+\)|\brow\s*\d+|\br\d+c\d+|\bc\d+\s*=|\bcol(?:umn)?s?\s*\d+|\[\d+(?:\s*,\s*\d+){3,}\]')
sh={'natural':[], 'forced':[]}
for r in rs:
    th=r['stage1_text'].split('</think>')[0]; c=sum(len(l)+1 for l in th.split('\n') if len(pat.findall(l))>=2)
    sh['natural' if r['mode']=='natural' else 'forced'].append(c/len(th))
for k,v in sh.items(): print(f'(1) coord-bookkeeping share {k}: n={len(v)} median {st.median(v):.2f} mean {st.mean(v):.2f} range {min(v):.2f}-{max(v):.2f}')
a=sh['natural']+sh['forced']; print(f'(1) all: median {st.median(a):.2f} mean {st.mean(a):.2f}')
def auc(p,n): return sum((x>y)+0.5*(x==y) for x in p for y in n)/(len(p)*len(n))
for T in (16000,24000,32000):
    F=[]
    for r in rs:
        th=r['stage1_text'].split('</think>')[0]; tok=r['stage1_tokens']
        if r['mode']=='natural' and tok<=T: continue
        pre=th[:int(T*len(th)/max(1,min(tok,r['cap'])))]; n=len(pre)+1
        F.append(dict(y=r['correct'],hedge=len(re.findall(r'\b(Wait|But|Actually|Hmm|However|Alternatively|maybe|Maybe)\b',pre))/n,
            coord=sum(len(l) for l in pre.split('\n') if len(pat.findall(l))>=2)/n,
            confident=len(re.findall(r'(?i)\b(consistent|matches|works|confirmed|verified|great|good)\b',pre))/n,
            output=len(re.findall(r'(?i)\b(final|output) (grid|answer)\b',pre))/n,prompt=r['prompt_tokens']))
    P=[f for f in F if f['y']]; N=[f for f in F if not f['y']]
    print(f'(2) T={T}: unfinished {len(F)}, eventually correct {len(P)}; AUC(higher=>correct): '+', '.join(f"{k} {auc([f[k] for f in P],[f[k] for f in N]):.2f}" for k in ['hedge','coord','confident','output','prompt']))
loops=0
for r in rs:
    th=r['stage1_text'].split('</think>')[0]; b=th[-len(th)//5:].encode(); a=th[:len(th)//5].encode()
    if len(zlib.compress(b))/len(b) < 0.8*len(zlib.compress(a))/len(a): loops+=1
print(f'(3) traces whose last 20% compresses >20% better than first 20% (loop-like): {loops}/{len(rs)}')
nat=[r for r in rs if r['mode']=='natural']; frc=[r for r in rs if r['mode']!='natural']
tn=sum(r['stage1_tokens'] for r in nat); tf=sum(r['stage1_tokens'] for r in frc)
print(f'(4) natural {len(nat)} traces {tn/1e6:.2f}M tok -> {sum(r["correct"] for r in nat)} solves ({sum(r["correct"] for r in nat)/tn*1e6:.1f}/M); forced {len(frc)} traces {tf/1e6:.2f}M tok -> {sum(r["correct"] for r in frc)} solves ({sum(r["correct"] for r in frc)/tf*1e6:.1f}/M); forced share of tokens {tf/(tn+tf):.2f}')
