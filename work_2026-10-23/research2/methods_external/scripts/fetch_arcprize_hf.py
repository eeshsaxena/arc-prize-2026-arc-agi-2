"""Download arcprize/arc_agi_v2_public_eval per-attempt results (HF) and save a compact
per-attempt table: model, task, pair, attempt, correct, completion/reasoning/prompt tokens,
answer hash. Read-only public dataset."""
import requests, json, hashlib, sys, os, time
from concurrent.futures import ThreadPoolExecutor
UA={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36'}
BASE='https://huggingface.co/datasets/arcprize/arc_agi_v2_public_eval'
OUT=sys.argv[1]
S=requests.Session(); S.headers.update(UA)
tree=S.get('https://huggingface.co/api/datasets/arcprize/arc_agi_v2_public_eval/tree/main',timeout=60).json()
models=[d['path'] for d in tree if d['type']=='directory']
skip=('gpt-3-5','gpt-4','claude-3-haiku','gpt-4o')
models=[m for m in models if not m.startswith(skip)]
PRI=['kimi-k2.5','deepseek-v3.2','glm-5','minimax-m2.5','qwen3.5-4b','qwen3-235b-a22b-instruct-2507',
 'gpt-5-2-2025-12-11-thinking-low','gpt-5-2-2025-12-11-thinking-medium','gpt-5-2-2025-12-11-thinking-high','gpt-5-2-2025-12-11-thinking-xhigh',
 'gpt-5-4-mini-low','gpt-5-4-mini-medium','gpt-5-4-mini-high','gpt-5-4-mini-xhigh','gpt-5-4-nano-low','gpt-5-4-nano-medium','gpt-5-4-nano-high','gpt-5-4-nano-xhigh',
 'gemini-3-flash-preview-thinking-minimal','gemini-3-flash-preview-thinking-low','gemini-3-flash-preview-thinking-medium','gemini-3-flash-preview-thinking-high',
 'claude-sonnet-4-5-20250929-thinking-1k','claude-sonnet-4-5-20250929-thinking-8k','claude-sonnet-4-5-20250929-thinking-16k','claude-sonnet-4-5-20250929-thinking-32k']
models=[m for m in PRI if m in models]+[m for m in models if m not in PRI]
def files_of(m):
    items=S.get(f'https://huggingface.co/api/datasets/arcprize/arc_agi_v2_public_eval/tree/main/{m}',params={'recursive':'true'},timeout=60).json()
    return [d['path'] for d in items if d['type']=='file' and d['path'].endswith('.json') and '.checkpoints' not in d['path']]
def get(p):
    for k in range(8):
        try:
            r=S.get(f'{BASE}/resolve/main/{p}',timeout=120)
            if r.status_code==200: return p,r.json()
            if r.status_code==429: time.sleep(int(r.headers.get('retry-after') or 30)+5*k); continue
            if r.status_code==404: return p,None
        except Exception as e: time.sleep(5)
    return p,None
def h(a):
    return hashlib.md5(json.dumps(a).encode()).hexdigest()[:12] if a is not None else None
os.makedirs(OUT,exist_ok=True)
for m in models:
    fn=os.path.join(OUT,m+'.jsonl')
    if os.path.exists(fn): continue
    fs=files_of(m)
    if not fs: print(m,'no files'); continue
    rows=[]
    with ThreadPoolExecutor(4) as ex:
        for p,x in ex.map(get,fs):
            if x is None: print('fail',p); continue
            task=os.path.basename(p)[:-5]
            for pi,pair in enumerate(x):
                if not isinstance(pair,dict): continue
                for an in ('attempt_1','attempt_2'):
                    a=pair.get(an)
                    if not a: rows.append(dict(model=m,task=task,pair=pi,att=an,missing=True)); continue
                    md=a.get('metadata') or {}
                    u=md.get('usage') or {}
                    cd=u.get('completion_tokens_details') or {}
                    rows.append(dict(model=m,task=task,pair=pi,att=an,correct=a.get('correct'),
                        ctok=u.get('completion_tokens'),rtok=cd.get('reasoning_tokens'),ptok=u.get('prompt_tokens'),
                        ans=h(a.get('answer')),shape=(len(a['answer']),len(a['answer'][0])) if isinstance(a.get('answer'),list) and a['answer'] and isinstance(a['answer'][0],list) else None,
                        cost=(md.get('cost') or {}).get('total_cost'),maxtok=(md.get('kwargs') or {}).get('max_tokens'),
                        kwargs=md.get('kwargs')))
    nfail=sum(1 for _ in [])
    if not rows: print(m,'ALL FAILED'); time.sleep(60); continue
    with open(fn,'w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    print(m,len(fs),'files',len(rows),'rows',flush=True)
