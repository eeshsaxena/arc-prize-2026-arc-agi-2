import json, collections, statistics as st
B='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
g2={json.loads(l)['key']:json.loads(l) for l in open(B+'qwen38/g2_results/g2.jsonl')}
rf={r['key']:r for r in json.load(open(B+'qwen38/route_feats_eval2.json'))}
rep=[json.loads(l) for l in open(B+'qwen38/g2c_results/g2c_replay.jsonl')]
tr={}
for l in open(B+'qwen38/g2c_results/g2c_traces.jsonl'):
    r=json.loads(l); r.pop('stage1_text',None); r.pop('stage2_text',None); tr[r['key']]=r
print('traces',len(tr),'keys sample',list(tr.values())[0].keys())
print('60K full run: correct',sum(r['correct'] for r in tr.values()),'/',len(tr))
modes=collections.Counter(r['mode'] for r in tr.values()); print(modes)
for m in modes:
    s=[r for r in tr.values() if r['mode']==m]; print(m,len(s),'correct',sum(r['correct'] for r in s),'mean stage1 %.0f'%st.mean(r['stage1_tokens'] for r in s))
ing2=[k for k in tr if k in g2]; notg2=[k for k in tr if k not in g2]
print('in G2',len(ing2),'not in G2',len(notg2))
caps=sorted(set(r['cap'] for r in rep))
byc=collections.defaultdict(dict)
for r in rep: byc[r['cap']][r['key']]=r
for c in caps:
    d=byc[c]
    a=[d[k]['correct'] for k in d]; 
    print(f'cap {c}: n {len(d)} solved {sum(a)} ({100*sum(a)/len(d):.0f}%)  | notG2 {sum(d[k]["correct"] for k in d if k in notg2)}/{sum(1 for k in d if k in notg2)}  inG2 {sum(d[k]["correct"] for k in d if k in ing2)}/{sum(1 for k in d if k in ing2)}  kinds {collections.Counter(d[k]["kind"] for k in d)}')
# compare G2 (45K actual run) vs g2c 48K replay for same keys
both=[k for k in ing2 if k in byc[49152]]
print('same keys G2-45K actual solved', sum(g2[k]['correct'] for k in both), 'vs G2c 48K replay', sum(byc[49152][k]['correct'] for k in both), 'vs 60K', sum(tr[k]['correct'] for k in both), 'n', len(both))
# votes tiers in g2c
for v in [0,1,2,3]:
    ks=[k for k in tr if (rf.get(k,{}).get('top_votes') or 0)==v]
    if ks: print('votes',v,'n',len(ks),'60K solved',sum(tr[k]['correct'] for k in ks),'48K replay',sum(byc[49152][k]['correct'] for k in ks if k in byc[49152]))
print('prompt tokens mean g2c %.0f'%st.mean(r['prompt_tokens'] for r in tr.values()))
