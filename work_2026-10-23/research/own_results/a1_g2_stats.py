import json, collections, statistics as st
B='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
g2=[json.loads(l) for l in open(B+'qwen38/g2_results/g2.jsonl')]
rf={r['key']:r for r in json.load(open(B+'qwen38/route_feats_eval2.json'))}
print('G2 n',len(g2),'correct',sum(r['correct'] for r in g2))
tok=[r['stage1_tokens']+r.get('stage2_tokens',0) for r in g2]
print('mean completion tokens per output %.0f median %.0f'%(st.mean(tok),st.median(tok)))
print('mean prompt tokens %.0f'%st.mean(r['prompt_tokens'] for r in g2))
print('mean seconds %.0f'%st.mean(r['seconds'] for r in g2))
for m in ['natural','forced','continued']:
    s=[r for r in g2 if r['mode']==m]
    if s: print(m,len(s),'correct',sum(r['correct'] for r in s),'mean tok %.0f'%st.mean(r['stage1_tokens']+r.get('stage2_tokens',0) for r in s))
print('parsed',sum(r['parsed'] for r in g2))
# by votes tier
tiers=collections.defaultdict(list)
for r in g2:
    v=rf.get(r['key'],{}).get('top_votes',None)
    tiers[v].append(r['correct'])
for v in sorted(tiers, key=lambda x:(x is None,x)): print('votes',v,'n',len(tiers[v]),'solved',sum(tiers[v]))
# think caps used
print('think_cap distribution', collections.Counter(r['think_cap'] for r in g2).most_common(5))
# status of g2 targets
print('status', collections.Counter(rf.get(r['key'],{}).get('status') for r in g2))
# tokens total and solves per M
print('total tokens %.2fM solves/M %.2f'%(sum(tok)/1e6, sum(r['correct'] for r in g2)/(sum(tok)/1e6)))
# natural-finish token distribution
nat=[r['stage1_tokens'] for r in g2 if r['mode']=='natural']
print('natural tokens quantiles', sorted(nat)[::3])
