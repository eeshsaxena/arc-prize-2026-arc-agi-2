import json
B='C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
m=[json.loads(l) for l in open(B+'qwen38/g2_results/g2_metrics.jsonl')]
print(len(m), 'samples; keys', list(m[0].keys()))
t0=m[0]['t']
rows=[]
for a,b in zip(m,m[1:]):
    dt=b['t']-a['t']
    if dt<=0: continue
    rate=(b['generation_tokens_total']-a['generation_tokens_total'])/dt
    acc=None
    dd=b['spec_decode_num_draft_tokens_total']-a['spec_decode_num_draft_tokens_total']
    if dd>0: acc=(b['spec_decode_num_accepted_tokens_total']-a['spec_decode_num_accepted_tokens_total'])/dd
    rows.append(((b['t']-t0)/60, rate, b['num_requests_running'], b['kv_cache_usage_perc'], acc))
# windows
import statistics as st
def win(lo,hi):
    r=[x for x in rows if lo<=x[0]<hi]
    if not r: return
    print(f'{lo:4.0f}-{hi:4.0f} min: gen {st.mean(x[1] for x in r):6.1f} tok/s  running {st.mean(x[2] for x in r):5.1f}  kv {st.mean(x[3] for x in r):.2f}  acc {st.mean(x[4] for x in r if x[4] is not None):.2f}')
for lo in range(0,int(rows[-1][0])+10,10): win(lo,lo+10)
full=[x for x in rows if x[2]>=23]
print('full-load windows', len(full), 'mean gen %.1f'%st.mean(x[1] for x in full))
# relation of rate to kv usage at full load
for lo,hi in [(0,.4),(.4,.6),(.6,.75),(.75,.9),(.9,1.01)]:
    r=[x for x in full if lo<=x[3]<hi]
    if r: print(f'kv {lo:.2f}-{hi:.2f}: n {len(r)} gen {st.mean(x[1] for x in r):.0f}')
tot=(m[-1]['generation_tokens_total']-m[0]['generation_tokens_total'])/(m[-1]['t']-m[0]['t'])
print('overall %.1f tok/s over %.1f min'%(tot,(m[-1]['t']-m[0]['t'])/60))
