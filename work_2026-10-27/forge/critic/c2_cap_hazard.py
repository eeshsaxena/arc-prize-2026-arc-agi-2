"""Completeness critic c2: is the 61,440 think cap past the efficient point? Natural-finish hazard by 8K bin on the
104 full-text traces (MEAS-1 holdout 56 + G2c 48, both at cap 61,440), and a constant-hazard extrapolation to 69,632 /
73,728 (censored: 63 traces hit the cap). Tokens = stage-1 only; commits ignored (cq_replay: commits >16K before a
natural close are 0/12 right, so late forced commits add little)."""
import json
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
L = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
L += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
edges = list(range(0, 61441, 8192)) + [61440]
edges = sorted(set(edges))
print(f'n {len(L)}  natural {sum(x["mode"]=="natural" for x in L)}  natural-correct {sum(x["mode"]=="natural" and x["correct"] for x in L)}  forced-correct {sum(x["mode"]!="natural" and x["correct"] for x in L)}')
print(' bin(K)        alive  nat-finish  nat-correct  hazard_fin  hazard_corr  tokens(M)  marg solves/1M')
for a, b in zip(edges, edges[1:]):
    alive = [x for x in L if x['stage1_tokens'] > a or (x['mode'] != 'natural' and x['stage1_tokens'] >= a)]
    fin = [x for x in alive if x['mode'] == 'natural' and a < x['stage1_tokens'] <= b]
    cor = [x for x in fin if x['correct']]
    tok = sum(min(x['stage1_tokens'], b) - a for x in alive if x['stage1_tokens'] > a)
    print(f' {a/1024:5.0f}-{b/1024:<5.0f}  {len(alive):6d}  {len(fin):10d}  {len(cor):11d}  {len(fin)/max(len(alive),1):10.3f}  {len(cor)/max(len(alive),1):11.3f}  {tok/1e6:9.3f}  {len(cor)/max(tok,1)*1e6:8.2f}')
alive_cap = [x for x in L if x['mode'] != 'natural']
# hazard of a correct natural finish per 1K tokens over the last 16K (45,056-61,440)
a = 45056
al = [x for x in L if x['stage1_tokens'] > a]
cor = [x for x in al if x['mode'] == 'natural' and x['correct'] and x['stage1_tokens'] > a]
tok = sum(min(x['stage1_tokens'], 61440) - a for x in al)
h = len(cor) / tok  # correct natural finishes per token-alive
print(f'last 16K: alive {len(al)}, correct natural finishes {len(cor)}, alive-tokens {tok/1e6:.3f}M -> {h*1e6:.2f} solves per 1M alive-tokens')
for ext in (8192, 12288):
    extra_tok = len(alive_cap) * ext
    for decay in (1.0, 0.6, 0.3):
        s = h * decay * extra_tok
        print(f'  extend cap by {ext}: +{extra_tok/1e6:.2f}M stage-1 tokens on {len(alive_cap)} capped traces; hazard x{decay}: +{s:.2f} solves of 104 '
              f'(= {s/extra_tok*1e6:.2f}/1M marginal vs 61K-cap average {sum(x["correct"] for x in L)/sum(x["stage1_tokens"] for x in L)*1e6:.2f}/1M incl. commits)')
