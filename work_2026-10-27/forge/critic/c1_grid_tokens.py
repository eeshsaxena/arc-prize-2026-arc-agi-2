"""Completeness critic c1: how many Qwen tokens (prompt + thinking) are spent on JSON grid rows, and what a compact
or spaced grid format would save. Pure token accounting (no accuracy claim)."""
import json, re, statistics as st
from tokenizers import Tokenizer
tok = Tokenizer.from_file(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/qwen38_tokenizer/tokenizer.json')
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
n = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
J = re.compile(r'\[\s*\d(?:\s*,\s*\d)+\s*\]')
tot_think = tot_json = tot_json_compact = tot_json_spaced = 0
fr = []
for r in rows:
    t = r['stage1_text'].split('</think>')[0]
    tt = r['stage1_tokens']
    ms = J.findall(t)
    js = sum(n(m) for m in ms)
    cells = [re.findall(r'\d', m) for m in ms]
    comp = sum(n(''.join(c)) for c in cells)
    spc = sum(n(' '.join(c)) for c in cells)
    tot_think += tt; tot_json += js; tot_json_compact += comp; tot_json_spaced += spc
    fr.append(js / max(tt, 1))
print(f'traces {len(rows)}  thinking tokens {tot_think}  in JSON-row spans {tot_json} ({tot_json/tot_think:.1%})')
print(f'  per-trace JSON share median {st.median(fr):.1%}  p90 {sorted(fr)[int(.9*len(fr))]:.1%}')
print(f'  same rows as compact digits: {tot_json_compact} tokens -> saves {(tot_json-tot_json_compact)/tot_think:.1%} of thinking')
print(f'  same rows as spaced digits:  {tot_json_spaced} tokens -> saves {(tot_json-tot_json_spaced)/tot_think:.1%} of thinking')
# prompt side: rebuild prompts from eval2 tasks in JSON vs compact vs spaced
ch = json.load(open(P + 'quant/kit/arc-agi_evaluation2_challenges.json'))
def jg(g): return '[' + ',\n'.join(json.dumps(r) for r in g) + ']'
def cg(g): return '\n'.join(''.join(map(str, r)) for r in g)
def sg(g): return '\n'.join(' '.join(map(str, r)) for r in g)
def body(task, ti, f):
    s = []
    for p in task['train']:
        s.append(f"--Example-- \n\n INPUT: \n\n{f(p['input'])}\n\nOUTPUT: \n\n{f(p['output'])}\n")
    s.append(f(task['test'][ti]['input']))
    return '\n'.join(s)
keys = [r['key'] for r in rows]
pj = pc = ps = 0
for k in keys:
    tid, ti = k.rsplit('_', 1); task = ch[tid]
    pj += n(body(task, int(ti), jg)); pc += n(body(task, int(ti), cg)); ps += n(body(task, int(ti), sg))
m = len(keys)
print(f'prompt grid tokens per output (these {m} keys): json {pj/m:.0f}  compact {pc/m:.0f}  spaced {ps/m:.0f}')
# decode step model from forge/engine-layout/el1_output.txt: step = 70.8 ms + 11.91 ms/GB KV/GPU; KV/GPU 7.7 GB at 39K ctx, C24
gb_per_k = 7.7 / 39.0
for ctx in (39, 47):
    base = 70.8 + 11.91 * gb_per_k * ctx
    for name, save in (('compact', (pj - pc) / m / 1000), ('spaced', (pj - ps) / m / 1000)):
        new = 70.8 + 11.91 * gb_per_k * (ctx - save)
        print(f'  mean ctx {ctx}K, prompt as {name}: ctx -{save:.1f}K -> decode step {base:.1f} -> {new:.1f} ms = +{base/new-1:.1%} tok/s')
