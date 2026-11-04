"""How many Qwen-routed outputs (NVARC top votes < 3) share a task with another routed output?
A per-task prompt (all routed test inputs in one request, as madarshbb/Duck do) would pay one trace per task.
eval2 (40.8% multi-test tasks) vs hidden (7.1% multi-test per adam99 [U]; 240 tasks / 259 outputs per russcore's
input contract [V code]); G2c/holdout same-task pairs show how correlated the two outputs' outcomes are."""
import json, collections
R = r'C:/Users/eeshs/Downloads/arc-prize-2026/'
feats = json.load(open(R + 'work_2026-10-07/qwen38/route_feats_eval2.json'))
routed = [f['key'] for f in feats if (f.get('top_votes') or 0) < 3]
by_task = collections.Counter(k.rsplit('_', 1)[0] for k in routed)
shared = sum(c for c in by_task.values() if c >= 2)
saved = sum(c - 1 for c in by_task.values() if c >= 2)
print(f'eval2: routed outputs {len(routed)}, in tasks with >=2 routed: {shared}; traces saved by per-task prompting: '
      f'{saved} ({saved/len(routed):.0%} of routed traces)')
# hidden scaling: extra outputs per task = 19/240; assume same routing share
ch = json.load(open(R + 'work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json'))
n_out = sum(len(t['test']) for t in ch.values())
print(f'eval2 outputs/task {n_out/len(ch):.3f}; hidden 259/240 = {259/240:.3f}')
extra_e = n_out - len(ch); extra_h = 259 - 240
print(f'scale saved traces by extra outputs: hidden ~ {saved * extra_h / extra_e:.1f} traces of ~{len(routed)*259/n_out:.0f} routed '
      f'({saved*extra_h/extra_e/(len(routed)*259/n_out):.1%})')
# outcome correlation for same-task pairs among traces
P = R + 'work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(R + 'work_2026-10-07/qwen38/g2_results/g2.jsonl', encoding='utf-8')]
res = collections.defaultdict(dict)
for r in rows:
    res[r['key'].rsplit('_', 1)[0]][r['key']] = r['correct']
pairs = [(v) for v in res.values() if len(v) >= 2]
both = sum(1 for v in pairs if all(v.values())); none = sum(1 for v in pairs if not any(v.values()))
print(f'same-task output groups with >=2 traces: {len(pairs)}; all solved {both}, none solved {none}, mixed {len(pairs)-both-none}')
