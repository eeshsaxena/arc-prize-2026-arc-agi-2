"""[M] Back out Qwen3.8-27B output tokens per ARC attempt from ARC Prize costPerTask [V evaluations.json, re-fetched
2026-10-28, Last-Modified 2026-10-21 19:26 GMT] at the stated $0.425/M input, $2.55/M output (results page, V).
Assumptions: 2 attempts per test input (pass@2); 167/120 = 1.39 test inputs per task (ARC-AGI-2 public eval, V
data-arc-agi-2/data/evaluation, applied to semi-private too); ~7.2K input tokens per attempt (our mean prompt; input is
~2% of cost, so this barely matters)."""
import json
P = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/miner_facts/web/arcprize_evaluations.json'
ev = json.load(open(P, encoding='utf-8'))
att = 2 * 167 / 120
for e in sorted(ev, key=lambda e: (e['modelId'], e['datasetId'])):
    if e['modelId'].startswith('alibaba-qwen3-8-27b') and e['datasetId'].startswith('v2'):
        inp = att * 7181 * 0.425e-6
        out_tok = (e['costPerTask'] - inp) / 2.55e-6
        print('%-28s %-16s score %5.1f%%  $%.3f/task -> %6.0fK output tok/task, %5.1fK per attempt; %.2f%% score per 1K tokens/attempt' % (
            e['modelId'], e['datasetId'], 100 * e['score'], e['costPerTask'], out_tok / 1e3, out_tok / att / 1e3, 100 * e['score'] / (out_tok / att / 1e3)))
