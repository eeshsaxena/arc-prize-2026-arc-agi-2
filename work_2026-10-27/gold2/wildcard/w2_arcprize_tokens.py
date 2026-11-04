#!/usr/bin/env python3
"""Wildcard miner, step 2 [M from V]: output tokens per ARC-AGI-2 task implied by ARC Prize's verified cost per task,
for Qwen3.8-27B and DeepSeek-V4-Flash-0731, against what our 4x L4 run can supply per task.

Inputs [V]:
- scores and costPerTask: work_2026-10-27/forum2/web/arcprize/evaluations.json (generated 2026-10-21)
- prices, read 2026-10-28 with WebFetch from arcprize.org/results/<model> (pages not saved; quoted here):
    alibaba-qwen3-8-27b:     "$0.425 input and $2.55 output per 1M tokens" (Alibaba Cloud Intl, 2026-09-30 snapshot)
    deepseek-v4-flash-0731:  "$0.13 input / $0.26 output per 1M tokens"
- our supply: pure-Qwen 12 h = 14.1M generated tokens at 340 tok/s (GOLD_TRACK_PLAN_2026-10-24.md 3.1, C4), 16.1M
  at 390 tok/s (EXP-F v2 steady decode); hybrid T420 Qwen budget 5.49M (bm9_queue_tiers_output.txt) for ~252 routed
  outputs of the ~240-task hidden run.
Assumption [U]: input tokens per task = 2 attempts x P, P = 7.5K (G2 mean prompt 7,494, own_results/a1_output.txt);
the sensitivity uses P = 4K and 15K. Cached-input discounts are ignored."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ev = json.load(open(os.path.join(HERE, '../../forum2/web/arcprize/evaluations.json'), encoding='utf-8'))
PRICE = {'alibaba-qwen3-8-27b': (0.425, 2.55), 'deepseek-v4-flash-0731': (0.13, 0.26)}
rows = [e for e in ev if e['datasetId'] == 'v2_Semi_Private' and any(e['modelId'].startswith(k + '-') for k in PRICE)]
print('ARC-AGI-2 semi-private, implied OUTPUT tokens per task (2 attempts):')
print(f'{"model":38s} {"score":>6s} {"$/task":>7s}   out-tok/task at prompt P = 4K / 7.5K / 15K')
for e in sorted(rows, key=lambda e: (e['modelId'].split('-')[0], -e['score'])):
    key = next(k for k in PRICE if e['modelId'].startswith(k + '-'))
    pin, pout = PRICE[key]
    toks = []
    for P in (4000, 7500, 15000):
        rest = e['costPerTask'] - 2 * P * pin / 1e6
        toks.append(max(rest, 0) / pout * 1e6)
    print(f'{e["modelId"]:38s} {100*e["score"]:6.1f} {e["costPerTask"]:7.4f}   ' + ' / '.join(f'{t/1e3:6.1f}K' for t in toks))
print()
for lab, tot in (('pure 12 h @340 tok/s', 14.1e6), ('pure 12 h @390 tok/s', 16.1e6)):
    print(f'our supply, {lab}: {tot/240/1e3:.1f}K tokens per task over 240 tasks')
print(f'our supply, hybrid T420: 5.49M over ~252 routed outputs = {5.49e6/252/1e3:.1f}K per routed output '
      f'(bm9: covers ~50 of ~126 routed outputs per half at the 61,440 cap)')
q_xhigh = (0.4469 - 2 * 7500 * 0.425e-6) / 2.55e-6
print(f'\nQwen3.8-27B xhigh needs {q_xhigh/1e3:.0f}K/task = {q_xhigh/(14.1e6/240):.1f}x .. {q_xhigh/(16.1e6/240):.1f}x our pure-12h supply')
d_low = (0.0206 - 2 * 7500 * 0.13e-6) / 0.26e-6
print(f'DeepSeek-V4-Flash-0731 low needs {d_low/1e3:.0f}K/task = {d_low/(14.1e6/240):.2f}x .. {d_low/(16.1e6/240):.2f}x our supply '
      f'for 46.0 semi-private (vs 22.8 for Qwen-27B low at ~{(0.2380-2*7500*0.425e-6)/2.55e-6/1e3:.0f}K/task)')
