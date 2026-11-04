#!/usr/bin/env python3
"""Wildcard miner, step 3 [V data, M arithmetic]: attempt-2 policy, route-all and free second attempts, on eval2.

Data [V]:
- paths below: qwen38/route_feats_eval2.json (NVARC per-output: status, a1_ok, a2_only, top_votes, n_grids)
- qwen38/g2_results/g2.jsonl (98 Qwen outputs at 45K, the 10-07 G2 run) joined to route_feats by key
- work_2026-10-23/research2/trace_mining/per_trace.jsonl (G2c 48 traces at 61,440: was the gold grid ever written in
  the reasoning before a wrong final answer?)"""
import json, os, collections
R = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
rf = {r['key']: r for r in json.load(open(R + '/work_2026-10-07/qwen38/route_feats_eval2.json'))}
g2 = {r['key']: r for r in map(json.loads, open(R + '/work_2026-10-07/qwen38/g2_results/g2.jsonl'))}
pt = [json.loads(l) for l in open(R + '/work_2026-10-23/research2/trace_mining/per_trace.jsonl')]

print(f'eval2 outputs {len(rf)}; NVARC status', dict(collections.Counter(r["status"] for r in rf.values())))
b = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, a1_ok, a2_only, failed/blank
for r in rf.values():
    v = r['top_votes']; k = '0 (blank)' if r['status'] == 'blank' else ('1-2' if v < 3 else ('3-5' if v < 6 else '6+'))
    x = b[k]; x[0] += 1; x[1] += bool(r.get('a1_ok')); x[2] += bool(r.get('a2_only')); x[3] += r['status'] != 'solved'
print('\nNVARC by top votes: n | attempt_1 right | attempt_2-only right | not solved')
for k in ('0 (blank)', '1-2', '3-5', '6+'):
    n, a1, a2, f = b[k]; print(f'  votes {k:9s} n {n:3d} | a1 {a1:3d} | a2-only {a2:2d} ({100*a2/max(n,1):4.1f}%) | unsolved {f:3d}')

# route-all: the >=3-vote outputs that NVARC fails, and how G2 Qwen did on them (natural finishes only can displace a2)
hi = [k for k, r in rf.items() if r['top_votes'] >= 3 and r['status'] != 'solved']
q = [g2[k] for k in hi if k in g2]
print(f'\nroute-all: NVARC-unsolved outputs with >=3 votes (not routed by v7): {len(hi)}; in G2 {len(q)}; '
      f'Qwen correct {sum(x["correct"] for x in q)} (natural {sum(x["correct"] and x["mode"]=="natural" for x in q)}); '
      f'mean tokens {sum(x["stage1_tokens"]+x["stage2_tokens"] for x in q)/max(len(q),1)/1e3:.1f}K')
print('  context: at T420 the Qwen budget covers ~50 of ~126 routed outputs per half (bm9), so adding outputs only '
      'lengthens a queue that is already ~2.5x the budget')

# free attempt_2 from the trace: blank outputs have an empty attempt_2
c = collections.Counter()
for r in pt:
    blank = r['votes'] == 0
    c[('blank' if blank else 'cand', 'right' if r['final_correct'] else 'wrong',
       'gold-in-reasoning' if (r.get('gold_writes_reason') or 0) > 0 else 'no')] += 1
print('\nG2c traces (48): (NVARC, final, gold grid written in reasoning) -> n')
for k, v in sorted(c.items()):
    print('  ', k, v)
w_blank = sum(v for k, v in c.items() if k[0] == 'blank' and k[1] == 'wrong')
w_blank_gold = sum(v for k, v in c.items() if k == ('blank', 'wrong', 'gold-in-reasoning'))
print(f'  free trace-grid attempt_2 on blank outputs: {w_blank_gold}/{w_blank} wrong blank traces had the gold grid '
      f'anywhere in the reasoning -> ceiling 0 solves on G2c')
