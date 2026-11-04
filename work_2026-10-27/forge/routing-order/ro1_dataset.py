#!/usr/bin/env python3
"""routing-order lens, step 1: one per-output table for all 172 eval2 outputs with
deployable routing features + every Qwen outcome we have.

Features (all computable at runtime from the task JSON + NVARC dumps):
  votes (NVARC top-grid votes), n_grids, kg_top, kg_margin, nv_status (proxy label only), w = 1/n_test,
  prompt tokens (Qwen3.8 tokenizer on v7 build_text, +52 template), expected output cells / shape-rule kind
  (v7 expected_shape), n_train, test-input cells.
Outcomes:
  q61 = G2c (48) + MEAS-1 holdout (56): correct, stage1, stage2 (G2c measured; holdout forced = G2c forced mean),
        mode; plus replay outcomes at 32,768 / 45,056 (holdout) and 24K..55K (G2c).
  q45 = G2 (98) at 45,056: correct, stage1, stage2, mode.
Writes ro1_table.json."""
import importlib.util, json, os, statistics
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('qp', R + 'work_2026-10-27/v7_snapshot/qwen_phase.py')
QP = importlib.util.module_from_spec(spec); spec.loader.exec_module(QP)
from tokenizers import Tokenizer
TOK = Tokenizer.from_file(R + 'work_2026-10-23/qwen38_tokenizer/tokenizer.json')

CH = json.load(open(R + 'work_2026-10-07/hybrid/rehearsal/ev2_ch.json'))
RF = {r['key']: r for r in json.load(open(R + 'work_2026-10-07/qwen38/route_feats_eval2.json'))}
L = lambda p: [json.loads(l) for l in open(p)]
G2 = {r['key']: r for r in L(R + 'work_2026-10-07/qwen38/g2_results/g2.jsonl')}
G2C = {r['key']: r for r in L(R + 'work_2026-10-27/gold_rental/kit/g2c_traces.jsonl')}
G2C_B = json.load(open(R + 'work_2026-10-27/gold_rental/kit/g2c_baseline_per_output.json'))['outputs']
HO = {r['key']: r for r in L(R + 'work_2026-10-27/meas1/holdout_traces.jsonl')}
REP = {}
for p in (R + 'work_2026-10-07/qwen38/g2c_results/g2c_replay.jsonl', R + 'work_2026-10-27/meas1/holdout_replay.jsonl'):
    for r in L(p):
        REP.setdefault(r['key'], {})[r['cap']] = dict(correct=bool(r['correct']), tokens=r['tokens'], kind=r['kind'])

forced_s2 = [v['stage2'] for v in G2C_B.values() if v['mode'] == 'forced']
S2_FORCED = statistics.mean(forced_s2)
print(f'G2c forced stage2 mean {S2_FORCED:.0f} (n {len(forced_s2)}); used for holdout forced outputs')

rows = []
for tid, t in CH.items():
    n = len(t['test'])
    for i in range(n):
        k = f'{tid}_{i}'
        rf = RF[k]
        exp, kind = QP.expected_shape(t, i)
        tin = t['test'][i]['input']
        cells = exp[0] * exp[1] if exp else None
        if cells is None:   # bm8 fallback: median output/input area ratio
            r = sorted(len(p['output']) * len(p['output'][0]) / (len(p['input']) * len(p['input'][0])) for p in t['train'])
            cells = len(tin) * len(tin[0]) * r[len(r) // 2]
        ptok = len(TOK.encode(QP.build_text(t, i)).ids) + 52
        row = dict(key=k, task=tid, w=1.0 / n, n_test=n, n_train=len(t['train']), votes=rf.get('top_votes') or 0,
                   n_grids=rf.get('n_grids', 0), kg_top=rf.get('kg_top'), kg_margin=rf.get('kg_margin'),
                   nv=rf['status'], a1_ok=bool(rf.get('a1_ok')), a2_only=bool(rf.get('a2_only')),
                   ptok=ptok, cells=round(cells, 1), shape_kind=kind, in_cells=len(tin) * len(tin[0]),
                   max_train_out=max(len(p['output']) * len(p['output'][0]) for p in t['train']))
        src = G2C.get(k) or HO.get(k)
        if src:
            s2 = 0
            if src['mode'] != 'natural':
                s2 = G2C_B[k]['stage2'] if k in G2C_B else S2_FORCED
            row['q61'] = dict(src='g2c' if k in G2C else 'ho', correct=bool(src['correct']), s1=src['stage1_tokens'],
                              s2=s2, mode=src['mode'], prompt_rec=src['prompt_tokens'], rep=REP.get(k, {}))
        if k in G2:
            g = G2[k]
            row['q45'] = dict(correct=bool(g['correct']), s1=g['stage1_tokens'], s2=g.get('stage2_tokens') or 0,
                              mode=g['mode'], prompt_rec=g['prompt_tokens'], cap=g.get('think_cap'))
        rows.append(row)

d = [r['ptok'] - r['q61']['prompt_rec'] for r in rows if 'q61' in r]
d2 = [r['ptok'] - r['q45']['prompt_rec'] for r in rows if 'q45' in r]
print(f'prompt tokens: ours - recorded: q61 median {statistics.median(d)} min {min(d)} max {max(d)}; '
      f'q45 median {statistics.median(d2)} min {min(d2)} max {max(d2)}')
print('outputs', len(rows), 'with q61', sum('q61' in r for r in rows), 'with q45', sum('q45' in r for r in rows),
      'with any', sum(('q61' in r) or ('q45' in r) for r in rows))
json.dump(rows, open(os.path.join(HERE, 'ro1_table.json'), 'w'), indent=0)
