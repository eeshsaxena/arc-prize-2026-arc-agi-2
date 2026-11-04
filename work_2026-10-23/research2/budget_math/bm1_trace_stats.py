#!/usr/bin/env python3
"""budget_math step 1: per-trace grid events on the 48 G2c traces (60K cap, eval2, NVARC-failed outputs).

Uses a frozen snapshot of research2/trace_mining/grid_extract.py (grid_extract_snapshot.py) for grid extraction.
Char offsets are mapped to tokens linearly per trace (tokens ~= stage1_tokens * offset / len(stage1_text)).

Outputs bm1_trace_stats.json with, per trace:
  correct_any        the gold grid is written anywhere in the reasoning (before </think>)
  first_correct_tok  token position of the first write of the gold grid
  stable_k2          first candidate grid written a 2nd time (causal filters below): (tok, is_gold)
  stable_k3          same, 3rd write
  last_cand_alt      most-written candidate that differs from the final parsed answer (free attempt_2 source)
Causal candidate filter (no gold information):
  - valid 0-9 grid, >= 2 cells, not equal to any train input/output or the test input
  - shape prior: if every train pair keeps the shape -> must equal test-input shape;
                 elif every train output has one shape -> must equal it; else any shape
  - not a contiguous sub-block of a train grid (analysis fragments)
"""
import json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from grid_extract_snapshot import extract, parse_grid  # noqa: E402

B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
CH = json.load(open(B + 'hybrid/rehearsal/ev2_ch.json'))
SO = json.load(open(B + 'hybrid/rehearsal/ev2_sol.json'))
TR = [json.loads(l) for l in open(B + 'qwen38/g2c_results/g2c_traces.jsonl')]
RP = collections.defaultdict(dict)
for l in open(B + 'qwen38/g2c_results/g2c_replay.jsonl'):
    r = json.loads(l)
    RP[r['key']][r['cap']] = r
RF = {r['key']: r for r in json.load(open(B + 'qwen38/route_feats_eval2.json'))}


def T(g):
    return tuple(map(tuple, g))


def subblocks(g, maxn=200000):
    """set of all contiguous sub-blocks (as tuples) of grid g with >= 2 cells"""
    H, W = len(g), len(g[0])
    out = set()
    for h in range(1, H + 1):
        for w in range(1, W + 1):
            if h * w < 2 or (h == H and w == W):
                continue
            for i in range(H - h + 1):
                for j in range(W - w + 1):
                    out.add(tuple(tuple(g[i + a][j:j + w]) for a in range(h)))
                    if len(out) > maxn:
                        return out
    return out


def shape(g):
    return (len(g), len(g[0]))


stats = []
for r in TR:
    key = r['key']
    tid, ti = key.rsplit('_', 1)
    ti = int(ti)
    task = CH[tid]
    gold = T(SO[tid][ti])
    text = r['stage1_text']
    think = text.split('</think>', 1)[0]
    ntok = r['stage1_tokens']
    c2t = ntok / max(1, len(text))
    known = set()
    frag = set()
    for p in task['train']:
        known.add(T(p['input']))
        known.add(T(p['output']))
        frag |= subblocks(p['input'])
        frag |= subblocks(p['output'])
    tin = T(task['test'][ti]['input'])
    known.add(tin)
    same = all(shape(p['input']) == shape(p['output']) for p in task['train'])
    outshapes = {shape(p['output']) for p in task['train']}
    if same:
        want = shape(tin)
    elif len(outshapes) == 1:
        want = next(iter(outshapes))
    else:
        want = None
    ev = extract(think)
    cnt = collections.Counter()
    first_correct = None
    stable = {2: None, 3: None}
    cand_writes = collections.Counter()
    n_cand = 0
    first_cand = None
    for g, end, src in ev:
        tok = end * c2t
        if g == gold and first_correct is None:
            first_correct = tok
        if g in known or len(g) * len(g[0]) < 2 or g in frag:
            continue
        if want is not None and shape(g) != want:
            continue
        n_cand += 1
        if first_cand is None:
            first_cand = (round(tok), g == gold)
        cnt[g] += 1
        cand_writes[g] += 1
        for k in (2, 3):
            if stable[k] is None and cnt[g] >= k:
                stable[k] = (round(tok), g == gold)
    final = r.get('parsed') and None
    ans_text = text.rsplit('</think>', 1)[-1] if '</think>' in text else ''
    fg = parse_grid(ans_text) if ans_text else None
    fg = T(fg) if fg else None
    # most-written alternative candidate (differs from the final grid when known)
    alt = None
    for g, c in cand_writes.most_common():
        if fg is None or g != fg:
            alt = (c, g == gold)
            break
    stats.append(dict(
        key=key, mode=r['mode'], correct=r['correct'], tokens=ntok + (r.get('stage2_tokens') or 0),
        stage1=ntok, votes=RF[key].get('top_votes') or 0, nv_status=RF[key]['status'],
        want_shape=want is not None, gold_shape=shape(gold),
        n_events=len(ev), n_cand=n_cand, n_distinct_cand=len(cand_writes),
        correct_any=first_correct is not None,
        first_correct_tok=None if first_correct is None else round(first_correct),
        first_cand=first_cand, stable_k2=stable[2], stable_k3=stable[3],
        final_in_text=fg is not None, final_is_gold=(fg == gold) if fg else None, alt=alt,
        replay={str(c): RP[key][c]['correct'] for c in sorted(RP[key])},
        replay_tok={str(c): RP[key][c]['tokens'] for c in sorted(RP[key])}))

json.dump(stats, open(os.path.join(HERE, 'bm1_trace_stats.json'), 'w'), indent=0)

# ------------------------------------------------------------------ summary
n = len(stats)
print(f'traces {n}; solved at 60K {sum(s["correct"] for s in stats)}; tokens {sum(s["tokens"] for s in stats):,}')
nat = [s for s in stats if s['mode'] == 'natural']
frc = [s for s in stats if s['mode'] != 'natural']
print(f'natural {len(nat)} (correct {sum(s["correct"] for s in nat)}), forced {len(frc)} (correct {sum(s["correct"] for s in frc)})')
print('gold written anywhere in the reasoning:', sum(s['correct_any'] for s in stats),
      '| among solved', sum(s['correct_any'] for s in stats if s['correct']),
      '| among UNSOLVED', sum(s['correct_any'] for s in stats if not s['correct']))
for s in stats:
    if s['correct_any'] and not s['correct']:
        print('   gold in trace but final wrong:', s['key'], s['mode'], 'first gold at tok', s['first_correct_tok'], 'of', s['stage1'])
fr = [s['first_correct_tok'] / s['stage1'] for s in stats if s['correct'] and s['first_correct_tok']]
fr.sort()
if fr:
    print('solved traces: first gold write at fraction of stage1 tokens: median %.2f  quartiles %.2f/%.2f  n %d' % (
        fr[len(fr) // 2], fr[len(fr) // 4], fr[3 * len(fr) // 4], len(fr)))
    tok_solved = sum(s['tokens'] for s in stats if s['correct'])
    tok_after = sum(s['tokens'] - s['first_correct_tok'] for s in stats if s['correct'] and s['first_correct_tok'])
    print(f'tokens on solved traces {tok_solved:,} ({100 * tok_solved / sum(s["tokens"] for s in stats):.0f}% of all); '
          f'spent AFTER first gold write {tok_after:,}')
print('distinct candidate grids per trace: median', sorted(s['n_distinct_cand'] for s in stats)[n // 2],
      '| traces with 0 candidates', sum(1 for s in stats if s['n_cand'] == 0))
for k in ('stable_k2', 'stable_k3'):
    st = [s for s in stats if s[k]]
    print(f'{k}: fires on {len(st)}/{n}; gold {sum(s[k][1] for s in st)}; fires on solved {sum(1 for s in st if s["correct"])}, '
          f'on unsolved {sum(1 for s in st if not s["correct"])} (of which gold {sum(1 for s in st if not s["correct"] and s[k][1])})')
print('free attempt_2 = most-written candidate != final: gold in', sum(1 for s in stats if s['alt'] and s['alt'][1] and not s['correct']),
      'unsolved traces;', sum(1 for s in stats if s['alt']), 'traces have an alternative')
