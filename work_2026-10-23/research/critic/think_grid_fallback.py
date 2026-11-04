"""Free attempt_2 lever check: for each G2c (60K) trace, list the distinct valid grids written inside the
thinking (before </think>) and test whether one of them is correct when the final answer is wrong.
Also measures how often the LAST thinking grid != final answer (what would fill an empty attempt_2)."""
import json, re, sys
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/hybrid')
from qwen_phase import GRID_RE, valid_grid, parse_grid
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
sol = json.load(open(B + 'work_2026-10-07/hybrid/rehearsal/ev2_sol.json'))
T = [json.loads(l) for l in open(B + 'work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl')]
rf = {r['key']: r for r in json.load(open(B + 'work_2026-10-07/qwen38/route_feats_eval2.json'))}

def grids(text):
    out = []
    for m in GRID_RE.finditer(text):
        try:
            g = json.loads(m.group(0))
        except Exception:
            continue
        if valid_grid(g):
            out.append(g)
    return out

def shape_ok(g, ref):
    return len(g) == len(ref) and len(g[0]) == len(ref[0])

stats = dict(n=0, final_ok=0, final_wrong=0, last_think_ok_when_wrong=0, any_think_ok_when_wrong=0,
             last_shape_ok_when_wrong=0, no_final=0, last_think_ok_when_nofinal=0)
rows = []
for t in T:
    k = t['key']; tid, i = k.rsplit('_', 1); g_true = sol[tid][int(i)]
    txt = t['stage1_text']
    think = txt.split('</think>', 1)[0]
    tg = grids(think)
    # distinct, keep order of last appearance
    seen, dist = set(), []
    for g in reversed(tg):
        h = json.dumps(g)
        if h not in seen:
            seen.add(h); dist.append(g)
    final_ok = bool(t['correct'])
    stats['n'] += 1
    votes = (rf.get(k) or {}).get('top_votes') or 0
    if final_ok:
        stats['final_ok'] += 1
        continue
    stats['final_wrong'] += 1
    # what the final answer was is not stored for forced commits; approximate "different from final"
    # by: the last distinct thinking grid that is not equal to the parsed final (unknown -> use last two)
    last = dist[0] if dist else None
    second = dist[1] if len(dist) > 1 else None
    any_ok = any(g == g_true for g in dist)
    rows.append((k, t['mode'], votes, len(dist), last == g_true, second == g_true, any_ok))
    if last is not None and last == g_true:
        stats['last_think_ok_when_wrong'] += 1
    if any_ok:
        stats['any_think_ok_when_wrong'] += 1
    if last is not None and shape_ok(last, g_true):
        stats['last_shape_ok_when_wrong'] += 1
print(stats)
print('key mode votes n_distinct_think_grids last_ok second_ok any_ok')
for r in rows:
    if r[4] or r[5] or r[6]:
        print(r)
print('wrong outputs with >=1 thinking grid:', sum(1 for r in rows if r[3] > 0), 'of', len(rows))
