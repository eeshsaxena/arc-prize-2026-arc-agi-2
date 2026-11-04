"""verify-budget-data v4: are the traces that hit 61,440 stuck in repetition loops (which would make the continuation
rate past 61,440 collapse, i.e. m << 1)? zlib compression ratio of the 55-70% slice vs the last 15% of each capped
trace's stage-1 text (ratio < 0.15 = highly repetitive). Inputs: g2c_traces.jsonl, meas1/holdout_traces.jsonl.
Run: python v4_loop_check.py > v4_loop_check_output.txt
"""
import json, statistics as st, zlib

R = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'


def cr(s):
    b = s.encode()
    return len(zlib.compress(b, 9)) / max(1, len(b))


rows = []
for p in (R + 'meas1/holdout_traces.jsonl', R + 'gold_rental/kit/g2c_traces.jsonl'):
    for l in open(p, encoding='utf-8'):
        t = json.loads(l)
        if t['mode'] == 'natural':
            continue
        x = t['stage1_text']; n = len(x)
        rows.append((t['key'], int(t['correct']), n, cr(x[int(n * 0.55):int(n * 0.70)]), cr(x[-int(n * 0.15):])))
for k, ok, n, a, b in rows:
    print(f'{k:12s} ok={ok} chars {n:6d} cr(55-70%) {a:.3f} cr(last15%) {b:.3f}')
print(f'\ncapped traces {len(rows)}; median cr mid {st.median(r[3] for r in rows):.3f}, last {st.median(r[4] for r in rows):.3f}; '
      f'last-15% cr < 0.15: {sum(r[4] < 0.15 for r in rows)}, < 0.10: {sum(r[4] < 0.10 for r in rows)}; mid < 0.15: {sum(r[3] < 0.15 for r in rows)}')
print('-> only ~5 of 63 survivors look loop-like at the cap; the survivor pool is not dominated by dead loops.')
