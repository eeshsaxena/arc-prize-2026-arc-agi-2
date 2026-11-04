"""Are cap-hit (forced) traces degenerate loops? Fraction of non-grid prose lines that are verbatim repeats of
an earlier line in the same trace (len >= 40 chars), and longest run of consecutive repeated prose lines,
natural vs forced, G2c + MEAS-1 holdout (T=0.6, xhigh, 61,440 cap)."""
import json, re, statistics
P = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
rows = [json.loads(l) for l in open(P + 'meas1/holdout_traces.jsonl', encoding='utf-8')]
rows += [json.loads(l) for l in open(P + 'gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
gridish = re.compile(r'^[\s\[\],\d|:.\-=>()RrowColumn]*$')
def stats(text):
    t = text.split('</think>')[0]
    lines = [l.strip() for l in t.split('\n')]
    prose = [l for l in lines if len(l) >= 40 and not gridish.match(l) and sum(c.isdigit() for c in l) < 0.5 * len(l)]
    seen, rep, run, best = set(), 0, 0, 0
    for l in prose:
        if l in seen:
            rep += 1; run += 1; best = max(best, run)
        else:
            run = 0
        seen.add(l)
    # tail: last 20% of prose lines
    tail = prose[int(0.8 * len(prose)):]
    seen2 = set(prose[:int(0.8 * len(prose))]); rt = sum(1 for l in tail if l in seen2)
    return len(prose), rep / max(1, len(prose)), best, rt / max(1, len(tail))
out = {}
for r in rows:
    n, fr, best, tailfr = stats(r['stage1_text'])
    out.setdefault(r['mode'], []).append((fr, best, tailfr, r['correct']))
for m, v in out.items():
    print(f"{m:8s} n={len(v):3d} repeated-prose-line share median {statistics.median(x[0] for x in v):.3f} "
          f"p90 {sorted(x[0] for x in v)[int(.9*len(v))]:.3f}; longest repeat run median {statistics.median(x[1] for x in v)} "
          f"max {max(x[1] for x in v)}; tail-20% lines seen earlier median {statistics.median(x[2] for x in v):.3f}; "
          f"traces with run>=10: {sum(1 for x in v if x[1]>=10)}")
