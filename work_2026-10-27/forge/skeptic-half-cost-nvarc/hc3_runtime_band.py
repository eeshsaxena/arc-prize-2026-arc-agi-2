"""skeptic-half-cost-nvarc, step 3: does the LB runtime board support 'half-cost NVARC (~6 h) scores in the same
band as stock (10-12 h)'? huikang history_arc2.json: per team per date [best public score, runtime minutes of the
team's latest scored submission]. A team whose (score, runtime) pair never changes over its history made one
scored submission -> score and runtime belong to the same run. Compare score distributions by runtime band
within the NVARC score region (20-36)."""
import json, statistics as st, sys
sys.stdout.reconfigure(encoding='utf-8')
d = json.load(open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/top_band_forum/raw/huikang/history_arc2.json', encoding='utf-8'))
H = d['history']
single = []
for tid, h in H.items():
    pairs = {(v[0], v[1]) for v in h.values() if v and v[1] is not None}
    if len(pairs) == 1:
        s, rt = next(iter(pairs))
        try:
            single.append((float(s), float(rt)))
        except Exception:
            pass
print(f'teams {len(H)}; single-(score,runtime) teams {len(single)}')
bands = [(0, 240), (240, 330), (330, 420), (420, 540), (540, 600), (600, 690), (690, 760)]
for lo, hi in bands:
    xs = [s for s, rt in single if lo <= rt < hi and 20 <= s <= 36]
    allx = [s for s, rt in single if lo <= rt < hi]
    if allx:
        print(f'  runtime {lo:3d}-{hi:3d} min: n_all {len(allx):3d}; in 20-36 band n {len(xs):3d}'
              + (f' mean {st.mean(xs):.2f} sd {st.pstdev(xs):.2f} median {st.median(xs):.2f} max {max(xs):.2f}' if xs else ''))
# also: any score 35.97 / 33.89 entries and their runtimes
for tid, h in H.items():
    for dt, v in h.items():
        if v and v[0] in ('35.97', '33.89'):
            print('  ', tid, dt, v); break

# the two runtime-board pairs luxluxshan cites: are they single-run pairs?
for tid in ('16600664', '15486728'):
    h = H[tid]
    pairs = [(dt, v[0], v[1]) for dt, v in sorted(h.items()) if v]
    sc = sorted({p[1] for p in pairs}); rts = sorted({p[2] for p in pairs})
    print(f'  team {tid}: {len(pairs)} days, distinct best scores {sc[:8]}{"..." if len(sc) > 8 else ""}, distinct latest-run runtimes {rts[:12]}{"..." if len(rts) > 12 else ""}')
    first = [p for p in pairs if p[1] in ('35.97', '33.89')][:3]
    print('    first days at that score:', first)
