"""verify lens: lever 'sweep-margin-with-prefix-cache' (cut --sweep-margin 720 -> 300 s once v7.2 prefix caching works).
Part A: re-run the time-budget lens's discrete-event sim of v7's Qwen phase (forge/time-budget/tb3_qwen_phase_sim.py,
        unchanged) with the lever's exact setting: PC on, admit margin 20 (admit_until follows sweep_at), cap factor 0.85,
        sweep margin 12 vs 8/6/5/4, plus the risk case 'commits cached but the sweep re-prefill is not'.
Part B: the lever's guard (median of the last 10 forced-commit wall times < 60 s => margin 300 s). With a WORKING cache
        a forced commit still decodes its answer at the per-sequence rate; compute the expected wall time from the
        measured stage-2 token counts of forced traces (G2c + MEAS-1 holdout) and the measured C24 decode rates.
Run: python sm1_sweep_margin_verify.py [N]   (light CPU, ~2-4 min)"""
import json, os, statistics as st, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/time-budget')
import tb3_qwen_phase_sim as T

N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
VAR = [('PC sweep 12 (v7.2 as built)', dict(realq=True, pc=True, sweep_m=12)),
       ('PC sweep 8', dict(realq=True, pc=True, sweep_m=8)),
       ('PC sweep 6', dict(realq=True, pc=True, sweep_m=6)),
       ('PC sweep 5 (lever)', dict(realq=True, pc=True, sweep_m=5)),
       ('PC sweep 4', dict(realq=True, pc=True, sweep_m=4)),
       ('PC sweep 5, sweep NOT cached (guard false-positive)', dict(realq=True, pc=True, sweep_m=5, pc_sweep=False)),
       ('PC sweep 5, tail 6000 uncached tokens', dict(realq=True, pc=True, sweep_m=5, pc_tail=6000)),
       ('PC sweep 12, tail 6000 uncached tokens', dict(realq=True, pc=True, sweep_m=12, pc_tail=6000))]
print(f'Part A: tb3 sim, REALQ queue, runs per variant {N} (common random numbers); solves = both halves, eval2-trace scale')
res = {}
for speed in (1.0, 1.25):
    print(f'\n== engine speed x{speed}')
    base = None
    for name, kw in VAR:
        rs = [T.run(s, speed=speed, **kw) for s in range(N)]
        if base is None:
            base = rs
        d = [a['solves'] - b['solves'] for a, b in zip(rs, base)]
        dt = [a['dec_M'] - b['dec_M'] for a, b in zip(rs, base)]
        m = {k: st.mean(r[k] for r in rs) for k in rs[0]}
        sem = st.pstdev(d) / len(d) ** 0.5
        res[(speed, name)] = (st.mean(d), sem, st.mean(dt), m)
        print(f'{name:52s} solves {m["solves"]:6.2f} d {st.mean(d):+.2f} +- {sem:.2f}  decode {m["dec_M"]:.2f}M '
              f'(d {st.mean(dt):+.3f}M = {st.mean(dt) / st.mean(r["dec_M"] for r in base):+.1%})  swept {m["swept"]:4.1f} '
              f'lost {m["lost"]:4.1f} admitted {m["admitted"]:5.1f} end {m["t_end"]:.1f}')

print('\n-- conversion to public-LB points (lever = sweep 5 vs sweep 12, both PC)')
for speed in (1.0, 1.25):
    d, sem, dtok, m = res[(speed, 'PC sweep 5 (lever)')]
    base_tok = res[(speed, 'PC sweep 12 (v7.2 as built)')][3]['dec_M']
    per_half = d / 2
    a = per_half * 0.31                         # bm / ENDGAME_ADDENDUM_R2 3.1: 0.31 pts per hidden solve
    b = per_half * 0.8                          # task brief's upper bound per solve
    c = (dtok / base_tok) / 0.10 * 0.28         # el7: +10% Qwen tokens -> +0.28 pts (range 0.20-0.38)
    print(f'x{speed}: d solves/run {d:+.2f} +- {sem:.2f} -> per half {per_half:+.2f}; x0.31 = {a:+.3f} pts, x0.8 = {b:+.3f}; '
          f'tokens {dtok / base_tok:+.1%} -> el7 {c:+.3f} pts (range {c / 0.28 * 0.20:+.3f}..{c / 0.28 * 0.38:+.3f})')

# ---------------------------------------------------------------- Part B: guard calibration
print('\nPart B: forced-commit wall time with a WORKING prefix cache (answer decode dominates)')
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/'
s2 = []
for p in (B + 'gold_rental/kit/g2c_traces.jsonl', B + 'meas1/holdout_traces.jsonl'):
    for l in open(p):
        r = json.loads(l)
        if r.get('mode') == 'forced' and r.get('stage2_tokens'):
            s2.append(int(r['stage2_tokens']))
s2.sort()
q = lambda f: s2[min(len(s2) - 1, int(f * len(s2)))]
print(f'forced traces n={len(s2)}: stage-2 tokens min {s2[0]} p10 {q(.1)} median {q(.5)} mean {st.mean(s2):.0f} p90 {q(.9)} max {s2[-1]}')
# per-sequence decode rate at C=24: tb3 engine R = (556 - 4.3 ctx_K) * speed0 0.93; ctx of a commit ~ 55-75K
for ctxK, label in ((21, 'EXP-T KV 41% (ctx ~21K)'), (48, 'EXP-T KV 95% (ctx ~48K)'), (65, 'commit ctx ~65K')):
    R = max(60.0, 556 - 4.3 * ctxK) * 0.93
    per = R / 24
    for tail_s in (0.0, 5.0):
        lat = [x / per + tail_s for x in s2]
        lat.sort()
        med_all = lat[len(lat) // 2]
        frac = sum(1 for x in lat if x < 60) / len(lat)
        print(f'  {label:26s} aggregate {R:4.0f} tok/s, per-seq {per:4.1f} tok/s, +{tail_s:.0f}s residual prefill: '
              f'median commit {med_all:5.0f}s, share < 60 s {frac:.0%}')
# v7 commit run (Kaggle, 24 concurrent, uncached commits): per-seq rate from records
recs = [json.loads(l) for l in open('C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/v4b_v7_commit/qwen_records.jsonl')]
rates = [(r['stage1'] + r.get('stage2', 0)) / r['seconds'] for r in recs if r.get('seconds')]
print(f'v7 commit run (Kaggle, C24, uncached): per-seq (stage1+stage2)/seconds median {st.median(rates):.1f} tok/s (n={len(rates)})')
