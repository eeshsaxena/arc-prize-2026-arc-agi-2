"""S2 micro-levers, lever #4 eor-retune re-asked for v7.4 (TB on, no prefix cache).

Question: FORGE_PLAN #4 booked the EOR safe subset (sweep 12 -> 6 min, admit 20 -> 10 min, cap factor kept 0.85) as
+0.08 for branch P (prefix cache) only. v7.4 has no prefix cache but TB: a forced commit is inline (phrase only, no
re-prefill), while a SWEPT trace still needs a full re-prefill of prompt + trace (sweep() calls commit(), which sends
prompt + trace as a new request, and v7.4 has no prefix cache). Does the safe subset still pay, and what is the
downside if TB falls off mid-run (version 7 two-stage commits)?

Model: the verify lens's copy of the tb3 sim (forge/verify/eor-retune/eor1_decompose.py, imported unchanged):
  TB world  = pc=True, pc_tail=20 (forced commit costs ~the 20-token phrase), k_miss=24 (every swept trace re-prefills
              prompt + trace in full; no prefix cache)
  v7 world  = pc=False, k_miss=24 (TB off: two-stage commits re-prefill, as version 7)
Paired common random numbers, N seeds. Points: C1 = 0.19 pts per sim solve (0.31 x 0.6 haircut, FORGE_PLAN 1).
Run: python -I eor_tb_sim.py [N]   (CPU, ~10 s)
"""
import statistics as st
import sys

sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/verify/eor-retune')
import eor1_decompose as E  # noqa: E402

C1 = 0.19
TB = dict(pc=True, pc_tail=20, k_miss=24)
V7 = dict(pc=False, k_miss=24)


def cmp(name, base_kw, kw, N, speed):
    b = [E.run(s, speed=speed, **base_kw) for s in range(N)]
    a = [E.run(s, speed=speed, **kw) for s in range(N)]
    d = [x['solves'] - y['solves'] for x, y in zip(a, b)]
    m, se = st.mean(d), st.pstdev(d) / len(d) ** 0.5
    sw_b = st.mean(y['nswept'] for y in b); sw_a = st.mean(x['nswept'] for x in a)
    lo_b = st.mean(y['lost'] for y in b); lo_a = st.mean(x['lost'] for x in a)
    adm = st.mean(x['admitted'] - y['admitted'] for x, y in zip(a, b))
    print(f'  {name:44s} base {st.mean(y["solves"] for y in b):6.2f} d {m:+.3f} +- {se:.3f} solves = {m * C1:+.3f} pts'
          f' | admitted {adm:+.1f} | swept {sw_b:4.1f}->{sw_a:4.1f} lost {lo_b:4.1f}->{lo_a:4.1f}')
    return m * C1


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    print(f'N={N} paired seeds; C1 {C1} pts per sim solve')
    for world, W in (('TB world (v7.4: inline forced commits, swept traces re-prefill in full)', TB),
                     ('v7 world (TB off mid-run: two-stage commits)', V7)):
        print(f'\n== {world}')
        for speed in (0.5, 0.85, 1.0, 1.15, 1.25):
            print(f' speed x{speed}')
            base = dict(W, sweep_m=12, admit_m=20, factor=0.85)
            cmp('EOR safe: sweep 6 / admit 10 / f0.85', base, dict(W, sweep_m=6, admit_m=10, factor=0.85), N, speed)
            cmp('sweep 8 / admit 10 / f0.85', base, dict(W, sweep_m=8, admit_m=10, factor=0.85), N, speed)
            cmp('admit 10 only (sweep 12, f0.85)', base, dict(W, sweep_m=12, admit_m=10, factor=0.85), N, speed)
            cmp('sweep 6 only (admit 20, f0.85)', base, dict(W, sweep_m=6, admit_m=20, factor=0.85), N, speed)
            cmp('ref: EOR full sw6/ad10/f1.0 (not proposed)', base, dict(W, sweep_m=6, admit_m=10, factor=1.0), N, speed)
