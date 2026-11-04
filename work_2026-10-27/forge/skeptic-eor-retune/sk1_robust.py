"""Skeptic of lever eor-retune-under-prefix-cache: robustness of tb3's EOR delta (PC + sweep 6 / admit 10 / f1.0 vs PC)
under (a) v7's real rate update (el includes the commit), (b) the --no-async-scheduling decode penalty, (c) a lower
forced-commit solve rate for short cuts (unmeasured below 24K), (d) weaker tier-0 value, (e) engine speed.
Uses a patched copy of forge/time-budget/tb3_qwen_phase_sim.py (sk_tb3_copy.py). Paired seeds."""
import statistics as st, sys
import sk_tb3_copy as S
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
BASE = dict(realq=True, pc=True)
EOR = dict(realq=True, pc=True, sweep_m=6, admit_m=10, factor=1.0)
def pair(label, extra, speed=1.0, pf_low=0.04, pf_hi=0.07, t0=1.0):
    S.PF_LOW, S.PF_HI, S.T0SCALE = pf_low, pf_hi, t0
    a = [S.run(s, speed=speed, **{**BASE, **extra}) for s in range(N)]
    b = [S.run(s, speed=speed, **{**EOR, **extra}) for s in range(N)]
    d = [y['solves'] - x['solves'] for x, y in zip(a, b)]
    m = st.mean(d); se = st.pstdev(d) / len(d) ** 0.5
    print(f'{label:58s} PC {st.mean(r["solves"] for r in a):6.2f}  EOR {st.mean(r["solves"] for r in b):6.2f}  '
          f'd {m:+.2f} +- {se:.2f}  -> pts x0.31 {m*0.31:+.3f}  x0.6 shrink {m*0.31*0.6:+.3f}  '
          f'swept {st.mean(r["swept"] for r in b):4.1f} lost {st.mean(r["lost"] for r in b):4.1f}')
    S.PF_LOW, S.PF_HI, S.T0SCALE = 0.04, 0.07, 1.0
    return m
print(f'N={N} paired runs; delta = EOR - PC (both halves, eval2-trace scale)')
pair('tb3 as is', {})
pair('(a) rate incl. commit time (v7 code)', dict(rate_commit=True))
pair('(b) no-async penalty speed x0.96', {}, speed=0.96)
pair('(b2) speed x0.90 (real-cap PC gain small)', {}, speed=0.90)
pair('(c) forced solve 4K-24K 0.02', {}, pf_low=0.02)
pair('(c2) forced solve 4K-24K 0.0', {}, pf_low=0.0)
pair('(c3) forced >=24K 0.05 (holdout 45K 1/38)', {}, pf_hi=0.05, pf_low=0.02)
pair('(d) tier-0 value x0.7', {}, t0=0.7)
pair('(e) speed x1.25', {}, speed=1.25)
pair('(a)+(b)+(c)', dict(rate_commit=True), speed=0.96, pf_low=0.02)
pair('(a)+(b)+(c)+(d)', dict(rate_commit=True), speed=0.96, pf_low=0.02, t0=0.7)
pair('(a)+(b)+(c) at speed x1.2', dict(rate_commit=True), speed=1.2, pf_low=0.02)
pair('handoff +5 min (slow model load week)', dict(handoff=13.5))
