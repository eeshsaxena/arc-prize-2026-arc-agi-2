"""Skeptic: EOR delta (PC+sw6/ad10/f1.0 minus PC) across engine speeds (the PC engine's real speed is unmeasured:
EXP-P pending, no-async penalty, align-mode preemption), averaged with v7's real rate update. Paired seeds."""
import statistics as st, sys
import sk_tb3_copy as S
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
BASE = dict(realq=True, pc=True, rate_commit=True)
EOR = dict(BASE, sweep_m=6, admit_m=10, factor=1.0)
ds = []
for sp in (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25):
    a = [S.run(s, speed=sp, **BASE) for s in range(N)]
    b = [S.run(s, speed=sp, **EOR) for s in range(N)]
    d = [y['solves'] - x['solves'] for x, y in zip(a, b)]
    m = st.mean(d); ds.append(m)
    print(f'speed x{sp:.2f}: PC {st.mean(r["solves"] for r in a):6.2f} EOR {st.mean(r["solves"] for r in b):6.2f} '
          f'd {m:+.2f} +- {st.pstdev(d)/len(d)**0.5:.2f}  pts x0.31 {m*0.31:+.3f}  shrunk x0.6 {m*0.31*0.6:+.3f}  '
          f'PC swept {st.mean(r["swept"] for r in a):4.1f} idle {st.mean(r["idle_slot_min"] for r in a):5.0f} | EOR swept {st.mean(r["swept"] for r in b):4.1f} idle {st.mean(r["idle_slot_min"] for r in b):5.0f}')
m = st.mean(ds)
print(f'mean over speeds: d {m:+.2f} solves -> {m*0.31:+.3f} pts unshrunk, {m*0.31*0.6:+.3f} pts with the repo x0.6 shrink')
