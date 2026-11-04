"""vbm2: decompose the budget-raise cost on the vLLM 0.27.1-faithful engine (qb_engine, via vbm1's bookkeeping).
  (a) answer-cap confound: tbx2 / vbm1 compare 61,440 at answer cap 6,144 with raised budgets at 3,072. The answer
      cap alone moves the length cap for prompts > 14.2K and trims forced answers, so the clean reference for the
      budget effect is 61,440 at answer cap 3,072;
  (b) KV pressure vs pure opportunity cost: pool x10 (no preemption, no admission blocking) on both arms;
  (c) a 4-way split of the 69,632 cost per seed: outputs lost from the queue tail vs value lost on admitted outputs.
Run: python vbm2_decompose.py [seeds] > vbm2_decompose_output.txt
"""
import statistics as st, sys, importlib.util

H = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/verify-budget-mechanism/'
spec = importlib.util.spec_from_file_location('vbm1', H + 'vbm1_qb_budget.py')
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
seeds = range(N)
PTS, R = V.PTS, V.R_REF


def arm(B, A, **kw):
    return [V.run(s, B, A, **kw) for s in seeds]


def cmp(name, rs, ref):
    d = [a['v0'] - b['v0'] for a, b in zip(rs, ref)]
    cost = st.mean(d); sem = st.pstdev(d) / len(d) ** 0.5
    X = st.mean(r['X'] for r in rs) / 1e6
    rstar = -cost / X if X > 0 else float('nan')
    do = st.mean(a['outputs'] - b['outputs'] for a, b in zip(rs, ref))
    g = st.mean(a['gen'] / b['gen'] - 1 for a, b in zip(rs, ref))
    pts = [PTS * (cost + m * R * X) for m in (1.0, 0.6, 0.3)]
    print(f'   {name:52s} cost {cost:+6.2f} +- {sem:.2f}  X {X:5.3f}M  r* {rstar:6.2f}/1M = {rstar / R:4.2f}x  '
          f'pts m=1/0.6/0.3 ' + ' / '.join(f'{p:+.3f}' for p in pts)
          + f' | d outputs {do:+5.1f} gen {g:+5.1%} pre {st.mean(r["pre"] for r in rs):5.1f}', flush=True)


print(f'seeds {N}; R_REF {R}/1M; pts = 0.186 x sim solves\n')
print('== (a) answer-cap confound (faithful engine)')
r6 = arm(61440, 6144)
r3 = arm(61440, 3072)
cmp('61,440 ans 3,072 vs 61,440 ans 6,144 (answer cap alone)', r3, r6)
for B, nm in ((65536, '65,536'), (69632, '69,632'), (10 ** 9, 'max-fit')):
    rb = arm(B, 3072)
    cmp(f'{nm} ans 3,072 vs 61,440 ans 3,072 (budget alone)', rb, r3)
print()
print('== (b) no KV limit (pool x10, both arms): opportunity cost only')
k3 = arm(61440, 3072, nblocks=9170)
for B, nm in ((65536, '65,536'), (69632, '69,632'), (10 ** 9, 'max-fit')):
    cmp(f'{nm} vs 61,440 (both ans 3,072, pool x10)', arm(B, 3072, nblocks=9170), k3)
