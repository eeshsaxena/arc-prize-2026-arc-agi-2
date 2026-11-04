"""skeptic-half-cost-nvarc, step 4: is the proposed eval2 NVARC-only half-cost commit decisive?
Run-to-run noise of one stock NVARC run: luxluxshan's five identical public-LB reruns 29.7/31.8/26.9/32.2/31.4
(rendered_luxluxshan_arc2-nvarc-v1.txt) -> sd in public points; 1 public point = 1.2 task-weighted solves on a
120-task half; eval2 has 172 outputs / 120 tasks -> x1.43 outputs per task-weighted solve.
Comparators: (a) the lever's PASS rule '>= 30/172 vs 33/172 (nvarc_submission.json)' -- that file is the REDUCED
V100 config (seq 3072, 32 steps, r=64, 57 blank keys; FORUM_UPDATE_2026-10-07.md line 316), not Kaggle full cost;
(b) the Kaggle full-cost eval2 run (argszeroreg dev120 v2): 48 outputs solved by kgmon top-2 (model_kaggle_labels)."""
import statistics as st, math, random
lb = [29.7, 31.8, 26.9, 32.2, 31.4]
sd_pts = st.stdev(lb)
sd_out = sd_pts * 1.2 * 172 / 120
print(f'stock NVARC rerun sd {sd_pts:.2f} public pts -> {sd_out:.1f} eval2 outputs per run')
def P(q, mu, thr, sd=sd_out):
    z = (thr - q * mu) / sd
    return 0.5 * math.erfc(z / math.sqrt(2))
for mu, name in ((48, 'Kaggle full-cost mean ~48 outputs'), (33, 'if Kaggle full-cost were 33 (lever assumption)')):
    print(f'  {name}: P(PASS >=30/172 | q) = ' + ' '.join(f'q{q:.2f}:{P(q, mu, 29.5):.2f}' for q in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 1.00)))
# paired test vs a FRESH Kaggle full-cost run: how many paired runs to separate q=0.93 (breakeven) from 0.97 at 80% power, alpha 0.1 one-sided
d = 0.04 * 48; sdd = math.sqrt(2) * sd_out
n = ((1.2816 + 0.8416) * sdd / d) ** 2
print(f'  separating q 0.93 vs 0.97 on Kaggle (diff {d:.1f} outputs, paired-diff sd {sdd:.1f}): ~{n:.0f} run pairs (~{n * 2 * 3.4:.0f} h of 4xL4)')
# what one run tells you: posterior sd of q from one paired run
print(f'  one paired run: q estimate sd ~{sdd / 48:.2f}')
