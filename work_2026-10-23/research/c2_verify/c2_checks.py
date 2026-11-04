"""C2 verification: byte-share sensitivity, run-to-run variance with per-output heterogeneity, posterior."""
import json, math, sys
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M

sol = json.load(open(M.B + 'hybrid/rehearsal/ev2_sol.json'))
gb = {f'{t}_{i}': len(json.dumps(g)) for t in sol for i, g in enumerate(sol[t])}
tot = sum(gb.values())
V2, HY = 787413, 495708
ovh = 2 * len(json.dumps({t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in sol[t]] for t in sol}))
need = (HY - ovh) / (V2 - ovh)
print(f'placeholder ovh {ovh}; NVARC-only reached grid-byte share needed to explain {HY} B with ZERO Qwen grids: {need:.3f}')
for gamma in (0.6, 0.8, 1.0, 1.2, 1.5):
    tm = M.time_frac_map(gamma)
    for nvfull in (560, 640, 720):
        f = (330 - 5) / nvfull
        sh = sum(gb[o['k']] for o in M.OUT if tm[o['t']] <= f + 1e-9) / tot
        print(f'gamma {gamma} nv_full_min {nvfull}: f_time {f:.3f} reached byte share {sh:.3f}')

# variance: recompute model sd with heterogeneity factor c = E[p_i(1-p_i)] / (pbar(1-pbar))
base = M.run()
nv_var = (M.P['nv_sd'] ** 2) * base['nv_keep']
q_var = base['sd'] ** 2 - nv_var
print(f"\nmodel base E {base['E']} sd {base['sd']}: NVARC var {nv_var:.2f} (sd {math.sqrt(nv_var):.2f}), Qwen Bernoulli(pbar) var {q_var:.2f} (sd {math.sqrt(q_var):.2f})")
# NVARC analogue: Bernoulli(pbar) sd for stock NVARC on eval2 vs empirical 1.65
w = [o['w'] for o in M.OUT]
nv_p = sum(o['w'] * (1.0 if o['st'] == 'solved' else 0) for o in M.OUT) / 120
vb = sum(o['w'] ** 2 * nv_p * (1 - nv_p) for o in M.OUT)
print(f'stock NVARC eval2 task-score {100*nv_p:.1f}; Bernoulli(pbar) per-run sd would be {(100/120)*math.sqrt(vb):.2f} vs empirical LB spread 1.65 -> c_nv = {(1.65/((100/120)*math.sqrt(vb)))**2:.2f}')
# G2 vs G2c repeat concordance (12 overlapping outputs: 3 both solved, 8 both failed, 1 discordant)
pbar = 7 / 24
c_g = (1 / 24) / (pbar * (1 - pbar))
print(f'G2/G2c overlap: discordance 1/12 -> E[p(1-p)] ~ {1/24:.3f}, pbar {pbar:.3f}, c_q ~ {c_g:.2f}; '
      f'independent-Bernoulli(pbar) expected concordance {pbar**2+(1-pbar)**2:.2f} (obs 11/12 = 0.92)')
# binomial tail: P(>=11 concordant of 12 | p_conc=0.587)
pc = pbar ** 2 + (1 - pbar) ** 2
tail = sum(math.comb(12, k) * pc ** k * (1 - pc) ** (12 - k) for k in (11, 12))
print(f'P(>=11/12 concordant | homogeneous p) = {tail:.4f}')

obs = 31.53
def post(m0, s0, s):
    wgt = s0 ** 2 / (s0 ** 2 + s ** 2)
    return m0 - wgt * (m0 - obs), math.sqrt(s0 ** 2 * s ** 2 / (s0 ** 2 + s ** 2))
print('\nclaim-style posterior (obs sd = model 2.99), prior 35.46 with prior sd s0:')
for s0 in (2.0, 2.3, 2.5, 2.6, 3.0):
    m, sd = post(35.46, s0, 2.99)
    print(f'  s0 {s0}: posterior {m:.2f} +- {sd:.2f}')
print('\nheterogeneity-corrected: run-to-run sd uses c*Qwen var; task-sampling (1-c)*Qwen var moves into the prior, plus param sd 1.5 and nv_mean sd 0.6')
for c in (0.2, 0.35, 0.5, 1.0):
    s_run = math.sqrt(nv_var + c * q_var)
    s0 = math.sqrt((1 - c) * q_var + 1.5 ** 2 + 0.6 ** 2)
    m, sd = post(35.46, s0, s_run)
    print(f'  c {c}: run sd {s_run:.2f}, prior sd {s0:.2f} -> posterior {m:.2f} +- {sd:.2f}; Qwen gain over 28.98 = {m-28.98:+.2f}, over 30.0 = {m-30.0:+.2f}')
# Qwen part realized under model decomposition
print(f"\nmodel decomposition: hybrid NVARC part {base['nv_pts']} -> implied realized Qwen contribution {obs-base['nv_pts']:.2f} vs modeled {base['q_pts']}")
