"""C2 skeptic: (1) how much of the model's 'sd 3.0' is rerun noise vs task-sampling, given per-output heterogeneity;
(2) posterior for the hybrid mean / Qwen net gain under defensible prior and observation sds."""
import json, math, sys, collections
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
g2 = [json.loads(l) for l in open(R + 'work_2026-10-07/qwen38/g2_results/g2.jsonl')]
arc = json.load(open(R + 'work_2026-10-23/research/external_web/arcprize_public_eval_v2_per_task.json'))['alibaba-qwen3-8-27b']

# --- heterogeneity evidence 1: natural-finish vs forced-commit mixture in G2
mode = collections.defaultdict(list)
for r in g2:
    mode['natural' if r['mode'] != 'forced' else 'forced'].append(r['correct'])
n = len(g2); pbar = sum(r['correct'] for r in g2) / n
mix = sum(len(v) / n * (sum(v) / len(v)) * (1 - sum(v) / len(v)) for v in mode.values())
print(f'G2 n={n} pbar={pbar:.3f}; Bernoulli var {pbar*(1-pbar):.3f}; 2-class mixture E[p(1-p)] {mix:.3f} '
      f'(ratio {mix/(pbar*(1-pbar)):.2f}); classes ' + ', '.join(f'{k} {sum(v)}/{len(v)}' for k, v in mode.items()))

# --- heterogeneity evidence 2: G2 (our harness, 45K cap) vs arcprize xhigh (different harness/budget), same outputs
pairs = [(int(r['correct']), int(arc[r['key'].split('_')[0]]['xhigh'])) for r in g2 if r['key'].split('_')[0] in arc]
x = sum(a for a, _ in pairs) / len(pairs); y = sum(b for _, b in pairs) / len(pairs)
cov = sum((a - x) * (b - y) for a, b in pairs) / len(pairs)
phi = cov / math.sqrt(x * (1 - x) * y * (1 - y))
print(f'G2 vs arcprize-xhigh on {len(pairs)} outputs: phi {phi:.2f} (cross-harness lower bound on same-harness ICC)')
for icc in (phi, 0.5, 0.6):
    print(f'  ICC {icc:.2f}: rerun share of Bernoulli var = {1-icc:.2f}')

# --- decompose model sd
base = M.run()
nv_var = M.P['nv_sd'] ** 2 * base['nv_keep']
q_var = base['sd'] ** 2 - nv_var
print(f"model base E {base['E']} sd {base['sd']}: NVARC var {nv_var:.2f} (sd {math.sqrt(nv_var):.2f}), Qwen var {q_var:.2f} (sd {math.sqrt(q_var):.2f})")
for icc in (0.0, phi, 0.5):
    for nvsd in (1.65, 1.3, 2.2):
        v = nvsd ** 2 * base['nv_keep'] + q_var * (1 - icc)
        print(f'  rerun-only sd: ICC {icc:.2f}, NVARC rerun sd {nvsd}: {math.sqrt(v):.2f}')

# --- G2 estimation error on q_pts (binomial on the per-tier rates feeding p0/p1)
lo = M.run(p0=0.30 - 0.061, p1=0.17 - 0.062, p_unr=0.17 - 0.062)['E']; hi = M.run(p0=0.30 + 0.061, p1=0.17 + 0.062, p_unr=0.17 + 0.062)['E']
print(f'G2 binomial 1-sd on rates (p0 19/59, p1 7/39): E {lo:.2f} .. {hi:.2f} -> +-{(hi-lo)/2:.2f}')
struct = {'G2 rates (binomial)': (hi - lo) / 2,
          'gamma 0.6-1.0': (M.run(gamma=1.0)['E'] - M.run(gamma=0.6)['E']) / 2,
          'R 340-430': (M.run(R=430)['E'] - M.run(R=340)['E']) / 2,
          'blank_solve 0-0.12': (M.run(blank_solve=0.0)['E'] - M.run(blank_solve=0.12)['E']) / 2,
          'alpha 0.85-1.15': (M.run(alpha=1.15)['E'] - M.run(alpha=0.85)['E']) / 2,
          'nv_mean 28.98 vs 30.4 (shifts baseline too)': 0.0}
ps = math.sqrt(sum(v ** 2 for v in struct.values()))
print('structural 1-sd terms:', {k: round(v, 2) for k, v in struct.items()}, f'-> prior sd {ps:.2f}')

def post(m0, s0, obs, so):
    k = s0 ** 2 / (s0 ** 2 + so ** 2)
    return m0 + k * (obs - m0), math.sqrt(s0 ** 2 * so ** 2 / (s0 ** 2 + so ** 2))

print('\nposterior hybrid mean (prior mean 35.46 unless noted; obs 31.53):')
for s0, so, note in [(2.5, 3.0, 'claim-like'), (2.25, 3.0, 'claim-like (sd 1.8 back-solved)'),
                     (ps, 3.0, 'honest prior, task+rerun obs'), (ps, 2.5, 'honest prior, rerun-only obs'),
                     (ps, 2.3, 'honest prior, rerun-only obs, ICC .5')]:
    m, s = post(35.46, s0, 31.53, so)
    print(f'  prior sd {s0:.2f} obs sd {so:.2f} [{note}]: {m:.2f} +- {s:.2f}  -> Qwen net vs 28.98: {m-28.98:+.2f}')
print('baseline = 30.4 (lux reruns): prior E', M.run(nv_mean=30.4)['E'])
for so in (3.0, 2.5):
    m, s = post(M.run(nv_mean=30.4)['E'], ps, 31.53, so)
    print(f'  obs sd {so}: hybrid {m:.2f} +- {s:.2f} -> Qwen net vs 30.4: {m-30.4:+.2f}')
# likelihood of 31.53 under model
for so in (3.0, 2.5):
    z = (31.53 - 35.46) / so
    print(f'P(score<=31.53 | model mean 35.46, sd {so}) = {0.5*(1+math.erf(z/math.sqrt(2))):.3f}')
