"""half-cost-skeptic, part 2: coverage-only upper bound on q from the Kaggle FULL-cost eval2 run (argszeroreg dev120 v2,
stock 128 seq / 16 views, score_kgmon 35.5/117). Per output: distinct correct views (ALL_CORRECT lines, view = key
without .outN). If a half-cost run keeps 8 of the 16 views, a kgmon-solved output keeps a correct candidate with
P = 1 - C(16-c, 8) / C(16, 8) (hypergeometric, same views), 1 - 0.5^c (binomial), or, for an independent 8-view run,
1 - (1 - c/16)^8 relative to 1 - (1 - c/16)^16. Upper bound because TTT quality (64 vs 128 seqs) and the noisier
kgmon selection (vote counts halve) are not modelled. Weighted by task weight (1 / n_test_outputs)."""
import re, math, json
F = r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt'
L = open(F, encoding='utf-8', errors='replace').read().split('\n')
i0 = next(i for i, l in enumerate(L) if l.strip() == '*** Benchmark selection algorithms...')
views, samples = {}, {}
for l in L[i0:]:
    m = re.search(r'ALL_CORRECT: .*\[(\w{8}_\d+)\.(.*)\.out\d+\]', l)
    if m:
        views.setdefault(m.group(1), set()).add(m.group(2)); samples[m.group(1)] = samples.get(m.group(1), 0) + 1
    if "acc:" in l and 'kgmon' in l:
        break
iacc = next(i for i in range(i0, len(L)) if "acc:" in L[i] and 'kgmon' in L[i])
KG = eval(L[iacc - 1].strip())
ch = json.load(open(r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/quant/kit/arc-agi_evaluation2_challenges.json'))
w = lambda k: 1.0 / len(ch[k.split('_')[0]]['test'])
hyp = lambda c: 1 - math.comb(16 - c, 8) / math.comb(16, 8) if c <= 8 else 1.0
binm = lambda c: 1 - 0.5 ** c
ind = lambda c: (1 - (1 - min(c, 15.9) / 16) ** 8) / (1 - (1 - min(c, 15.9) / 16) ** 16)
cs = sorted((len(views.get(k, ())), k) for k in KG)
print(f'kgmon-solved outputs {len(KG)} (task-weight {sum(w(k) for k in KG):.2f}); correct-candidate outputs {len(views)}')
print('distinct correct views per solved output:', [c for c, _ in cs])
W = sum(w(k) for k in KG)
for name, f in (('hypergeometric (same 8 of 16 views)', hyp), ('binomial thinning', binm), ('independent 8-view run', ind)):
    q = sum(w(k) * f(len(views.get(k, ()))) for k in KG) / W
    print(f'  coverage q ({name}): {q:.3f}')
low = [k for c, k in cs if c <= 3]
print(f'solved outputs with <= 3 correct views: {len(low)} (task-weight {sum(w(k) for k in low):.2f} of {W:.2f})')
