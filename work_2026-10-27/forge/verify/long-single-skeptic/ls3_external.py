#!/usr/bin/env python3
"""Skeptic of lever 'long-single-test-first', step 3: INDEPENDENT evidence from the ARC Prize published eval2 attempts
of 39 external model configs (research2/methods_external/data/arcprize_v2_attempts/*.jsonl; read-only).
Question: are long-prompt (>= 14K Qwen3.8 templated tokens) single-test eval2 outputs easier for LLMs in general, or
is Qwen's in-sample 3-of-5 a draw? Per output 'easiness' = share of model configs solving it (either attempt).
Compares the 5 long single-test outputs with: all other outputs, other single-test outputs, big-grid (>= 600 cells)
outputs, and the 12-14K single-test outputs; plus a per-model paired view (long vs rest solve rate per model) and a
permutation test (random 5 single-test outputs). Writes ls3_external_output.txt."""
import os, json, glob, random, collections, math
HERE = os.path.dirname(os.path.abspath(__file__))
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
T = {r['key']: r for r in json.load(open(R + 'work_2026-10-27/forge/routing-order/ro1_table.json'))}
out = []
pr = lambda s='': (print(s), out.append(s))
solved = collections.defaultdict(dict)    # model -> key -> bool
for f in sorted(glob.glob(R + 'work_2026-10-23/research2/methods_external/data/arcprize_v2_attempts/*.jsonl')):
    for l in open(f):
        try:
            r = json.loads(l)
        except Exception:
            continue
        k = f"{r['task']}_{r['pair']}"
        if k not in T:
            continue
        m = r['model'] + '|' + os.path.basename(f)
        solved[m][k] = solved[m].get(k, False) or bool(r.get('correct'))
models = [m for m in solved if len(solved[m]) >= 100]
pr(f'model configs with >= 100 eval2 outputs: {len(models)} (of {len(solved)}); outputs in table {len(T)}')
ease = {}
for k in T:
    v = [solved[m][k] for m in models if k in solved[m]]
    ease[k] = (sum(v) / len(v), len(v)) if v else (None, 0)
long1 = lambda r: r['n_test'] == 1 and r['ptok'] >= 14000
groups = {
    'long single-test (>=14K) [the lever group]': lambda r: long1(r),
    'single-test 12-14K': lambda r: r['n_test'] == 1 and 12000 <= r['ptok'] < 14000,
    'single-test < 12K': lambda r: r['n_test'] == 1 and r['ptok'] < 12000,
    'multi-test, any prompt': lambda r: r['n_test'] > 1,
    'big >= 600 cells, any': lambda r: r['cells'] >= 600,
    'big >= 600 cells, single-test, not long': lambda r: r['cells'] >= 600 and r['n_test'] == 1 and r['ptok'] < 14000,
    'all outputs': lambda r: True,
}
pr('\nper-output easiness (share of external model configs solving it with either attempt)')
for lab, f in groups.items():
    ks = [k for k, r in T.items() if f(r) and ease[k][0] is not None]
    e = [ease[k][0] for k in ks]
    nz = sum(x > 0 for x in e)
    pr(f'   {lab:42s} n {len(ks):3d}  mean easiness {sum(e) / len(e):.3f}  solved by >= 1 config {nz}/{len(ks)}')
pr('\nthe long single-test outputs and the 12-14K single-test ones, with our Qwen outcomes')
for k, r in sorted(T.items(), key=lambda kv: kv[1]['ptok']):
    if r['n_test'] == 1 and r['ptok'] >= 12000:
        q = []
        if 'q61' in r: q.append(f"61K {'OK' if r['q61']['correct'] else 'x'}")
        if 'q45' in r: q.append(f"45K {'OK' if r['q45']['correct'] else 'x'}")
        best = sorted(((m.split('|')[0]) for m in models if solved[m].get(k)), key=str)[:6]
        pr(f'   {k:11s} ptok {r["ptok"]:6d} cells {r["cells"]:5.0f}  easiness {ease[k][0]:.3f} (n {ease[k][1]})  '
           f'Qwen: {", ".join(q) or "-"}  solved by: {", ".join(best) if best else "none"}')
# per model: long group vs other single-test outputs
pr('\nper model config: solve rate on the 5 long single-test vs other single-test outputs (configs with any solve)')
ksL = [k for k, r in T.items() if long1(r)]
ksS = [k for k, r in T.items() if r['n_test'] == 1 and not long1(r)]
ksA = [k for k in T if not long1(T[k])]
wins = ties = losses = 0
rows = []
for m in models:
    a = [solved[m][k] for k in ksL if k in solved[m]]
    b = [solved[m][k] for k in ksS if k in solved[m]]
    if not a or not b:
        continue
    ra, rb = sum(a) / len(a), sum(b) / len(b)
    rows.append((m.split('|')[0], ra, rb, len(a), len(b)))
    wins += ra > rb; ties += ra == rb; losses += ra < rb
for name, ra, rb, na, nb in sorted(rows, key=lambda x: -x[2]):
    if ra > 0 or rb > 0.05:
        pr(f'   {name:42s} long {ra:.2f} (n {na})  other single-test {rb:.2f} (n {nb})')
pr(f'   configs where long > other single-test: {wins}, equal {ties}, lower {losses}')
# permutation: mean easiness of the long 5 vs random 5 single-test outputs
eL = sum(ease[k][0] for k in ksL) / len(ksL)
pool = [k for k in T if T[k]['n_test'] == 1 and ease[k][0] is not None]
rng = random.Random(5)
null = [sum(ease[k][0] for k in rng.sample(pool, len(ksL))) / len(ksL) for _ in range(20000)]
pr(f'\npermutation: long-5 mean easiness {eL:.3f}; random 5 single-test outputs mean {sum(null) / len(null):.3f}; '
   f'P(random >= long) {sum(x >= eL for x in null) / len(null):.3f}')
# trend of easiness with prompt length (single-test), Spearman
st = sorted(pool, key=lambda k: T[k]['ptok'])
xs = [T[k]['ptok'] for k in st]; ys = [ease[k][0] for k in st]


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); rk = [0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            rk[o[t]] = (i + j) / 2
        i = j + 1
    return rk


rx, ry = ranks(xs), ranks(ys)
mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
rho = sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
pr(f'Spearman(prompt tokens, easiness) over {len(st)} single-test outputs: {rho:+.3f}')
# Qwen-in-sample vs external: does external easiness predict our Qwen correctness? (validates the easiness proxy)
qs = [(ease[k][0], r['q61']['correct']) for k, r in T.items() if 'q61' in r and ease[k][0] is not None]
hi = [c for e, c in qs if e >= 0.1]; lo = [c for e, c in qs if e < 0.1]
pr(f'proxy check: our 61K Qwen correct rate where external easiness >= 0.10: {sum(hi)}/{len(hi)}; < 0.10: {sum(lo)}/{len(lo)}')
open(os.path.join(HERE, 'ls3_external_output.txt'), 'w').write('\n'.join(out))

# map external easiness -> Qwen single-sample correctness (logistic on every traced sample; 61K and 45K), then predict
import numpy as np
def fit(xy):
    X = np.array([[1.0, x] for x, _ in xy]); y = np.array([c for _, c in xy], float); b = np.zeros(2)
    for _ in range(60):
        p = 1 / (1 + np.exp(-X @ b)); H = X.T @ (X * (p * (1 - p))[:, None]); b = b + np.linalg.solve(H, X.T @ (y - p))
    return b
smp = []
for k, r in T.items():
    if ease[k][0] is None:
        continue
    for q in ('q61', 'q45'):
        if q in r:
            smp.append((math.sqrt(ease[k][0]), int(r[q]['correct']), q, k))
pr('\nQwen correctness vs sqrt(external easiness), logistic per sample set:')
for lab, sel in (('61K', lambda s: s[2] == 'q61'), ('45K', lambda s: s[2] == 'q45'), ('both', lambda s: True)):
    xy = [(s[0], s[1]) for s in smp if sel(s)]
    b = fit(xy)
    P = lambda e: 1 / (1 + math.exp(-(b[0] + b[1] * math.sqrt(e))))
    predL = [P(ease[k][0]) for k in ksL]
    popS = [P(ease[k][0]) for k in pool]                      # every single-test eval2 output (no NVARC selection)
    popB = [P(ease[k][0]) for k in pool if T[k]['cells'] >= 600]
    pr(f'   {lab:5s} n {len(xy):3d}  b {b[0]:+.2f} {b[1]:+.2f} | predicted for the long 5: ' + ' '.join(f'{x:.2f}' for x in predL)
       + f' (mean {sum(predL) / len(predL):.3f}) | expected for a random single-test eval2 output {sum(popS) / len(popS):.3f},'
         f' big-grid single-test {sum(popB) / len(popB):.3f}')
open(os.path.join(HERE, 'ls3_external_output.txt'), 'w').write('\n'.join(out))
