"""Skeptic check 4: how strong is the big-vs-small evidence inside the cand tier, counting DISTINCT outputs
(G2 45K re-measures the same keys as G2c + holdout, so it is not independent)."""
import json, math, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, '..', 'routing-order', 'ro1_table.json')))
def hyp_lower(k, n, K, N):  # P(X <= k), X ~ Hypergeom(N total, K successes, n drawn)
    c = math.comb
    return sum(c(K, i) * c(N - K, n - i) for i in range(0, k + 1)) / c(N, n)
c61 = [r for r in T if 'q61' in r and 0 < r['votes'] < 3]
b = [r for r in c61 if r['cells'] >= 600]; s = [r for r in c61 if r['cells'] < 600]
kb, ks = sum(r['q61']['correct'] for r in b), sum(r['q61']['correct'] for r in s)
print(f'61K cand-tier distinct outputs: big {kb}/{len(b)}  small {ks}/{len(s)}')
print(f'  one-sided Fisher P(big <= {kb}) = {hyp_lower(kb, len(b), kb + ks, len(b) + len(s)):.3f}')
both = [r for r in c61 if 'q45' in r]
agree = sum(bool(r['q45']['correct']) == bool(r['q61']['correct']) for r in both)
print(f'  45K vs 61K outcome agreement on the same keys: {agree}/{len(both)} (G2 45K is a re-measure, not new outputs)')
ho = [r for r in c61 if r['q61']['src'] == 'ho']
print(f'  holdout keys that also had a G2 45K trace (seen when bm8 pre-registered B): {sum("q45" in r for r in ho)}/{len(ho)}')
# posterior of m = p_big / p_small with flat priors, and with a skeptical prior from G2-all-tier ratio ~0.7
rng = random.Random(1)
def post(nb_s, nb, ns_s, ns, prior=(1, 1)):
    ms = []
    for _ in range(40000):
        pb = rng.betavariate(nb_s + prior[0], nb - nb_s + prior[1]); ps = rng.betavariate(ns_s + 1, ns - ns_s + 1)
        ms.append(pb / ps)
    ms.sort(); return sum(ms) / len(ms), ms[2000], ms[20000], ms[38000], sum(m < 1 for m in ms) / len(ms)
print('  m = p_big/p_small posterior (mean, 5%, median, 95%, P(m<1)), flat prior:', [round(x, 2) for x in post(kb, len(b), ks, len(s))])
print('  same, prior on p_big centred at 0.7 x 0.42 = 0.29 with weight 10:', [round(x, 2) for x in post(kb, len(b), ks, len(s), (2.9, 7.1))])
# dynamic gain lines from sk3 (uniform profiles, N1 neutral): gain(m) linear fit through m 0.42/0.6/1.0
fits = {'x0.88': (0.24, 0.11, -0.16), 'x1.00': (0.20, 0.07, -0.20), 'pc (v7.2)': (0.10, 0.05, -0.08)}
for lab, g in fits.items():
    xs = (0.42, 0.6, 1.0); mx = sum(xs) / 3; my = sum(g) / 3
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, g)) / sum((x - mx) ** 2 for x in xs); ic = my - sl * mx
    for name, pri in (('flat', (1, 1)), ('skeptical', (2.9, 7.1))):
        m = post(kb, len(b), ks, len(s), pri)[0]
        print(f'  E[gain] {lab:10s} prior {name:9s}: {ic + sl * m:+.2f} pts (gain = {ic:+.2f} {sl:+.2f} m, E[m] {m:.2f})')
