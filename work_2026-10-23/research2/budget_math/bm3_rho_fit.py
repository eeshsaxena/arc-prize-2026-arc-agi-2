#!/usr/bin/env python3
"""budget_math step 3: how independent are two Qwen3.8 samples on the same ARC-AGI-2 output?

Model: each output i has a latent single-sample solve prob p_i ~ Beta(mean m, ICC rho)
(rho = 1/(a+b+1); rho 0 = every sample independent with the same p, rho 1 = an output is either always or never solved).
Evidence (all eval2 = ARC-AGI-2 public eval, NVARC-failed/blank outputs):
  E1  12 outputs sampled twice by us (G2 45K cap and G2c 60K cap): 3 both solved, 1 one, 8 neither   [V files]
  E2  arcprize.org per-task Qwen3.8-27B xhigh result (2 attempts = pass@2, task level) on the same tasks,
      cross-tabbed with our 146 samples: P(ours | arc solved) and P(ours | arc failed)               [V arcprize json]
Fit: grid MLE of (m, rho, lam) where arcprize per-attempt prob = min(1, lam * p_i) (different budget/harness).
Also a bootstrap of E1 alone."""
import json, math, random, collections
B = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
ap = json.load(open(B + 'work_2026-10-23/research/external_web/arcprize_public_eval_v2_per_task.json'))['alibaba-qwen3-8-27b']
g2 = {json.loads(l)['key']: json.loads(l)['correct'] for l in open(B + 'work_2026-10-07/qwen38/g2_results/g2.jsonl')}
g2c = {}
for l in open(B + 'work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl'):
    r = json.loads(l)
    g2c[r['key']] = r['correct']
keys = sorted(set(g2) | set(g2c))
data = []
for k in keys:
    ys = [v for v in (g2.get(k), g2c.get(k)) if v is not None]
    arc = ap[k.rsplit('_', 1)[0]]['xhigh']
    data.append((ys, arc))
print('distinct outputs', len(data), 'samples', sum(len(d[0]) for d in data))


from math import lgamma, exp, log
def lbeta(a, b):
    return lgamma(a) + lgamma(b) - lgamma(a + b)
def ab(m, rho):
    s = 1 / rho - 1
    return m * s, (1 - m) * s
def Emom(a, b, i, j):
    """E[p^i (1-p)^j] under Beta(a,b), exact"""
    return exp(lbeta(a + i, b + j) - lbeta(a, b))
def poly_mul(P, Q):
    R = [0.0] * (len(P) + len(Q) - 1)
    for i, x in enumerate(P):
        for j, y in enumerate(Q):
            R[i + j] += x * y
    return R
def E_poly(a, b, P, j):
    """E[ sum_i P[i] p^i * (1-p)^j ]"""
    return sum(c * Emom(a, b, i, j) for i, c in enumerate(P) if c)
def loglik(m, rho, lam, use_arc=True, pairs_only=False):
    a, b = ab(m, rho)
    ll = 0.0
    for ys, arc in data:
        if pairs_only and len(ys) < 2:
            continue
        s, f = sum(ys), len(ys) - sum(ys)
        P = [0.0] * s + [1.0]                      # p^s ; (1-p)^f handled by j
        if use_arc:
            # per-attempt arc prob q = lam*p (lam<=1); pass@2 = 2q - q^2 ; fail = 1 - 2q + q^2
            A = [0.0, 2 * lam, -lam * lam] if arc else [1.0, -2 * lam, lam * lam]
            P = poly_mul(P, A)
        ll += log(max(E_poly(a, b, P, f), 1e-300))
    return ll
def beta_w(m, rho):  # kept for API; exact helpers used below
    return None


best = None
grid = []
for m in [0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32]:
    for rho in [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        for lam in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            ll = loglik(m, rho, lam)
            grid.append((ll, m, rho, lam))
            if best is None or ll > best[0]:
                best = (ll, m, rho, lam)
print('MLE (E1+E2): ll %.2f m %.2f rho %.2f lam %.2f' % best)
# profile likelihood over rho
prof = collections.defaultdict(lambda: -1e9)
for ll, m, rho, lam in grid:
    prof[rho] = max(prof[rho], ll)
print('profile loglik by rho:', ' '.join('%.2f:%.2f' % (r, prof[r] - best[0]) for r in sorted(prof)))
ci = [r for r in sorted(prof) if prof[r] - best[0] > -1.92]
print('approx 95%% CI for rho (profile, dLL>-1.92): [%.2f, %.2f]' % (min(ci), max(ci)))

# E1 alone: method of moments + bootstrap
pairs = [ys for ys, _ in data if len(ys) == 2]
def mom(pp):
    n = len(pp)
    m = sum(sum(y) for y in pp) / (2 * n)
    both = sum(1 for y in pp if all(y)) / n
    if m <= 0 or m >= 1:
        return None
    return max(0.0, min(1.0, (both - m * m) / (m * (1 - m))))
print('E1 pairs n', len(pairs), 'both/one/none', sum(all(y) for y in pairs), sum(sum(y) == 1 for y in pairs),
      sum(not any(y) for y in pairs), 'rho_MoM %.2f' % mom(pairs))
random.seed(1)
bs = [mom([random.choice(pairs) for _ in pairs]) for _ in range(4000)]
bs = sorted(x for x in bs if x is not None)
print('E1 bootstrap rho: median %.2f  90%% [%.2f, %.2f]' % (bs[len(bs) // 2], bs[int(.05 * len(bs))], bs[int(.95 * len(bs))]))

# cross-tab check at the MLE
ll, m, rho, lam = best
a, b = ab(m, rho)
Parc = E_poly(a, b, [0.0, 2 * lam, -lam * lam], 0)
Pboth = E_poly(a, b, [0.0, 0.0, 2 * lam, -lam * lam], 0)
print('fit: P(arc)=%.3f  P(ours|arc)=%.3f  P(ours|~arc)=%.3f' % (Parc, Pboth / Parc, (m - Pboth) / (1 - Parc)))
obs = collections.Counter()
for ys, arc in data:
    for y in ys:
        obs[(arc, y)] += 1
print('observed: P(arc)=%.3f  P(ours|arc)=%.3f  P(ours|~arc)=%.3f' % (
    (obs[(True, True)] + obs[(True, False)]) / sum(obs.values()),
    obs[(True, True)] / (obs[(True, True)] + obs[(True, False)]),
    obs[(False, True)] / (obs[(False, True)] + obs[(False, False)])))
def passk(m, rho, k):
    a, b = ab(m, rho)
    return 1 - Emom(a, b, 0, k)
print('implied pass@k (exact Beta) at m=%.2f:' % m)
for r in (0.02, 0.2, 0.4, 0.6, 0.8):
    print('  rho %.2f: ' % r + '  '.join('pass@%d %.3f' % (k, passk(m, r, k)) for k in (1, 2, 3, 4, 8)))
json.dump(dict(mle=dict(m=m, rho=rho, lam=lam), profile={str(r): prof[r] - best[0] for r in prof},
               ci95=[min(ci), max(ci)], e1_boot=[bs[int(.05 * len(bs))], bs[len(bs) // 2], bs[int(.95 * len(bs))]]),
          open('bm3_rho_fit.json', 'w'), indent=1)
