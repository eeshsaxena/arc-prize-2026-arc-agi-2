"""Leave-one-out cross-validation of the abort-if-no-progress rule (exact token positions).
Net value of a rule on a trace = (solved_policy - solved_base) + lam * (tokens_base - tokens_policy),
lam = marginal solves per token of the reinvested budget. Rule grid: c0 in {24K,32K,40K}, M in {1,2,3,5}, + no-abort."""
import json, math, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "abort_inputs_exact.json")))
RULES = [None] + [(c0, M) for c0 in (24576, 32768, 40960) for M in (1, 2, 3, 5)]
out = []
P = lambda *a: (out.append(" ".join(map(str, a))), print(*a))

def apply(x, rule):
    if rule is None:
        return x["ok60"], x["t60"], False
    c0, M = rule
    c = x[f"c{c0}"]
    if c["kind"] == "nat" or c["newrows"] >= M:
        return x["ok60"], x["t60"], False
    return c["ok"], c["t"], True

def net(xs, rule, lam):
    s = 0.0
    for x in xs:
        ok, t, _ = apply(x, rule)
        s += (ok - x["ok60"]) + lam * (x["t60"] - t)
    return s

for lam_m in (2.3, 4.5, 5.73, 7.0):
    lam = lam_m / 1e6
    P(f"\n=== lam = {lam_m}/1M (marginal solves per reinvested token)")
    for rule in RULES:
        ab = [x for x in D if apply(x, rule)[2]]
        if rule is None:
            continue
        P(f"  in-sample {rule[0]//1024}K M={rule[1]}: aborts {len(ab):2d}, lost {sum(x['ok60'] and not apply(x, rule)[0] for x in D)}, "
          f"gained {sum(apply(x, rule)[0] and not x['ok60'] for x in D)}, tokens saved {sum(x['t60'] - apply(x, rule)[1] for x in D)/1e6:.3f}M, net {net(D, rule, lam):+.2f} solves / 48")
    # LOO: choose rule on 47, apply to held-out
    tot, picks = 0.0, {}
    for i, x in enumerate(D):
        rest = D[:i] + D[i + 1:]
        best = max(RULES, key=lambda r: (round(net(rest, r, lam), 9), -(0 if r is None else 1)))
        picks[best] = picks.get(best, 0) + 1
        tot += net([x], best, lam)
    P(f"  LOO net {tot:+.2f} solves per 48 outputs (= {100*tot/15:+.0f}% of the 15 baseline solves); rules picked {{{', '.join(('none' if r is None else f'{r[0]//1024}K/M{r[1]}') + ':' + str(n) for r, n in picks.items())}}}")
    # fixed pre-registered rule 32K/M1, bootstrap of the net
    rng = random.Random(1)
    bs = sorted(net([D[rng.randrange(48)] for _ in D], (32768, 1), lam) for _ in range(4000))
    P(f"  fixed 32K/M1 net {net(D, (32768, 1), lam):+.2f}, bootstrap 5/50/95% [{bs[200]:+.2f}, {bs[2000]:+.2f}, {bs[3800]:+.2f}], P(net<0) {sum(b < 0 for b in bs)/4000:.2f}")

# break-even false-abort rate for 32K/M1
ab = [x for x in D if apply(x, (32768, 1))[2]]
saved = sum(x["t60"] - x["c32768"]["t"] for x in ab) / len(ab)
P(f"\n32K/M1: {len(ab)} aborts, mean tokens saved per abort {saved:,.0f}; observed would-have-solved {sum(x['ok60'] for x in ab)}/{len(ab)}")
for lam_m in (2.3, 4.5, 5.73, 7.0):
    be = saved * lam_m / 1e6
    # Jeffreys posterior Beta(k+.5, n-k+.5) tail P(p > be) by numeric integration
    k, n = sum(x["ok60"] for x in ab), len(ab)
    a, b = k + 0.5, n - k + 0.5
    grid = [i / 20000 for i in range(1, 20000)]
    w = [p ** (a - 1) * (1 - p) ** (b - 1) for p in grid]
    tail = sum(wi for p, wi in zip(grid, w) if p > be) / sum(w)
    P(f"  lam {lam_m}/1M: break-even P(solve | abort fires) = {be:.3f}; posterior P(true rate > break-even) = {tail:.2f}")
# subset view by votes
for name, f in (("votes>=1 & <4", lambda x: 1 <= x["votes"] < 4), ("votes0", lambda x: x["votes"] == 0), ("votes>=4", lambda x: x["votes"] >= 4)):
    S = [x for x in D if f(x)]
    abS = [x for x in S if apply(x, (32768, 1))[2]]
    P(f"  subset {name}: n {len(S)}, aborts {len(abS)}, would-have-solved {sum(x['ok60'] for x in abS)}, base solves {sum(x['ok60'] for x in S)}")
open(os.path.join(HERE, "abort_cv_output.txt"), "w").write("\n".join(out) + "\n")
