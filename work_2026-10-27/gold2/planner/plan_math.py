#!/usr/bin/env python3
"""GOLD2 planner arithmetic [M]. Run: python -X utf8 plan_math.py > plan_math_output.txt

(1) P(X1 CONTINUE) under the miner and data priors on q = FN/27B unconstrained ARC accuracy, using the paired
    solve model of verify-data/v4_decisive_gate.py and the truncation/token factors of verify-data/v2 (s = FN
    thinking-length ratio: s 1.25 -> trunc 0.82 tok 1.06; 1.5 -> 0.80 / 1.10; 1.6 -> 0.81 / 1.11).
(2) EV of X1 in public points = P(CONTINUE) x P(healthy scored FN draw by 11-01 | CONTINUE) x gain | CONTINUE.
(3) P(best public score > 36.25, the 10-27 20:06 top-100 line) from new draws of v7.3 / v7.4.
Inputs are cited in GOLD2_PLAN.md; nothing here is measured.
"""
import math, random

random.seed(11)
N, B = 48, 15


def paired_H(deep):
    target = min(0.95 * N, deep * B)
    a = min(0.95, 0.70 + 0.10 * (deep - 1))
    b = max(0.0, (target - a * B) / (N - B))
    return sum(random.random() < a for _ in range(B)) + sum(random.random() < b for _ in range(N - B))


S_TABLE = [(1.25, 0.82, 1.06), (1.5, 0.80, 1.10), (1.6, 0.81, 1.11)]


def p_continue(med, sig, s_mode, trials=40000):
    hits = 0
    for _ in range(trials):
        q = math.exp(random.gauss(math.log(med), sig))
        if s_mode == "card":
            _, tr, tok = random.choice(S_TABLE)
        else:                       # optimistic: FN thinks no longer than the 27B on ARC
            tr, tok = 1.0, 1.0
        deep = q * tr
        h = paired_H(deep)
        rho = (h / B) / tok
        hits += (h >= 23 and rho >= 1.40)
    return hits / trials


print("(1) P(X1 CONTINUE: H >= 23/48 and rho >= 1.40)")
priors = {"miner prior q LN(1.18, 0.21) [80%% 0.90-1.55]": (1.18, 0.212),
          "data prior  q LN(1.10, 0.20) [80%% 0.85-1.42]": (1.10, 0.200)}
pc = {}
for name, (m, s) in priors.items():
    for mode in ("card", "optimistic"):
        p = p_continue(m, s, mode)
        pc[(name, mode)] = p
        print("   %-46s thinking %-10s -> %.3f" % (name % (), mode, p))

print("\n(2) EV of X1 (public points vs the v7.3 plan)")
ship = [("Eesh OKs builder + work", 0.80), ("bundle + 550-800 lines by Fri", 0.85), ("stack works on Kaggle in <= 2 tries", 0.50),
        ("commit smoke >= 1.3x of 391 tok/s", 0.45), ("S2 calendar: scored by 11-01", 0.65), ("scored run healthy", 0.75)]
p_ship = 1.0
for n, p in ship:
    p_ship *= p
print("   P(healthy scored FN draw | CONTINUE) = %.3f  (%s)" % (p_ship, ", ".join("%s %.2f" % x for x in ship)))
# gain | CONTINUE: deep >= 1.5 and speed >= 1.3 -> bm4 raw about +5..+9 vs v7 (verify-data v5 / v2 corners),
# x0.6 haircut -> +3..+5.4, minus the TB inline commit v7.3 keeps and tabby cannot run (+0.43, FORGE/qb_engine)
for g in (2.5, 3.5, 5.0):
    lo = min(pc.values()) * p_ship * g
    hi = max(pc.values()) * p_ship * g
    print("   gain | CONTINUE %.1f pts -> EV %.3f .. %.3f pts" % (g, lo, hi))

print("\n(3) P(best public > 36.25) from k new scored draws, per-draw sd (FORGE sd 1.65 is NVARC's; our v7 draws were 34.72/34.86)")
line = 36.25
for label, mu in (("v7 (mean of 2 draws)", 34.79), ("v7.3 (+0.53)", 35.32), ("v7.4 (+0.98)", 35.77)):
    for sd in (0.8, 1.65):
        for k in (1, 2):
            p1 = 0.5 * math.erfc((line - mu) / (sd * math.sqrt(2)))
            print("   %-22s sd %.2f  k=%d -> %.2f" % (label, sd, k, 1 - (1 - p1) ** k))
print("   (public rank only; final standing is the private LB, where neither our scores nor the line are observable)")
