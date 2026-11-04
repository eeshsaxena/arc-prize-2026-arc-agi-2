#!/usr/bin/env python3
"""Wildcard W3: what an S2-only lever is worth to the final score (Kaggle scores the better of the 2 picks).

Picks = {S1, S2}. S1 = a v7.4 draw. S2 = either another v7.4 draw, or v7.4 + lever (per-draw gain d).
Draw noise: iid normal, sd sigma (public draws of v7-like configs: 34.44 / 34.72 / 34.86, sd 0.21).
Gain on E[max] = E[max(0, Z + d)] - E[max(0, Z)], Z ~ N(0, 2 sigma^2). Also the break-even P(defect): if the lever's
S2 draw turns out unhealthy, the picks fall back to {S1, v7 draw 2} and the max-of-2 bonus of a second v7.4 draw
(sigma / sqrt(pi)) is lost (v7 draw 2 is ~0.53+R below v7.4's mean, so that hedge is worth less; ignored = generous).
Usage: python -I w3_s2_factor.py"""
import math

phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))


def gain(d, sigma):
    s = sigma * math.sqrt(2)
    return d * Phi(d / s) + s * phi(d / s) - s * phi(0)


for sigma in (0.21, 0.5, 1.0):
    bonus = sigma / math.sqrt(math.pi)
    print(f"sigma {sigma:4.2f}: max-of-2 bonus of a 2nd draw {bonus:.3f}")
    for d in (0.03, 0.1, 0.3, 0.5):
        g = gain(d, sigma)
        print(f"   d {d:4.2f}: E[max] gain {g:.3f} ({g / d:.2f}x d); break-even P(unhealthy S2) ~ {g / (g + bonus):.2f}")
