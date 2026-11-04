"""Probabilities behind the addendum's section 5 verdict (normal approximations).
Mean uncertainty sd 1.8 (adv_v5/adv_tswitch spread), single-draw sd 2.45 (plan section 6).
Code-commit (CC): passes its gate with p 0.15, then adds +2.0 (shrunk) to the mean."""
import math, random
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
SD_MEAN, SD_DRAW = 1.8, 2.45
out = []
for name, mu in (("v5 (version 5, ready)", 34.5), ("v6 = v5 + abort + storage", 34.9)):
    for cc in (False, True):
        mix = [(1.0, mu)] if not cc else [(0.85, mu), (0.15, mu + 2.0)]
        pm = lambda t: sum(w * (1 - Phi((t - m) / SD_MEAN)) for w, m in mix)
        sd = math.hypot(SD_MEAN, SD_DRAW)
        pd = lambda t: sum(w * (1 - Phi((t - m) / sd)) for w, m in mix)
        out.append(f"{name}{' + CC gate' if cc else ''}: P(true mean>=36) {pm(36):.2f} >=38 {pm(38):.2f} >=40 {pm(40):.3f} | "
                   f"P(one draw>=36) {pd(36):.2f} >=38 {pd(38):.2f} >=40 {pd(40):.3f}")
# E[max of k draws] for v6 mean (Monte Carlo, shared mean uncertainty)
rng = random.Random(0)
for k in (1, 2, 3, 4):
    s = 0
    for _ in range(200000):
        m = rng.gauss(34.9, SD_MEAN)
        s += max(rng.gauss(m, SD_DRAW) for _ in range(k))
    out.append(f"E[max public of {k} v6 draws] = {s / 200000:.2f}")
print("\n".join(out)); open("verdict_probs_output.txt", "w").write("\n".join(out) + "\n")
