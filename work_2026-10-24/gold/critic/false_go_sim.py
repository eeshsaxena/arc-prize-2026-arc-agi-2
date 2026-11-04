"""P(HYBRID-GO | harness no better than direct per DET), with and without the baseline's own sampling noise.
Paired outputs n=48, observed baseline 15/48 at DET 3.07M. GO requires H/DET_H >= 1.25 * 15/3.07M and H >= 15."""
import random
random.seed(1)
N, B, DB = 48, 15, 3.07
def go(H, D):
    return H >= 15 and (H / D) >= 1.25 * B / DB
for D in (2.5, 3.07, 3.6):
    for label, prior in (("baseline fixed at 15/48", False), ("baseline rate ~ Beta(15.5,33.5)", True)):
        hits = 0
        T = 200000
        for _ in range(T):
            p = random.betavariate(15.5, 33.5) if prior else B / N
            q = min(0.95, p * D / DB)  # harness exactly as efficient per DET as direct
            H = sum(random.random() < q for _ in range(N))
            hits += go(H, D)
        print("DET_H %.2fM, %s: P(false HYBRID-GO) = %.3f" % (D, label, hits / T))
