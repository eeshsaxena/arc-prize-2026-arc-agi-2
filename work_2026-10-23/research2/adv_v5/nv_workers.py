"""Discrete worker-queue check of the NVARC keep fractions: hidden set (~240 tasks, 4 L4 workers) ~ eval2 (120 tasks)
on 2 workers with the Kaggle dev120 per-task seconds, cheap-first proxy order; a task counts only if it COMPLETES by
(S - 5) minutes. Also 4 workers at half the clock (same load per worker)."""
import io, contextlib, heapq, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import nv_boot as NB
def keep(tasks, lab, S, workers=2, scale=1.0):
    order = sorted(tasks, key=lambda t: NB.ew[t])
    free = [0.0] * workers; heapq.heapify(free); num = 0
    cut = (S - 5) * 60 * scale
    for t in order:
        st = heapq.heappop(free); en = st + NB.sec[t]; heapq.heappush(free, en)
        if en <= cut: num += lab[t]
    return num / sum(lab[t] for t in order)
for name, lab in (('V100', NB.labV), ('Kaggle', NB.labK)):
    for w, sc in ((2, 1.0), (4, 0.5)):
        k = {S: keep(NB.tasks, lab, S, w, sc) for S in (330, 420)}
        print(f'{name:6s} workers {w} clock x{sc}: keep330 {k[330]:.3f} keep420 {k[420]:.3f} -> gain {28.98*(k[420]-k[330]):.2f} pts')
rng = random.Random(5); ds = []
for i in range(3000):
    s = [rng.choice(NB.tasks) for _ in NB.tasks]; L = NB.labK if rng.random() < .5 else NB.labV
    ds.append(28.98 * (keep(s, L, 420) - keep(s, L, 330)))
ds.sort(); q = lambda p: ds[int(p * (len(ds) - 1))]
print(f'bootstrap (2 workers, mixed labels): mean {sum(ds)/len(ds):.2f} 10% {q(.1):.2f} 50% {q(.5):.2f} 90% {q(.9):.2f} P(<1) {sum(d<1 for d in ds)/len(ds):.2f}')
