# Rough test-retest of Qwen3.8 solves: our G2 (1 forced-commit sample, 45K cap, per output) vs arcprize.org
# published xhigh per-task result for the same model on the same eval2 tasks (different harness, pass@2 per task).
# High agreement beyond chance => solves are task-determined => run-to-run sd < binomial(avg rate) sd used in model_v4h.
import json, sys
g2 = [json.loads(l) for l in open(sys.argv[1])]
ap = json.load(open(sys.argv[2]))['alibaba-qwen3-8-27b']
a = b = c = d = 0
for r in g2:
    t = r['key'].rsplit('_', 1)[0]
    if t not in ap:
        continue
    x = bool(r.get('correct')); y = bool(ap[t].get('xhigh'))
    if x and y: a += 1
    elif x and not y: b += 1
    elif y and not x: c += 1
    else: d += 1
n = a + b + c + d
print(f'n {n}  G2&AP {a}  G2 only {b}  AP only {c}  neither {d}')
pg = (a + b) / n; pa = (a + c) / n
print(f'P(G2 solve) {pg:.2f}  P(AP solve) {pa:.2f}  P(G2 | AP) {a/max(1,a+c):.2f}  P(G2 | not AP) {b/max(1,b+d):.2f}')
phi = (a * d - b * c) / ((a + b) * (c + d) * (a + c) * (b + d)) ** 0.5
print(f'phi correlation {phi:.2f}')
