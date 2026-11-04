"""skeptic-half-cost-nvarc, step 5: EV of the lever AS STATED (T_switch ~260) and of the model-optimal re-target
(T_switch 420, NVARC covers the whole hidden set) under a prior on q and r. dE is linear in q:
dE(q) = dE(q=1) - (1 - q) * NV(S); dE(q=1), NV(S) read from hc2_ev_output.txt (24 seeds, haircut 0.6 on Qwen).
Prior: q ~ N(0.95, 0.035) clipped [0.85, 1.0] (sonic paired coverage 12 vs 11 outputs, per-view 0.96x; adam99
TTT-only 28.06 -> 27.22; unmeasured 8-view selection loss); r uniform {0.61, 0.654, 0.70} (hc1)."""
import random, re, statistics as st
L = open('hc2_ev_output.txt', encoding='utf-8').read().split('\n')
tab = {}; eng = None; r = rv = None
for l in L:
    m = re.match(r'===== (.*?):', l)
    if m: eng = 'PC' if 'PC' in m.group(1) else 'v7'
    m = re.match(r'\s+r ([0-9.]+) rv(\d)@8views', l)
    if m: r, rv = float(m.group(1)), int(m.group(2))
    m = re.match(r'\s+S(\d+): NVARC\(q=1\) ([0-9.]+) .*q1.00:([+-][0-9.]+) \|', l)
    if m: tab[(eng, r, rv, int(m.group(1)))] = (float(m.group(2)), float(m.group(3)))
random.seed(3)
for eng in ('v7', 'PC'):
    for S in (260, 300, 420):
        for rvsel in (2, 3, 'best'):
            xs = []
            for _ in range(20000):
                q = min(1.0, max(0.85, random.gauss(0.95, 0.035))); rr = random.choice((0.61, 0.654, 0.7))
                cands = [2, 3] if rvsel == 'best' else [rvsel]
                xs.append(max(tab[(eng, rr, c, S)][1] - (1 - q) * tab[(eng, rr, c, S)][0] for c in cands))
            xs.sort()
            print(f'{eng:3s} S{S} rv{rvsel}: E[dE] {st.mean(xs):+.2f}  10% {xs[2000]:+.2f}  90% {xs[18000]:+.2f}  P(dE>0.2) {sum(x > 0.2 for x in xs) / len(xs):.2f}')
