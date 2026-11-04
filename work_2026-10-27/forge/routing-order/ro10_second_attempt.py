#!/usr/bin/env python3
"""routing-order step 10: is a SECOND Qwen sample worth it when throughput rises? Uses the 68 outputs with two
independent samples (G2 45K + a 61K trace): P(2nd sample correct | 1st sample class), by tier, plus tokens of the 2nd.
Value per 1M tokens of a 2nd sample = w * P(2nd correct AND 1st wrong) / tokens (only a no-candidate output has a free
attempt_2; on a low-vote output the 2nd grid would have to displace NVARC's attempt_1)."""
import json, os, collections
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'ro1_table.json')))
out = []
pr = lambda s: (print(s), out.append(s))
c = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
for r in T:
    if 'q61' in r and 'q45' in r:
        a, b = r['q45'], r['q61']
        tier = 'v0' if r['votes'] == 0 else ('v1-2' if r['votes'] < 3 else 'v3+')
        for first, second in ((a, b), (b, a)):   # both directions: either sample as the 1st
            k = (tier, first['mode'] == 'natural', first['correct'])
            c[k][0] += 1; c[k][1] += second['correct']; c[k][2] += second['s1'] + second['s2']; c[k][3] += r['w']
for k in sorted(c):
    n, ok, tok, w = c[k]
    gain = 0 if k[2] else ok / n
    pr(f'{k[0]:5s} 1st natural={k[1]!s:5s} 1st correct={k[2]!s:5s}: n {n:3d} P(2nd correct) {ok / n:.2f}  2nd tokens {tok / n / 1e3:4.1f}K'
       f'  value of a 2nd sample {w / n * gain / (tok / n) * 1e6:5.2f} w-solves per 1M tok')
pr('compare (ro7 SMOOTH, per 1M tokens): v0 nt1 long 10.49, cand 5.29, v0 nt1 5.24, v3+ natural-only 2.78, v0 multi 1.10')
open(os.path.join(HERE, 'ro10_second_attempt_output.txt'), 'w').write('\n'.join(out))
