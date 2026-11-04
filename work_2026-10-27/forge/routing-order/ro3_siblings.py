#!/usr/bin/env python3
"""routing-order step 3: outputs of the same task (siblings). Per-task scoring gives each output w = 1/n_test,
so v7's order (which ignores w) spends a full trace on a half-task. How correlated are sibling outcomes, and
does a sibling's FINISH MODE (natural vs forced; known at runtime) predict the other sibling's outcome?
Uses 61K traces (G2c + holdout) and, separately, G2 45K traces."""
import json, os, collections, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'ro1_table.json')))
out = []
for qk, name in (('q61', '61K (G2c+holdout)'), ('q45', 'G2 45K')):
    by = collections.defaultdict(list)
    for r in T:
        if qk in r:
            by[r['task']].append(r)
    pairs = [(a, b) for rs in by.values() if len(rs) >= 2 for a, b in itertools.permutations(rs, 2)]
    tasks2 = [rs for rs in by.values() if len(rs) >= 2]
    conc = collections.Counter(tuple(sorted(x[qk]['correct'] for x in rs)) for rs in tasks2)
    out.append(f'\n== {name}: tasks with >=2 traced siblings {len(tasks2)}; outcome patterns {dict(conc)}')
    # P(B correct | A mode, A correct)
    c = collections.defaultdict(lambda: [0, 0, 0])
    for a, b in pairs:
        key = (a[qk]['mode'] == 'natural', a[qk]['correct'])
        c[key][0] += 1
        c[key][1] += b[qk]['correct']
        c[key][2] += b[qk]['s1'] + b[qk]['s2']
    for key in sorted(c):
        n, k, tok = c[key]
        out.append(f'  sibling A natural={key[0]!s:5s} A correct={key[1]!s:5s}: ordered pairs {n:3d}  P(B correct) {k / n:5.2f}'
                   f'  B tokens {tok / n / 1e3:5.1f}K')
    cm = collections.defaultdict(lambda: [0, 0])
    for a, b in pairs:
        cm[a[qk]['mode'] == 'natural'][0] += 1
        cm[a[qk]['mode'] == 'natural'][1] += b[qk]['correct']
    for key in sorted(cm):
        n, k = cm[key]
        out.append(f'  by A finish only: A natural={key!s:5s}: pairs {n:3d}  P(B correct) {k / n:5.2f}')
    single = [r for rs in by.values() for r in rs if r['n_test'] == 1]
    multi = [r for rs in by.values() for r in rs if r['n_test'] >= 2]
    out.append(f'  base rates: n_test=1 {sum(r[qk]["correct"] for r in single)}/{len(single)}; '
               f'n_test>=2 {sum(r[qk]["correct"] for r in multi)}/{len(multi)}')
    # natural-finish precision
    nat = [r for rs in by.values() for r in rs if r[qk]['mode'] == 'natural']
    frc = [r for rs in by.values() for r in rs if r[qk]['mode'] != 'natural']
    out.append(f'  precision: natural {sum(r[qk]["correct"] for r in nat)}/{len(nat)}, forced {sum(r[qk]["correct"] for r in frc)}/{len(frc)}')
# all multi-test tasks in eval2 and in the routed tiers
tasks = collections.defaultdict(list)
for r in T:
    tasks[r['task']].append(r)
nt = collections.Counter(len(v) for v in tasks.values())
out.append(f'\neval2 tasks by n_test: {dict(nt)}; outputs in multi-test tasks: {sum(len(v) for v in tasks.values() if len(v) > 1)} of {len(T)}')
low = [r for r in T if r['votes'] in (1, 2) and r['nv'] != 'solved']
out.append(f'low-vote (1-2) NVARC-failed outputs: {len(low)}, of which in multi-test tasks {sum(r["n_test"] > 1 for r in low)}')
bl = [r for r in T if r['votes'] == 0]
out.append(f'no-candidate outputs: {len(bl)}, of which in multi-test tasks {sum(r["n_test"] > 1 for r in bl)}')
# siblings both in the low-vote queue
both = [rs for rs in tasks.values() if len(rs) > 1 and sum(1 for r in rs if r['votes'] < 3) >= 2]
out.append(f'multi-test tasks with >=2 outputs routed (votes<3): {len(both)} tasks, {sum(sum(1 for r in rs if r["votes"] < 3) for rs in both)} outputs')
txt = '\n'.join(out)
print(txt)
open(os.path.join(HERE, 'ro3_siblings_output.txt'), 'w').write(txt)
