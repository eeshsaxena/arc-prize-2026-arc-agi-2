#!/usr/bin/env python3
"""routing-order step 11: potential of ONE Qwen request per multi-test task (all test inputs in one prompt) instead
of one per output. Counts, per half queue (T420), the multi-test tasks with >= 2 routed outputs, their tokens and
realized w-solves (per-output baseline), and the sibling outcome pattern; break-even for a joint request."""
import os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ['RO_QUIET'] = '1'
import ro4_sim as S
q = S.build_queue()
out = []
pr = lambda s: (print(s), out.append(s))
by = collections.defaultdict(list)
for it in q:
    by[it['task']].append(it)
for tier, pred in (('cand (v1-2)', lambda it: it['v'] > 0), ('no-cand', lambda it: it['v'] == 0)):
    multi = {t: [it for it in v if pred(it)] for t, v in by.items()}
    multi = {t: v for t, v in multi.items() if len(v) >= 2}
    n_out = sum(len(v) for v in multi.values())
    tok = sum(it['tok'] for v in multi.values() for it in v)
    val = sum(it['val'] for v in multi.values() for it in v)
    pat = collections.Counter(tuple(sorted(round(it['p'], 2) for it in v)) for v in multi.values())
    pr(f'{tier}: tasks with >= 2 routed siblings {len(multi)}, outputs {n_out}, tokens {tok / 1e6:.2f}M '
       f'({tok / S.HALF_TOK:.0%} of the half budget), per-output w-solves {val:.2f}; sibling p patterns {dict(pat)}')
    pr(f'   a joint request at 1.25x one trace would free {(tok - 1.25 * tok / (n_out / len(multi))) / 1e6:.2f}M tokens per half '
       f'if it kept the same w-solves; break-even quality = the freed tokens x the marginal value (ro7) must exceed any loss')
open(os.path.join(HERE, 'ro11_joint_potential_output.txt'), 'w').write('\n'.join(out))
