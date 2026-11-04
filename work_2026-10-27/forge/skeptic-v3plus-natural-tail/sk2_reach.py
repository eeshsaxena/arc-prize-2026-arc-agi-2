#!/usr/bin/env python3
"""Throughput multiplier (bm4 units; v7 realized = x0.88) at which E3' first admits a votes>=3 output
(a) into the sweep zone (last 12 in flight) and (b) as a fully budgeted output; plus tokens ahead of the v3+ tier."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'routing-order'))
sys.path.insert(0, HERE)
import ro4_sim as S
import importlib.util
spec = importlib.util.spec_from_file_location('sk1', os.path.join(HERE, 'sk1_e3prime_check.py'))
out = []
pr = lambda s='': (print(s), out.append(s))
# re-derive group/order without re-running sk1's prints: copy minimal pieces
def group(it):
    if it['v'] >= 3: return 'v3+'
    if it['v'] > 0: return 'cand'
    if it['n_test'] > 1: return 'v0 multi'
    return 'v0 nt1 long' if it['ptok'] >= 14000 else 'v0 nt1'
E3P = lambda x: ({'cand': 0, 'v0 nt1 long': 1, 'v0 nt1': 2, 'v3+': 3, 'v0 multi': 4}[group(x)], x['v'], x['ptok'])
qe = S.build_queue(extend_v3=True, extend_v4=True)
seq = sorted(qe, key=E3P)
ahead = 0.0
first = None
for i, it in enumerate(seq):
    if group(it) == 'v3+':
        first = i
        break
    ahead += it['tok']
n_ahead = first
# sweep zone = the 12 outputs after the budget runs out -> v3+ enters the sweep zone when budget >= tokens of the first (n_ahead-12) items
tok_cum = [0.0]
for it in seq:
    tok_cum.append(tok_cum[-1] + it['tok'])
x_sweep = tok_cum[n_ahead - S.SWEEP_N + 1] / S.HALF_TOK  # budget at which item n_ahead becomes the 12th swept (approx)
x_full = tok_cum[n_ahead + 1] / S.HALF_TOK
pr(f'E3\' queue: {n_ahead} outputs ahead of the first votes>=3 output, {ahead / 1e6:.2f}M completion tokens '
   f'(half budget {S.HALF_TOK / 1e6:.3f}M)')
pr(f'first v3+ output reaches the sweep zone at about x{x_sweep:.2f} (= +{(x_sweep / 0.88 - 1) * 100:.0f}% over v7 realized x0.88); '
   f'is fully budgeted at x{x_full:.2f} (= +{(x_full / 0.88 - 1) * 100:.0f}%)')
v3 = [it for it in seq if group(it) == 'v3+']
pr(f'v3+ tier: {len(v3)} outputs, {sum(it["tok"] for it in v3) / 1e6:.2f}M tokens = {sum(it["tok"] for it in v3) / S.HALF_TOK:.2f} x half budget; '
   f'first 10 in order: ' + ', '.join(f'{it["k"]}(v{it["v"]},{it["nv"]},{"a2only" if it["a2_only"] else ""})' for it in v3[:10]))
open(os.path.join(HERE, 'sk2_reach_output.txt'), 'w').write('\n'.join(out))
