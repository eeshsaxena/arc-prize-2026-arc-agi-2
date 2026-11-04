#!/usr/bin/env python3
"""budget_math step 5: counterfactual early-stopping policies replayed on the 48 G2c traces (60K cap).
Policy 'stable_kN': stop the request the moment a causal-filter candidate grid is written for the N-th time and
answer with it (no forced commit needed). Policy 'oracle_gold': stop at the first write of the GOLD grid
(not implementable; upper bound on what any stop rule can save on solved traces). Tokens = completion tokens."""
import json
S = json.load(open('bm1_trace_stats.json'))
base_sol = sum(s['correct'] for s in S)
base_tok = sum(s['tokens'] for s in S)
print(f'baseline 60K: {base_sol}/48 solved, {base_tok:,} tokens, {1e6 * base_sol / base_tok:.2f} solves/1M')
res = {}
for pol in ('stable_k2', 'stable_k3', 'oracle_gold'):
    sol = tok = lost = won = fired = 0
    for s in S:
        if pol == 'oracle_gold':
            ev = (s['first_correct_tok'], True) if s['first_correct_tok'] else None
        else:
            ev = s[pol]
        if ev and ev[0] < s['stage1']:
            fired += 1
            c = ev[1]
            t = ev[0] + 50          # answer already written; ~50 tokens to close
            lost += (s['correct'] and not c)
            won += (c and not s['correct'])
        else:
            c, t = s['correct'], s['tokens']
        sol += c
        tok += t
    res[pol] = dict(solved=sol, tokens=tok, fired=fired, lost=lost, won=won,
                    p_mult=sol / base_sol, tok_mult=tok / base_tok, eff_mult=(sol / tok) / (base_sol / base_tok))
    print(f'{pol:12s}: fires {fired:2d}, solved {sol:2d}/48 (lost {lost}, won {won}), tokens {tok:,} '
          f'({100 * tok / base_tok:.1f}%), solves/1M {1e6 * sol / tok:.2f} = x{res[pol]["eff_mult"]:.2f}')
json.dump(res, open('bm5_early_stop.json', 'w'), indent=1)
