#!/usr/bin/env python3
"""budget_math step 6: what would have to be true to reach a 40 / 45 expected public score?

Scans a Qwen efficiency multiplier e on top of the v5 design (true 60K cap, rv3, sweep 12) with T_switch re-optimised,
in three readings of "e x solves per token":
  DEEP   each sample solves e x as often at the same token cost (p_mult = e, capped at p_cap)       -> better harness/prompt
  CHEAP  each sample costs 1/e the tokens at the same solve rate (tok_mult = 1/e, refill on)        -> early stopping/compaction
  FAST   e x throughput (r_mult = e, refill on: once the routed queue is covered, extra samples go to outputs, Beta rho)
and for pure Qwen (no NVARC) as the reference for the 45-88 band. Also translates measured candidate levers
(abort-if-no-progress from research2/trace_mining, early-stop, size routing) into points."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bm4_designs as D  # noqa: E402

V5 = dict(cap=61440, rv=3, sweep_margin=12)
TS = (240, 270, 300, 330, 360, 390, 420, 450, 480, 510)


def best_T(alpha=None, **kw):
    best = None
    for S in TS:
        r = D.run(alpha=alpha, S=S, **dict(V5, **kw))
        if best is None or r['E'] > best[1]['E']:
            best = (S, r)
    return best


def scan(mode, e, alpha=None, pure=False, cap=61440):
    kw = {}
    if mode == 'DEEP':
        kw = dict(p_mult=e)
    elif mode == 'CHEAP':
        kw = dict(tok_mult=1 / e, refill=True)
    elif mode == 'FAST':
        kw = dict(r_mult=e, refill=True)
    if pure:
        return 0, D.run(alpha=alpha, S=0, cap=cap, rv=3, sweep_margin=12, **kw)
    return best_T(alpha=alpha, cap=cap, **kw)


def solve_e(mode, target, alpha=None, pure=False):
    lo, hi = 1.0, 6.0
    if scan(mode, hi, alpha, pure)[1]['E'] < target:
        return None
    if scan(mode, lo, alpha, pure)[1]['E'] >= target:
        return 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if scan(mode, mid, alpha, pure)[1]['E'] >= target:
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == '__main__':
    out = {}
    print(f'alpha calibrated {D.ALPHA:.3f}')
    for alpha, lab in ((None, 'alpha=cal'), (1.0, 'alpha=1.0')):
        print(f'\n=== E vs efficiency multiplier e ({lab}); best T_switch in brackets ===')
        print('   e   ' + '  '.join(f'{m:>16s}' for m in ('DEEP', 'CHEAP', 'FAST', 'pure DEEP', 'pure FAST')))
        for e in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
            row = []
            for mode, pure in (('DEEP', False), ('CHEAP', False), ('FAST', False), ('DEEP', True), ('FAST', True)):
                S, r = scan(mode, e, alpha, pure)
                row.append(f'{r["E"]:6.2f} [T{S:3d}] q{r["q"]:5.1f}' if not pure else f'{r["E"]:6.2f} q{r["q"]:5.1f}     ')
                out[f'{lab}|{mode}|pure={pure}|e={e}'] = dict(T=S, **r)
            print(f'  {e:4.2f} ' + '  '.join(row))
        for tgt in (40, 45):
            sol = {f'{m}{"(pure)" if p else ""}': solve_e(m, tgt, alpha, p)
                   for m, p in (('DEEP', False), ('CHEAP', False), ('FAST', False), ('DEEP', True), ('FAST', True))}
            print(f'  e needed for E >= {tgt}: ' + ', '.join(f'{k} {"x%.2f" % v if v else ">6 (unreachable)"}' for k, v in sol.items()))
            out[f'{lab}|need{tgt}'] = sol
    # what the e means in Qwen solves
    print('\n=== hidden-set Qwen output-solves (both halves, raw p-sum x alpha) at the best T for DEEP e ===')
    for e in (1.0, 1.5, 2.0, 3.0):
        S, r = scan('DEEP', e)
        print(f'  e {e:3.1f}: T{S} Qwen solves ~{r["qwen_solves_both_halves"] * D.ALPHA:5.1f} of {2 * r["queue_half"]} routed, '
              f'nv {r["nv"]:.1f} q {r["q"]:.1f} E {r["E"]:.1f}')
    # measured candidate levers translated (v5 base, T420)
    print('\n=== candidate levers on the v5 base (T420, 60K, rv3) ===')
    base = D.run(S=420, **V5)
    es = json.load(open(os.path.join(HERE, 'bm5_early_stop.json')))
    lev = {
        'v5 base': {},
        '(c) early stop on first stable grid K=2 (bm5, 60K replay)': dict(p_mult=es['stable_k2']['p_mult'], tok_mult=es['stable_k2']['tok_mult']),
        '(c) early stop K=3': dict(p_mult=es['stable_k3']['p_mult'], tok_mult=es['stable_k3']['tok_mult']),
        '(c) ORACLE stop at first gold write (upper bound)': dict(p_mult=1.0, tok_mult=es['oracle_gold']['tok_mult']),
        'trace_mining abort@32K M=1 (all48: 14/15 solves, 78.3% tokens)': dict(p_mult=14 / 15, tok_mult=2.050 / 2.617),
        'trace_mining abort@32K M=3 (15/15, 73.1% tokens; selected rule, optimistic)': dict(p_mult=1.0, tok_mult=1.912 / 2.617),
        'trace_mining abort@32K M=1 on routable v<4 (10/11, 1.893/2.461M)': dict(p_mult=10 / 11, tok_mult=1.893 / 2.461),
        'no forced-commit re-prefill tax (in-request </think>, +17% eff. tokens)': dict(r_mult=1.17),
        'throughput +25% (e.g. faster spec-decode)': dict(r_mult=1.25),
        'size-aware routing, +15% solves/token on covered outputs (assumed)': dict(p_mult=1.15),
    }
    for name, kw in lev.items():
        r = D.run(S=420, **dict(V5, **kw))
        print(f'  {name:78s} E {r["E"]:6.2f} ({r["E"] - base["E"]:+5.2f})  q {r["q"]:5.2f}')
        out['lever|' + name] = r
    json.dump(out, open(os.path.join(HERE, 'bm6_requirements_output.json'), 'w'), indent=1)
