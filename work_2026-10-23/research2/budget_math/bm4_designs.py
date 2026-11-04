#!/usr/bin/env python3
"""budget_math step 4: token-budget model of Qwen harness designs for the NVARC + Qwen3.8 hybrid.

Re-uses the round-1 eval2-as-public-half machinery (research/own_results/model_v4h.py: 120 tasks / 172 outputs,
NVARC cheap-first time map, per-output NVARC status/votes/a1) and replaces its Qwen part with a design-aware one:
  * per-tier single-sample solve rates at a 45,056 cap from G2 (98 NVARC-failed eval2 outputs)    [V]
  * cap curve g(c) = single-sample solve rate vs think cap from the G2c truncation replays (48)    [V]
  * tokens/output vs cap from G2c replays (completion = think + commit)                            [V]
  * sample-to-sample correlation rho (Beta ICC) from bm3_rho_fit (MLE 0.40, CI 0.25-0.55; pairs 0.8) [V fit]
  * throughput R(c): R45 = 385 tok/s effective (rental G2 long-run 398 excl. drain, Kaggle commit decode
    545->437 tok/s over 5K->20K ctx, Kaggle commit average 341 incl. sync commit wave + drain); context and
    forced-commit re-prefill tax give R(c)/R45 = 1.07 (16K) 1.055 (24K) 1.03 (32K) 1.0 (45K) 0.91 (60K @ 81,920) [M]
Points: one public half = 120 tasks; Qwen gain per output = task weight x P(solve); NVARC a2-only solves that a
Qwen grid would overwrite are charged as losses. E = NVARC part + alpha * Qwen part; alpha calibrated so the v3
config (T330, 45K, rv4) has E = 33.0 (the endgame plan's posterior mean; observed draw 31.53)."""
import importlib.util, json, math, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'm4h', 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results/model_v4h.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
OUT = M.OUT

# ---------------------------------------------------------------- measured inputs
# G2c cap curve (48 outputs): cap -> (solve rate, mean completion tokens)            [V g2c_analyze.py]
CURVE = {16384: (0.087, 17_600),  # [M] extrapolated: 2/48 natural-correct <=16K + 4.7% forced lottery on the rest
         24576: (0.125, 25_466), 32768: (0.1875, 32_738), 40960: (0.1875, 39_484),
         45056: (0.219, 42_951),   # interpolated 40,960..49,152 for the curve; tokens = G2 measured 42,951
         49152: (0.25, 46_068), 55296: (0.255, 50_473), 61440: (0.3125, 54_528)}
RREL = {16384: 1.07, 24576: 1.055, 32768: 1.03, 40960: 1.01, 45056: 1.0, 49152: 0.99, 55296: 0.97, 61440: 0.91}
# G2 per-tier single-sample rates at 45,056                                               [V a1_output.txt]
P45 = dict(low=16 / 49,    # NVARC candidate with 1-3 votes (8/17, 7/27, 1/5)
           high=3 / 10,    # NVARC wrong with >= 4 votes (G2: 5:1/3, 7:1/1, 8:1/1, 4:0/2, 6:0/1, 10:0/2)
           blank=7 / 39,   # reached, NVARC produced nothing
           unr=0.17,       # task NVARC never reached (round-1 model value; G2 blank tier is the closest proxy)
           solved=0.33)    # outputs NVARC solves (only matters for pure Qwen / route-all)

BASE = dict(S=330, cap=45056, k=1, rv=4, R45=385.0, sweep_margin=8, handoff=14, ramp=3, conc=24, sweep_frac=0.5,
            rho=0.40, sel=0.85, p_mult=1.0, tok_mult=1.0, r_mult=1.0, second_nocand=False, rv_all=False,
            nv_mean=28.98, gamma=0.70, p_cap=0.90, tiers=None, refill=False)


def ab(m, rho):
    m = min(max(m, 1e-6), 1 - 1e-6)
    s = 1 / max(rho, 1e-6) - 1
    return m * s, (1 - m) * s


def pass_at(m, rho, k):
    """P(at least one of k samples correct), p_i ~ Beta(mean m, ICC rho); exact Beta function ratio."""
    if k <= 1 or m <= 0:
        return m
    a, b = ab(m, rho)
    return 1 - math.exp(math.lgamma(b + k) + math.lgamma(a + b) - math.lgamma(b) - math.lgamma(a + b + k))


def budget_tokens(P):
    gen_min = (720 - 10 - P['sweep_margin']) - (P['S'] + P['handoff']) - P['ramp']
    R = P['R45'] * RREL[P['cap']] * P['r_mult']
    return max(0.0, gen_min) * 60 * R, gen_min, R


def nv_part(P):
    tm = M.time_frac_map(P['gamma'])
    f_time = max(0.0, min(1.0, (P['S'] - 5) / 640)) if P['S'] > 0 else 0.0
    nvo = lambda o: 1.0 if o['st'] == 'solved' else (0.06 if o['st'] == 'blank' else 0.0)
    full = sum(o['w'] * nvo(o) for o in OUT)
    reached = {o['k']: (P['S'] > 0 and tm[o['t']] <= f_time + 1e-9) for o in OUT}
    cut = sum(o['w'] * nvo(o) for o in OUT if reached[o['k']])
    return P['nv_mean'] * cut / full, reached


def qwen_part(P, reached):
    """Qwen points (one public half, alpha = 1) for design P.
    Pass 1 walks the routed queue in harness order (tier, votes, prompt length) giving each output k samples;
    if the budget outlasts the queue and P['refill'], further passes add one sample per output (Beta pass@j).
    In-flight requests at the sweep (conc/2 per half) are force-committed: worth sweep_frac of ONE sample."""
    g = CURVE[P['cap']][0] / CURVE[45056][0]
    tok1 = CURVE[P['cap']][1] * P['tok_mult']
    tokens, gen_min, R = budget_tokens(P)
    half = tokens / 2
    q = []
    for o in OUT:
        r = reached[o['k']]
        v = o['v'] if r else 0
        if P['S'] == 0:                                  # pure Qwen: every output, NVARC absent
            tier, key = 1, ('solved' if o['st'] == 'solved' else ('low' if o['st'] == 'failed' and v < 4 else
                                                                  ('high' if o['st'] == 'failed' else 'blank')))
        elif v >= P['rv'] and not P['rv_all']:
            continue
        elif v > 0:
            tier, key = 0, ('low' if v < 4 else 'high')
        else:
            tier, key = 1, ('blank' if r else 'unr')
        nv_solved = r and o['st'] == 'solved'
        if P['tiers'] is not None and key not in P['tiers']:
            continue
        q.append((tier, v, o['pl'], o, key, nv_solved, r))
    q.sort(key=lambda x: (x[0], x[1], x[2]))

    def value(p1, slots, j):
        if j <= 0:
            return 0.0
        if slots == 2:
            return pass_at(p1, P['rho'], j)            # Qwen grids fill attempt_1 and attempt_2
        return p1 if j == 1 else pass_at(p1, P['rho'], j) * P['sel']   # one slot: pick one of j grids

    items = []
    for tier, v, pl, o, key, nv_solved, r in q:
        p1 = min(P['p_cap'], P45[key] * g * P['p_mult'])
        slots = 2 if tier == 1 else 1
        k = 2 if (P['second_nocand'] and tier == 1 and P['k'] == 1) else P['k']
        items.append(dict(o=o, p1=p1, slots=slots, k=k, nv_solved=nv_solved, a1=o['a1'], w=o['w'], j=0.0))
    spent = 0.0
    sweep_left = P['conc'] / 2
    # pass 1
    for it in items:
        cost = it['k'] * tok1
        frac = min(1.0, max(0.0, (half - spent) / cost))
        if frac <= 0:
            if sweep_left > 0:
                it['sweep'] = P['sweep_frac']
                sweep_left -= 1
            continue
        spent += frac * cost
        it['j'] = frac * it['k']
    # refill passes
    jj = 1
    while P['refill'] and half - spent > tok1 * 0.5 and jj < 16:
        jj += 1
        for it in items:
            if it['j'] < jj - 1 + 1e-9 and it['j'] >= jj - 1 - 1e-9:
                frac = min(1.0, max(0.0, (half - spent) / tok1))
                if frac <= 0:
                    break
                spent += frac * tok1
                it['j'] += frac
    gain = var = solves = covered = 0.0
    for it in items:
        j = it['j']
        jl = int(math.floor(j + 1e-9))
        pk = value(it['p1'], it['slots'], jl) + (j - jl) * (value(it['p1'], it['slots'], jl + 1) - value(it['p1'], it['slots'], jl))
        if j <= 0 and it.get('sweep'):
            pk = it['sweep'] * it['p1']
        if j <= 0 and not it.get('sweep'):
            continue
        covered += min(1.0, j) if j > 0 else it.get('sweep', 0)
        if it['nv_solved']:
            if not it['a1']:
                gain -= it['w'] * (1 - pk) * (min(1.0, j) if j > 0 else it['sweep'])
        else:
            gain += it['w'] * pk
            solves += pk
            var += it['w'] ** 2 * pk * (1 - pk)
    return 100 * gain / 120, var, dict(tokens_M=round(tokens / 1e6, 2), gen_min=round(gen_min), R=round(R),
                                       queue_half=len(q), covered_half=round(covered, 1),
                                       qwen_solves_both_halves=round(2 * solves, 1), spent_frac=round(spent / max(1, half), 2))


def run(alpha=None, **kw):
    P = dict(BASE, **kw)
    nv, reached = nv_part(P)
    qp, var, info = qwen_part(P, reached)
    a = ALPHA if alpha is None else alpha
    E = nv + a * qp
    return dict(E=round(E, 2), nv=round(nv, 2), q=round(a * qp, 2), **info)


# calibrate alpha on v3
ALPHA = 1.0
_v3 = run(alpha=1.0)
ALPHA = (33.0 - _v3['nv']) / _v3['q']

if __name__ == "__main__" and not os.environ.get("BM4_QUIET"):
    out = {}
    pr = lambda name, r: (print(f'{name:62s} E {r["E"]:6.2f}  nv {r["nv"]:5.2f}  q {r["q"]:5.2f}  '
                                f'tok {r["tokens_M"]:5.2f}M  R {r["R"]:3d}  min {r["gen_min"]:3d}  '
                                f'covered/half {r["covered_half"]:5.1f} of {r["queue_half"]}  Qsolves {r["qwen_solves_both_halves"]:5.1f}  used {r["spent_frac"]:.2f}'), out.__setitem__(name, r))
    print(f'alpha (Qwen-part transfer, calibrated so v3 = 33.0): {ALPHA:.3f}   [uncalibrated v3 E = {_v3["E"]}]')
    print('\n=== budget: Qwen tokens per run (both halves) ===')
    for S, cap, sm in ((330, 45056, 8), (330, 61440, 8), (420, 45056, 12), (420, 61440, 12), (480, 61440, 12)):
        t, gm, R = budget_tokens(dict(BASE, S=S, cap=cap, sweep_margin=sm))
        for R45 in (341, 385, 400):
            t2, _, R2 = budget_tokens(dict(BASE, S=S, cap=cap, sweep_margin=sm, R45=R45))
            print(f'  T_switch {S} cap {cap:5d}: gen {gm:3.0f} min x R {R2:3.0f} tok/s = {t2 / 1e6:4.2f}M tokens '
                  f'= {t2 / CURVE[cap][1]:5.0f} single samples (R45={R45})')
    print('\n=== (a) single sample, current family ===')
    pr('v3: T330 45K rv4 (calibration point)', run())
    pr('v5: T420 true 60K rv3 sweep 12', run(S=420, cap=61440, rv=3, sweep_margin=12))
    pr('T330 true 60K rv3', run(cap=61440, rv=3))
    pr('T420 45K rv3 sweep 12', run(S=420, rv=3, sweep_margin=12))
    for S in (360, 390, 450, 480):
        pr(f'T{S} true 60K rv3 sweep 12', run(S=S, cap=61440, rv=3, sweep_margin=12))
    print('\n=== (b) k shorter samples + vote (both slots on no-cand; 1 slot x sel 0.85 on NVARC-cand) ===')
    for S, sm, rv in ((330, 8, 4), (420, 12, 3)):
        for k, cap in ((1, 24576), (2, 24576), (2, 32768), (3, 16384), (2, 45056)):
            for rho in (0.0, 0.40, 0.80):
                pr(f'T{S}: {k} x {cap // 1024}K, rho {rho:.2f}', run(S=S, sweep_margin=sm, rv=rv, k=k, cap=cap, rho=rho))
        pr(f'T{S}: 1 x 24K + refill (rho 0.40)', run(S=S, sweep_margin=sm, rv=rv, cap=24576, refill=True))
        pr(f'T{S}: reference 1 x 60K', run(S=S, sweep_margin=sm, rv=rv, cap=61440))
    print('\n=== (d) Qwen on ALL outputs vs routed ===')
    pr('T330 45K rv=all (v>=4 queued after low-vote, before no-cand)', run(rv=99))
    pr('T420 60K rv=all', run(S=420, cap=61440, rv=99, sweep_margin=12))
    pr('pure Qwen (S=0), 45K, every output', run(S=0, sweep_margin=8))
    pr('pure Qwen (S=0), 60K', run(S=0, cap=61440, sweep_margin=8))
    print('\n=== (e) second Qwen sample only on no-candidate outputs (fills attempt_2) ===')
    for S, sm, rv, cap in ((330, 8, 4, 45056), (420, 12, 3, 61440)):
        for rho in (0.0, 0.40, 0.80):
            pr(f'T{S} {cap // 1024}K second_nocand rho {rho:.2f}', run(S=S, sweep_margin=sm, rv=rv, cap=cap, rho=rho, second_nocand=True))
    json.dump(out, open(os.path.join(HERE, 'bm4_designs_output.json'), 'w'), indent=1)
