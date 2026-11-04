#!/usr/bin/env python3
"""verify-data v2 [M]: what a Flash-Next EXL3 drop-in (exllamav3 + tabbyAPI, replacing the 27B in v7's routed Qwen
stage, NVARC T420 unchanged) is worth in public LB points, pushed through the SAME calibrated budget model the
wildcard miner used for its "+5 needs ..." table (work_2026-10-23/research2/budget_math/bm4_designs.py, alpha 0.728).

Inputs (read-only, all ours):
  - per-output truncation and token inflation: our 104 routed 27B traces (G2c 48 + MEAS-1 holdout 56), same
    natural-length model as gold2/miner_facts/scripts/cap_scaling.py (re-implemented here, checked against it);
  - throughput: gold2/miner-engine/engine_tput_model_output.txt (P1 calibrated p10/p50/p90 0.83/1.04/1.30 with MTP;
    no-MTP 0.58/0.72/0.88);
  - start-up: gold2/integration (FN ready 5-14 min after handover vs v7 6.7 min; tabby-not-healthy fallback at
    +30 min costs ~31 min of the 261-min Qwen window).
Mapping into bm4: p_mult = q * trunc(s) * quant, tok_mult = tokinfl(s), r_mult = speed * startup factor.
Two priors on q (FN / 27B per-output ARC-AGI-2 accuracy at an unconstrained budget):
  MINER  = lognormal median 1.20, 80% 0.90-1.55 (gold2/miner_facts judgement);
  DATA   = lognormal median 1.10, 80% 0.85-1.42 (this verifier: see VERIFY_DATA notes in the final message).
Run with: python -X utf8 v2_fn_gain_mc.py  (writes nothing; stdout captured to v2_fn_gain_mc_output.txt)"""
import json, math, os, random, statistics as st, sys

R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, R + 'work_2026-10-23/research2/budget_math')
import bm4_designs as D  # noqa: E402

g2c = [json.loads(l) for l in open(R + 'work_2026-10-27/gold_rental/kit/g2c_traces.jsonl', encoding='utf-8')]
ho = [json.loads(l) for l in open(R + 'work_2026-10-27/meas1/holdout_traces.jsonl', encoding='utf-8')]
T = g2c + ho
CAP = 61440
capped = [x for x in T if x['mode'] != 'natural']
FC = sum(x['correct'] for x in capped) / len(capped)
MEAN27 = st.mean(x['stage1_tokens'] for x in T)


def solves_at(c, s=1.0):
    tot = 0.0
    for x in T:
        if x['mode'] == 'natural' and s * x['stage1_tokens'] <= c:
            tot += 1 if x['correct'] else 0
        else:
            tot += FC
    return tot


BASE = solves_at(CAP)


def trunc(s):
    return solves_at(CAP, s) / BASE


def tokinfl(s):
    return st.mean(min(s * x['stage1_tokens'], CAP) if x['mode'] == 'natural' else CAP for x in T) / MEAN27


KW = dict(cap=61440, rv=3, sweep_margin=12, refill=True, S=420)
E0 = D.run(**KW)['E']


def delta(p_mult, tok_mult, r_mult):
    return D.run(p_mult=p_mult, tok_mult=tok_mult, r_mult=r_mult, **KW)['E'] - E0


def lognorm(med, lo80, hi80):
    sig = (math.log(hi80) - math.log(lo80)) / (2 * 1.2816)
    return lambda: med * math.exp(random.gauss(0, sig))


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p / 100 * len(v)))]


print('== checks against gold2/miner_facts/cap_scaling_output.txt')
print(f'   traces {len(T)}, solved {sum(x["correct"] for x in T)}, forced-commit hit rate {FC:.3f}, model base {BASE:.1f}')
for s in (1.25, 1.5, 1.6):
    print(f'   s={s}: truncation {trunc(s):.2f}, token inflation {tokinfl(s):.2f}')
print(f'   bm4 base E = {E0:.2f} (wildcard: 37.25); Qwen part {D.run(**KW)["q"]:.2f} pts')

print('\n== miner_facts "net per Qwen-engine-hour = 0.76 x q x speed / 1.10" with the engine miner\'s own speeds')
for sp, lab in ((1.40, 'uncorrected raw (what miner_facts used for "central ~1.15x")'), (1.04, 'calibrated p50'),
                (0.83, 'calibrated p10'), (1.30, 'calibrated p90'), (0.72, 'no-MTP p50')):
    print(f'   speed {sp:.2f} {lab:62s}: q=1.2 -> {0.76 * 1.2 * sp / 1.10:.2f}x')

print('\n== q (FN/27B, unconstrained) needed for +5 public points in bm4 (no haircut), s=1.5 (trunc %.2f, tok %.2f)' %
      (trunc(1.5), tokinfl(1.5)))
for sp in (0.72, 0.83, 1.04, 1.30, 1.62):
    lo, hi = 0.5, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if delta(mid * trunc(1.5), tokinfl(1.5), sp) >= 5.0:
            hi = mid
        else:
            lo = mid
    qn = hi
    # with the x0.6 FORGE haircut on sim deltas
    lo, hi = 0.5, 6.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if 0.6 * delta(mid * trunc(1.5), tokinfl(1.5), sp) >= 5.0:
            hi = mid
        else:
            lo = mid
    a = f'q >= {qn:.2f} (implied FN ARC-AGI-2 semi-private ~{42.4 * qn:.0f}%)' if qn < 3.99 else 'UNREACHABLE (q<=4)'
    b = f'q >= {hi:.2f}' if hi < 5.99 else 'UNREACHABLE (q<=6; p_cap 0.9 binds)'
    print(f'   speed {sp:.2f}: {a}; with x0.6 haircut {b}')


def draw(qgen, p_mtp=0.65, s_lo=1.35, fail=True):
    q = qgen() * random.uniform(0.95, 1.00)           # 3.05 bpw quant, no ARC measurement [U]
    s = random.uniform(s_lo, 1.65)                     # AA reasoning 72k/48k = 1.50, output 108k/67k = 1.61 [V]
    mtp_ok = random.random() < p_mtp                    # MTP supports_tp False, drafted on 1 GPU; C24 untested [V/U]
    sp = (1.04 * math.exp(random.gauss(0, 0.174))) if mtp_ok else (0.70 * math.exp(random.gauss(0, 0.17)))
    t_ready = random.uniform(5, 14)
    start = (261 - max(0.0, t_ready - 6.7)) / 261
    u = random.random() if fail else 1.0
    if u < 0.10:          # tabby not healthy by +30 min: v7's 27B serves from ~+38 min
        return delta(1.0, 1.0, (261 - 31) / 261)
    if u < 0.18:          # mid-run death (exllamav3 #474 class: all TP workers die, tabby wedged at 503), no recovery
        lost = random.random()
        return delta(q * trunc(s), tokinfl(s), max(0.01, sp * start * lost))
    return delta(q * trunc(s), tokinfl(s), sp * start)


random.seed(20261028)
N = 4000
for name, qg in (('MINER prior q~LN(1.20; 0.90-1.55)', lognorm(1.20, 0.90, 1.55)),
                 ('DATA prior  q~LN(1.10; 0.85-1.42)', lognorm(1.10, 0.85, 1.42))):
    v = [draw(qg) for _ in range(N)]
    vh = [0.6 * x for x in v]
    for lab, vv in (('bm4 raw', v), ('x0.6 haircut', vh)):
        print(f'\n{name} | {lab}: mean {st.mean(vv):+.2f}  p10/p50/p90 {pct(vv,10):+.2f}/{pct(vv,50):+.2f}/'
              f'{pct(vv,90):+.2f}  p97.5 {pct(vv,97.5):+.2f}  P(>= +5) {sum(x >= 5 for x in vv) / N:.3f}  '
              f'P(<0) {sum(x < 0 for x in vv) / N:.2f}')


print('== sensitivity (MINER prior on q, bm4 raw, no haircut)')
for lab, kw in (('MTP always helps (p_mtp 1.0)', dict(p_mtp=1.0)),
                ('MTP always helps + no failure modes', dict(p_mtp=1.0, fail=False)),
                ('MTP always helps + no failures + FN thinks 1.0-1.65x', dict(p_mtp=1.0, fail=False, s_lo=1.0))):
    random.seed(7)
    v = [draw(lognorm(1.20, 0.90, 1.55), **kw) for _ in range(N)]
    print(f'   {lab:55s}: mean {st.mean(v):+.2f}  p10/p50/p90 {pct(v,10):+.2f}/{pct(v,50):+.2f}/{pct(v,90):+.2f}  '
          f'P(>= +5) {sum(x >= 5 for x in v) / N:.3f}')
print('== single optimistic corners (bm4 raw)')
for q, s_, sp in ((1.55, 1.5, 1.30), (1.55, 1.0, 1.30), (1.55, 1.0, 1.62), (2.0, 1.0, 1.30)):
    tr, tk = trunc(s_), tokinfl(s_)
    print(f'   q {q:.2f} s {s_:.2f} speed {sp:.2f}: p_mult {q*tr:.2f} tok {tk:.2f} -> {delta(q * tr, tk, sp):+.2f}')
