#!/usr/bin/env python3
"""Skeptic check 2 for cand-big-last, on the DYNAMIC engine of sk1 (tb3's model of v7 incl. cap_time):

(a) REAL-dyn task bootstrap: resample the half-queue's tasks with replacement (realized 61K outcomes + replays),
    B vs v7, 90% interval. Shows how much of sk1's +0.8-1.0 is carried by a handful of lumpy outputs.
(b) SMOOTH-dyn: every queue output gets a trace profile drawn from the 104 measured 61K traces with the nearest
    prompt length (tb3.real_queue method; cut commits solve at tb3 pf(cut)), then is thinned by a group multiplier:
    cand small 1.0, cand big m_big, no-candidate 0.57 (tb3), NVARC-solved a2-only cand = -w if the Qwen grid is
    wrong. m_big swept 0.42 (shrunk 61K estimate 0.172 / 0.41) / 0.6 / 0.8 / 1.0 (no big effect: pure order noise).
(c) The leave-the-in-sample-zeros-out check: REAL-dyn, but the 5 traced big cand outputs get smooth outcomes.
Points = ro4 PTS (100/120 x ALPHA 0.728 = 0.607 per w-solve, public LB, one half)."""
import os, sys, json, random, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sk1_dynamic as K
S, E, T = K.S, K.E, K.T

PROF = E.PROF_BY_P


def smooth_profile(it, rng, m_big, keep_real=False):
    big = it['v'] > 0 and it['cells'] >= 600
    if keep_real and it['src'] == 'real61' and not big:
        return _orig_make(it, rng)
    P = int(it['ptok']) + 60
    i = min(range(len(PROF)), key=lambda j: abs(PROF[j]['P'] - P))
    lo = max(0, min(len(PROF) - 8, i - 4))
    pr = dict(rng.choice(PROF[lo:lo + 8]))
    mult = (m_big if big else 1.0) if it['v'] > 0 else 0.57
    ok = pr['ok'] and rng.random() < mult
    d = dict(k=it['k'], P=P, w=it['w'], v=it['v'], real=False, L=pr['L'], A=pr['A'], sm=True, ok=ok, mult=mult,
             u=rng.random())
    r = T[it['k']]
    if it['v'] > 0 and r['nv'] == 'solved':
        d['neg'] = bool(it['a2_only'])
    return d


_orig_outcome = K.outcome


def outcome(pr, cut, natural):
    if not pr.get('sm'):
        return _orig_outcome(pr, cut, natural)
    if natural:
        ok = pr['ok']
    else:
        ok = pr['u'] < E.pf(cut) * pr['mult']
    if 'neg' in pr:
        return -pr['w'] * (0.0 if ok else 1.0) if pr['neg'] else 0.0
    return pr['w'] * ok


K.outcome = outcome
_orig_make = K.make_profile
MODE = {}


def make_profile(it, rng):
    if MODE.get('smooth'):
        return smooth_profile(it, rng, MODE['m_big'], MODE.get('keep_real', False))
    return _orig_make(it, rng)


K.make_profile = make_profile
# K.run calls make_profile via module global lookup -> patched

if __name__ == '__main__':
    NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    NS = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    q = S.build_queue()
    tasks = collections.defaultdict(list)
    for it in q:
        tasks[it['task']].append(it)
    tl = sorted(tasks)
    out = []
    pr = lambda s: (print(s, flush=True), out.append(s))
    v7, B = K.ORD['v7'], K.ORD['B']
    CFG = (('x0.88', dict(speed=0.88)), ('x1.00', dict(speed=1.0)), ('pc', dict(pc=True)))
    pr('(a) REAL-dyn task bootstrap, B - v7, points (median / 5% / 95% / P(<0))')
    for label, kw in CFG:
        rng = random.Random(5); d = []
        for b in range(NB):
            qq = [it for t in (rng.choice(tl) for _ in tl) for it in tasks[t]]
            s = 1000 + b
            d.append(S.PTS * (K.run(qq, B, s, **kw)[0] - K.run(qq, v7, s, **kw)[0]))
        d.sort()
        pr(f'   {label:6s} mean {st.mean(d):+.2f}  median {d[len(d) // 2]:+.2f}  [{d[int(.05 * NB)]:+.2f}, {d[int(.95 * NB)]:+.2f}]  '
           f'P(<0) {sum(x < 0 for x in d) / NB:.2f}  P(=0) {sum(abs(x) < 1e-9 for x in d) / NB:.2f}')
    pr('(b) SMOOTH-dyn (profiles by prompt length, group multipliers), B - v7 points, mean +- sem')
    for m_big in (0.42, 0.6, 0.8, 1.0):
        MODE.update(smooth=True, m_big=m_big, keep_real=False)
        line = f'   m_big {m_big:.2f}:'
        for label, kw in CFG:
            d = [S.PTS * (K.run(q, B, s, **kw)[0] - K.run(q, v7, s, **kw)[0]) for s in range(NS)]
            line += f'  {label} {st.mean(d):+.2f} +-{st.pstdev(d) / len(d) ** .5:.2f}'
        pr(line)
    pr('(c) REAL-dyn for small outputs, SMOOTH profiles for the cand big ones (in-sample zeros removed), B - v7')
    for m_big in (0.42, 0.6, 1.0):
        MODE.update(smooth=True, m_big=m_big, keep_real=True)
        line = f'   m_big {m_big:.2f}:'
        for label, kw in CFG:
            d = [S.PTS * (K.run(q, B, s, **kw)[0] - K.run(q, v7, s, **kw)[0]) for s in range(NS)]
            line += f'  {label} {st.mean(d):+.2f} +-{st.pstdev(d) / len(d) ** .5:.2f}'
        pr(line)
    MODE.clear()
    open(os.path.join(HERE, 'sk2_dyn_boot_smooth_output.txt'), 'w').write('\n'.join(out))
