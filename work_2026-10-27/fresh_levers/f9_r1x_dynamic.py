"""F9: R1X - R1 in the cand-big-last skeptics' DYNAMIC engine model (forge/skeptic-cand-big-last/sk1_dynamic.run, the
tb3 queue with cap_time, admit/sweep margins and prefill stalls), set up exactly as sk3 (2): uniform trace profiles
from the 104 traces, the a2-only loss spread over the candidate tier (N1 neutral), big candidates at m_big x the
profile's solve chance. sk3 gives every no-candidate output mult 0.57; variant 'v0 split' uses the forge's SMOOTH
single/multi rates instead (0.279 / 0.130 over the 0.388 candidate mean). Read-only imports; nothing is written."""
import os, sys, io, contextlib, statistics as st
SK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "forge", "skeptic-cand-big-last")
sys.path.insert(0, SK)
with contextlib.redirect_stdout(io.StringIO()):
    import sk1_dynamic as K
S, E = K.S, K.E
long1 = lambda x: x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= 14000
big = lambda x: x['v'] > 0 and x['cells'] >= 600
R1 = lambda x: (x['v'] == 0, big(x), x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok'])
R1X = lambda x: ((0 if (x['v'] > 0 and not big(x)) else 1 if (x['v'] == 0 and x['n_test'] == 1) else 2 if big(x) else 3),
                 not long1(x), x['v'], x['ptok'])
PROF = E.PROF
CFG = {}
def uni_profile(it, rng):
    b = big(it)
    if it['v'] > 0:
        mult = CFG['m'] if b else 1.0
    elif CFG['split']:
        mult = (0.279 if it['n_test'] == 1 else 0.130) / 0.388
    else:
        mult = 0.57
    p = dict(rng.choice(PROF))
    ok = p['ok'] and rng.random() < mult
    return dict(k=it['k'], P=int(it['ptok']) + 60, w=it['w'], v=it['v'], real=False, sm=True, L=p['L'], A=p['A'],
                ok=ok, mult=mult, u=rng.random(), cand=0 < it['v'] < 3, lossu=rng.random())
def outcome(pr_, cut, natural):
    ok = pr_['ok'] if natural else (pr_['u'] < E.pf(cut) * pr_['mult'])
    v = pr_['w'] * ok
    if pr_['cand'] and pr_['lossu'] < 1 / 55:
        v = -pr_['w'] if not ok else 0.0
    return v
K.outcome = outcome
K.make_profile = uni_profile
q = S.build_queue()
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
for split in (False, True):
    for m in (0.42, 0.6, 1.0):
        CFG.update(m=m, split=split)
        line = f"{'v0 split' if split else 'sk3 v0 0.57'}  m_big {m:.2f}:"
        for sp in (1.0, 1.12, 1.2):
            d = [S.PTS * (K.run(q, R1X, s, speed=sp)[0] - K.run(q, R1, s, speed=sp)[0]) for s in range(NS)]
            line += f"  x{sp:.2f} {st.mean(d):+.2f}+-{st.pstdev(d) / len(d) ** .5:.2f}"
        print(line, flush=True)
