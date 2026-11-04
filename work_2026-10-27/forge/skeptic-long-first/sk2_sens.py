#!/usr/bin/env python3
"""skeptic of r2, part 2: sensitivity of the dynamic r2 - r1 increment (sk1_dyn engine) to
  (a) honest shrinkage of the post-hoc long group: a = 10 toward the v0 parent ('mid'), vs ro7's a = 4 ('data');
  (b) the cand-big pool's in-sample zero (0 natural-correct in 5): shrink it toward cand small with a = 4 ('cb4'),
      since r2's tail displacement lands on cand big once r1 already reaches the long outputs;
  (c) r1/r2 WITHOUT B (if the big-last lever is not shipped: B skeptic E[gain] +0.08..+0.22):
      V0WL vs LF+V0W.
Points = 0.607 per w-solve per half (ro4 PTS)."""
import os, random, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = sys.argv[:1] + sys.argv[1:]
import sk1_dyn as K

K.ORD['V0WL'] = lambda x: (x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, not K.long1(x), x['v'], x['ptok'])
K.ORD['LF+V0W'] = lambda x: (not K.long1(x), x['v'] == 0, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok'])

_orig = K.make_profile
CB_SHRINK = {'on': False}


def make_profile(x, rng, model, long_scn):
    g = K.group(x)
    if model == 'SMOOTH' and g == 'v0 nt1 long' and long_scn == 'mid':
        n = len(K.GPOOL[g])
        return K.draw_member(K.GPOOL[g], rng) if rng.random() < n / (n + 10.0) else K.draw_member(K.V0_PARENT, rng)
    if model == 'SMOOTH' and g == 'cand big' and CB_SHRINK['on'] and not (x['v'] > 0 and x['nv'] == 'solved'):
        n = len(K.GPOOL[g])
        return K.draw_member(K.GPOOL[g], rng) if rng.random() < n / (n + 4.0) else K.draw_member(K.GPOOL['cand small'], rng)
    return _orig(x, rng, model, long_scn if long_scn != 'mid' else 'data')


K.make_profile = make_profile

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    lines = []
    pr = lambda s: (print(s, flush=True), lines.append(s))
    configs = [('v7 speed', 1.0, False), ('x1.15', 1.15, False), ('PC x1.0 (v7.2)', 1.0, True), ('PC x1.15', 1.15, True)]
    for cb in (False, True):
        CB_SHRINK['on'] = cb
        pr(f'\n===== cand-big pool {"shrunk toward cand small (a=4)" if cb else "as measured (0/5 natural-correct)"}; N {N}')
        for name, speed, pc in configs:
            row = f'  {name:15s}'
            for ls in ('data', 'mid', 'null', 'zero'):
                res = {o: K.runs(o, 'SMOOTH', ls, N, speed, pc) for o in ('r1', 'r2', 'V0WL', 'LF+V0W')}
                def d(a, b):
                    x = [ra['gain'] - rb['gain'] for ra, rb in zip(res[a], res[b])]
                    return K.PTS * st.mean(x) / 2
                row += f' | {ls:4s} r2-r1 {d("r2", "r1"):+.2f} noB {d("LF+V0W", "V0WL"):+.2f}'
            pr(row)
    open(os.path.join(HERE, 'sk2_sens_output.txt'), 'w').write('\n'.join(lines))
