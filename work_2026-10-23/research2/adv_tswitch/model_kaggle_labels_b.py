"""Variant: reached V100-blank outputs get NVARC candidates in a full-config Kaggle run (every non-blank V100
output had >=1 vote), so they sit in the low-vote tier (v=2), but keep the size-appropriate Qwen rate p1
(G2: V100-blank outputs 7/39 = 0.18). Kaggle times + kgmon top-2 labels."""
import random
from model_kaggle_labels import M, build_out, kaggle_tm, V5, V5P
import model_kaggle_labels as K

def run(out, tm, **kw):
    p = dict(M.P, **kw)
    f_time = (p['T_switch'] - p['nv_setup']) / p['nv_full_min']
    full = sum(o['w'] for o in out if o['st'] == 'solved')
    reached = lambda o: tm[o['t']] <= f_time + 1e-9
    k = sum(o['w'] for o in out if o['st'] == 'solved' and reached(o)) / full
    nv = p['nv_mean'] * k
    qmin = max(0, p['end_sweep'] - p['T_switch'] - p['handoff'] - p['drain'])
    N = p['R'] * qmin * 60 / (p['tok_out'] * p['tok_mult']); Nh = N / 2; Ns = p['conc'] / 2
    q = []
    for o in out:
        r = reached(o); v = o['v'] if r else 0
        if v < p['route_votes']:
            if not r: pr = p['p_unr']
            elif o.get('big'): pr = p['p1']
            else: pr = p['p0'] if v > 0 else p['p1']
            q.append(((1 if v == 0 else 0), v, o['pl'], o, r, min(1.0, pr * p['rate_mult'])))
    q.sort(key=lambda x: (x[0], x[1], x[2]))
    g = 0.0
    for j, (tier, v, pl, o, r, pr) in enumerate(q):
        fr = min(1.0, max(0.0, Nh - j))
        if fr <= 0:
            fr = min(1.0, max(0.0, Nh + Ns - j)) * p['sweep_frac']
            if fr <= 0: break
        if not (r and o['st'] == 'solved'): g += fr * o['w'] * pr
        elif not o['a1']: g -= fr * o['w'] * (1 - pr)
    qp = 100 * g / 120
    return dict(keep=k, nv=nv, q=qp, E=nv + qp)

def build_b():
    out = build_out(99, 2)
    for o, o0 in zip(out, M.OUT):
        o['big'] = (o0['st'] == 'blank')
    return out

if __name__ == '__main__':
    out = build_b(); tm = kaggle_tm(M.order)
    for ctx, kw in (('45K rv4', {}), ('45K rv3', dict(route_votes=3)), ('v5 true60K rv3', V5), ('v5 pess', V5P)):
        rs = {T: run(out, tm, T_switch=T, **kw) for T in (300, 330, 360, 390, 420, 450, 480)}
        d = rs[420]['E'] - rs[330]['E']
        print(f'{ctx:15s}', ' '.join(f"{T}:{r['E']:.2f}" for T, r in rs.items()),
              f"| nv {rs[420]['nv']-rs[330]['nv']:+.2f} q {rs[420]['q']-rs[330]['q']:+.2f} d420-330 {d:+.2f} x0.6 {0.6*d:+.2f} | d480-420 {rs[480]['E']-rs[420]['E']:+.2f}")
    # bootstrap
    tasks = list(M.ch.keys()); by_t = {}
    for o in out: by_t.setdefault(o['t'], []).append(o)
    random.seed(2); ds = {'45K': [], 'v5': []}
    for b in range(1500):
        samp = [random.choice(tasks) for _ in tasks]; bo = []; meta = {}
        for j, t in enumerate(samp):
            tid = f'{t}#{j}'
            for o in by_t[t]:
                o2 = dict(o); o2['t'] = tid; bo.append(o2)
            meta[tid] = (K.sec[t], M.ew(M.ch[t]))
        order = sorted(meta, key=lambda x: meta[x][1]); Tt = sum(meta[x][0] for x in order); c = 0; tmb = {}
        for x in order:
            c += meta[x][0]; tmb[x] = c / Tt
        if not any(o['st'] == 'solved' for o in bo): continue
        for ctx, kw in (('45K', {}), ('v5', V5)):
            ds[ctx].append(run(bo, tmb, T_switch=420, **kw)['E'] - run(bo, tmb, T_switch=330, **kw)['E'])
    for ctx, v in ds.items():
        v.sort(); n = len(v)
        print(f'bootstrap {ctx}: d420-330 mean {sum(v)/n:+.2f} median {v[n//2]:+.2f} 90% [{v[int(.05*n)]:+.2f},{v[int(.95*n)]:+.2f}] P(<0) {sum(1 for x in v if x<0)/n:.2f}')
