"""model_v4h re-run with (a) Kaggle per-task times for the reach map and (b) Kaggle full-config kgmon top-2
labels (argszeroreg dev120 v2) for NVARC. Qwen side = model_v4h logic unchanged."""
import sys, json, math, random, copy
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
R2 = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/notebooks_new/'
kt = json.load(open(R2 + 'kaggle_nvarc_fullcost_eval2_times.json'))
sec = {k: v['seconds'] for k, v in kt['finished'].items()}
log = open(R2 + 'raw/rendered_argszeroreg_arc-agi2-ruler-dev120.txt', encoding='utf-8', errors='replace').read().split('\n')
idx = [i for i, l in enumerate(log) if "acc:" in l and "/117" in l]
KG = eval(log[idx[1] - 1].strip()); assert 'kgmon' in log[idx[1]]

def kaggle_tm(order):
    tw = [sec[k] for k in order]; T = sum(tw); c = 0; m = {}
    for k, x in zip(order, tw):
        c += x; m[k] = c / T
    return m

def build_out(blank_v_solved=99, blank_v_unsolved=0, labels='kg'):
    out = []
    for o in M.OUT:
        o = dict(o)
        if labels == 'kg':
            was_blank = o['st'] == 'blank'
            solved = o['k'] in KG
            if was_blank:
                o['v'] = blank_v_solved if solved else blank_v_unsolved
                o['a1'] = solved
            elif solved and o['st'] != 'solved':
                o['a1'] = True if o['v'] >= 1 else o['a1']
                o['v'] = max(o['v'], 1)
            o['st'] = 'solved' if solved else 'failed'
        out.append(o)
    return out

def run(out, tm, order_tasks=None, **kw):
    p = dict(M.P, **kw)
    f_time = max(0.0, min(1.0, (p['T_switch'] - p['nv_setup']) / p['nv_full_min'])) if p['T_switch'] > 0 else 0.0
    nv_out = lambda o: 1.0 if o['st'] == 'solved' else (p['blank_solve'] if o['st'] == 'blank' else 0.0)
    full = sum(o['w'] * nv_out(o) for o in out)
    reached = lambda o: p['T_switch'] > 0 and tm[o['t']] <= f_time + 1e-9
    cut = sum(o['w'] * nv_out(o) for o in out if reached(o))
    k = cut / full
    nv_pts = p['nv_mean'] * k
    qstart = (p['T_switch'] + p['handoff']) if p['T_switch'] > 0 else 15
    qmin = max(0, p['end_sweep'] - qstart - p['drain'])
    N = p['R'] * qmin * 60 / (p['tok_out'] * p['tok_mult']); Nh = N / 2; Nsweep = p['conc'] / 2
    q = []
    for o in out:
        r = reached(o); v = o['v'] if r else 0
        if v < p['route_votes']:
            pr = p['p0'] if v > 0 else (p['p1'] if r else p['p_unr'])
            q.append(((1 if v == 0 else 0), v, o['pl'], o, r, min(1.0, pr * p['rate_mult'])))
    q.sort(key=lambda x: (x[0], x[1], x[2]))
    gain = 0.0
    for j, (tier, v, pl, o, r, pr) in enumerate(q):
        frac = min(1.0, max(0.0, Nh - j))
        if frac <= 0:
            frac = min(1.0, max(0.0, Nh + Nsweep - j)) * p['sweep_frac']
            if frac <= 0: break
        solved_nv = r and o['st'] == 'solved'
        if not solved_nv: gain += frac * o['w'] * pr
        elif not o['a1']: gain -= frac * o['w'] * (1 - pr)
    q_pts = p['alpha'] * 100 * gain / 120
    return dict(T=p['T_switch'], keep=round(k, 3), nv=round(nv_pts, 2), q=round(q_pts, 2), E=round(nv_pts + q_pts, 2), N=round(N))

V5 = dict(rate_mult=1.38, tok_mult=1.27, R=347, route_votes=3)
V5P = dict(rate_mult=1.15, tok_mult=1.27, R=347, route_votes=3)
if __name__ == '__main__':
    tmK = kaggle_tm(M.order); tmP = M.time_frac_map(0.8)
    variants = {
        'model as-is (proxy^0.8, V100 labels, blank .06)': (M.OUT, tmP, {}),
        'Kaggle times, V100 labels, blank .06': (M.OUT, tmK, {}),
        'Kaggle times, V100 labels, blank 0': (M.OUT, tmK, dict(blank_solve=0.0)),
        'Kaggle times + kg top-2 labels (blank solved v=99, unsolved v=0)': (build_out(99, 0), tmK, {}),
        'Kaggle times + kg labels (blank solved v=2, unsolved v=2)': (build_out(2, 2), tmK, {}),
        'Kaggle times + kg labels (blank solved v=99, unsolved v=2)': (build_out(99, 2), tmK, {}),
        'proxy^0.8 times + kg labels (99,0)': (build_out(99, 0), tmP, {}),
    }
    for name, (out, tm, extra) in variants.items():
        print('==', name)
        for ctx, ctxkw in (('45K rv4', {}), ('v5 true60K rv3', V5), ('v5 pess', V5P)):
            rs = {T: run(out, tm, T_switch=T, **dict(ctxkw, **extra)) for T in (330, 360, 390, 420, 450, 480, 540)}
            d = rs[420]['E'] - rs[330]['E']; d2 = rs[480]['E'] - rs[420]['E']
            print(f'  {ctx:15s}', ' '.join(f"{T}:{r['E']:.2f}" for T, r in rs.items()),
                  f"| keep {rs[330]['keep']}->{rs[420]['keep']} nv {rs[420]['nv']-rs[330]['nv']:+.2f} q {rs[420]['q']-rs[330]['q']:+.2f} | d420-330 {d:+.2f} (x0.6 {0.6*d:+.2f}) | d480-420 {d2:+.2f}")
    # bootstrap over tasks (eval2 half) for the kg-label variant in v5 context
    out = build_out(99, 0)
    tasks = list(M.ch.keys())
    by_t = {}
    for o in out: by_t.setdefault(o['t'], []).append(o)
    random.seed(1); ds = {'45K': [], 'v5': []}
    for b in range(1500):
        samp = [random.choice(tasks) for _ in tasks]
        bo = []; secs = {}
        for j, t in enumerate(samp):
            tid = f'{t}#{j}'
            for o in by_t[t]:
                o2 = dict(o); o2['t'] = tid; bo.append(o2)
            secs[tid] = (t, sec[t], M.ew(M.ch[t]))
        order = sorted(secs, key=lambda x: secs[x][2])
        tw = [secs[x][1] for x in order]; Tt = sum(tw); c = 0; tm = {}
        for x, s in zip(order, tw):
            c += s; tm[x] = c / Tt
        for ctx, kw in (('45K', {}), ('v5', V5)):
            try:
                e1 = run(bo, tm, T_switch=330, **kw)['E']; e2 = run(bo, tm, T_switch=420, **kw)['E']
                ds[ctx].append(e2 - e1)
            except ZeroDivisionError:
                pass
    for ctx, v in ds.items():
        v.sort(); n = len(v)
        print(f'bootstrap kg-label {ctx}: d420-330 mean {sum(v)/n:+.2f} median {v[n//2]:+.2f} 90% [{v[int(.05*n)]:+.2f},{v[int(.95*n)]:+.2f}] P(<0) {sum(1 for x in v if x<0)/n:.2f} | x0.6 mean {0.6*sum(v)/n:+.2f}')
