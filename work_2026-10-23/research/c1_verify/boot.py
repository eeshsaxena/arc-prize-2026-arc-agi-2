"""Task-level bootstrap of the own_results model (model_v4h.run logic, re-implemented with task multiplicities)
to see how much of the 330 -> 420 gain survives eval2 sampling noise."""
import sys, random, math, collections
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M
P = M.P
EW = {t: M.ew(M.ch[t]) for t in M.ch}
BY_T = collections.defaultdict(list)
for o in M.OUT: BY_T[o['t']].append(o)

def run(mult, **kw):
    p = dict(P, **kw)
    order = sorted([t for t in M.order if mult.get(t, 0)], key=lambda t: EW[t])
    tw = [EW[t] ** p['gamma'] * mult[t] for t in order]; T = sum(tw); c = 0; tm = {}
    for t, x in zip(order, tw): c += x; tm[t] = c / T
    f = (p['T_switch'] - p['nv_setup']) / p['nv_full_min']
    nvo = lambda o: 1.0 if o['st'] == 'solved' else (p['blank_solve'] if o['st'] == 'blank' else 0.0)
    full = sum(mult[t] * o['w'] * nvo(o) for t in order for o in BY_T[t])
    cut = sum(mult[t] * o['w'] * nvo(o) for t in order for o in BY_T[t] if tm[t] <= f + 1e-9)
    k = cut / full if full else 0
    qmin = max(0, p['end_sweep'] - p['T_switch'] - p['handoff'] - p['drain'])
    Nh = p['R'] * qmin * 60 / p['tok_out'] / 2
    q = []
    for t in order:
        r = tm[t] <= f + 1e-9
        for o in BY_T[t]:
            v = o['v'] if r else 0
            if v < p['route_votes']:
                pr = p['p0'] if v > 0 else (p['p1'] if r else p['p_unr'])
                for _ in range(mult[t]): q.append(((1 if v == 0 else 0), v, o['pl'], o, r, pr))
    q.sort(key=lambda x: (x[0], x[1], x[2]))
    gain = 0
    for j, (tier, v, pl, o, r, pr) in enumerate(q):
        frac = min(1.0, max(0.0, Nh - j))
        if frac <= 0:
            frac = min(1.0, max(0.0, Nh + p['conc'] / 2 - j)) * p['sweep_frac']
            if frac <= 0: break
        if not (r and o['st'] == 'solved'): gain += frac * o['w'] * pr
        elif not o['a1']: gain -= frac * o['w'] * (1 - pr)
    return p['nv_mean'] * k + p['alpha'] * 100 * gain / 120

base = {t: 1 for t in M.ch}
for g in (0.8, 1.0, 0.6):
    print('check vs model, gamma', g, round(run(base, T_switch=330, gamma=g), 2), round(run(base, T_switch=420, gamma=g), 2))
random.seed(7)
tasks = list(M.ch)
for g in (0.8, 1.0, 0.6):
    d420 = []; d240 = []; best = collections.Counter()
    for b in range(2000):
        mult = collections.Counter(random.choice(tasks) for _ in tasks)
        Es = {T: run(mult, T_switch=T, gamma=g) for T in (240, 300, 330, 360, 420, 480)}
        d420.append(Es[420] - Es[330]); d240.append(Es[240] - Es[330]); best[max(Es, key=Es.get)] += 1
    d420.sort(); d240.sort()
    q = lambda a, x: a[int(x * (len(a) - 1))]
    print(f'gamma {g}: E420-E330 mean {sum(d420)/len(d420):+.2f} 5-95% [{q(d420,.05):+.2f},{q(d420,.95):+.2f}] P(<=0) {sum(x<=0 for x in d420)/len(d420):.2f} | '
          f'E240-E330 mean {sum(d240)/len(d240):+.2f} [{q(d240,.05):+.2f},{q(d240,.95):+.2f}] P(>=0) {sum(x>=0 for x in d240)/len(d240):.2f} | argmax T {dict(best)}')
