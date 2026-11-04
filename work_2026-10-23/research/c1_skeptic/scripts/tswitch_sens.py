"""Re-run the own_results T_switch model with the Kaggle-measured gamma (0.70) and with a more back-loaded
full-config NVARC solve curve (higher blank_solve), plus a task bootstrap of E(420)-E(330)."""
import sys, json, random, math
sys.path.insert(0, 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
import model_v4h as M

Ts = (240, 300, 330, 360, 390, 420, 450, 480, 540, 600)
def row(**kw):
    r = {T: M.run(T_switch=T, **kw) for T in Ts}
    best = max(Ts, key=lambda T: r[T]['E'])
    return ' '.join(f"{T}:{r[T]['E']:.1f}" for T in Ts) + f" | k330 {r[330]['nv_keep']:.3f} k420 {r[420]['nv_keep']:.3f} | d420-330 {r[420]['E']-r[330]['E']:+.2f} | best {best}"
print('time fraction -> work fraction reached (gamma .7):')
tm7 = M.time_frac_map(0.7); tm1 = M.time_frac_map(1.0)
for T in (330, 420, 480, 540):
    f = (T - 5) / 640
    reached = [k for k in M.order if tm7[k] <= f]
    print(f'  T {T}: time frac {f:.3f}  tasks reached {len(reached)}/120  work frac reached {tm1[reached[-1]]:.3f}')
cases = [
    ('claim central gamma .8 blank .06', dict()),
    ('Kaggle-measured gamma .70', dict(gamma=0.70)),
    ('gamma .70 + blank_solve .15', dict(gamma=0.70, blank_solve=0.15)),
    ('gamma .70 + blank_solve .25', dict(gamma=0.70, blank_solve=0.25)),
    ('gamma .70 + alpha .66 (Qwen explains 31.53 miss)', dict(gamma=0.70, alpha=0.66)),
    ('gamma .70 + R 300 (Kaggle Qwen slower)', dict(gamma=0.70, R=300)),
    ('gamma .57 (fit -1 se)', dict(gamma=0.57)),
    ('gamma .83 (fit +1 se)', dict(gamma=0.83)),
    ('10-07-style (gamma 1, blank 0, rates .33/.18)', dict(gamma=1.0, blank_solve=0.0, p0=0.33, p1=0.18, p_unr=0.18)),
]
for name, kw in cases:
    print(f'{name:50s}', row(**kw))

# Bootstrap eval2 tasks: resample 120 tasks with replacement (keeps per-task outputs together)
tasks = list(M.ch.keys())
by_task = {}
for o in M.OUT:
    by_task.setdefault(o['t'], []).append(o)
OUT0, order0, ch0 = M.OUT, M.order, M.ch
random.seed(0)
for gname, gkw in [('gamma .8', dict()), ('gamma .7', dict(gamma=0.7)), ('gamma .7 blank .2', dict(gamma=0.7, blank_solve=0.2))]:
    ds = []; d240 = []
    for b in range(400):
        samp = [random.choice(tasks) for _ in tasks]
        newch, newout = {}, []
        for j, t in enumerate(samp):
            nk = f'{t}#{j}'
            newch[nk] = ch0[t]
            for o in by_task[t]:
                o2 = dict(o); o2['t'] = nk; newout.append(o2)
        M.ch = newch; M.OUT = newout; M.order = sorted(newch, key=lambda k: M.ew(newch[k]))
        try:
            e330 = M.run(T_switch=330, **gkw)['E']; e420 = M.run(T_switch=420, **gkw)['E']; e240 = M.run(T_switch=240, **gkw)['E']
        except ZeroDivisionError:
            continue
        ds.append(e420 - e330); d240.append(e240 - e330)
    M.ch, M.OUT, M.order = ch0, OUT0, order0
    ds.sort(); d240.sort(); n = len(ds)
    print(f'bootstrap {gname}: E420-E330 median {ds[n//2]:+.2f}  90% [{ds[int(.05*n)]:+.2f}, {ds[int(.95*n)]:+.2f}]  P(<0) {sum(d<0 for d in ds)/n:.2f} | E240-E330 median {d240[n//2]:+.2f} 90% [{d240[int(.05*n)]:+.2f},{d240[int(.95*n)]:+.2f}] P(>0) {sum(d>0 for d in d240)/n:.2f}')
