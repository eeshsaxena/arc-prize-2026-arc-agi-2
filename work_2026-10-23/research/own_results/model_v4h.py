"""Reconciliation model for hybrid v4h (public LB 31.53) and knob ranking.
eval2 (120 tasks / 172 outputs) is the proxy for ONE public-LB half (120 tasks). Per-task scoring.
NVARC component is anchored to the measured stock-NVARC public mean 28.98 (sd 1.65);
Qwen component is simulated output-by-output with G2/G2c rates."""
import json, math

B = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/'
ch = json.load(open(B + 'hybrid/rehearsal/ev2_ch.json'))
stt = json.load(open(B + 'qwen38/nvarc_eval2_peroutput.json'))
rf = {r['key']: r for r in json.load(open(B + 'qwen38/route_feats_eval2.json'))}


def ntok(g):
    return len(g) * (len(g[0]) + 1) if len(g) else 0


def ew(task):
    tt = sum(ntok(p['input']) + ntok(p['output']) for p in task['train'])
    r = sorted(ntok(p['output']) / max(1, ntok(p['input'])) for p in task['train'])
    ratio = r[len(r) // 2]
    te = sum(ntok(t['input']) * (1 + ratio) for t in task['test'])
    return tt * 16 + te * 8 * len(task['test'])


order = sorted(ch, key=lambda k: ew(ch[k]))


def plen(t, i):
    return 2.6 * (sum(ntok(p['input']) + ntok(p['output']) for p in ch[t]['train']) + ntok(ch[t]['test'][i]['input']))


OUT = []
for t in ch:
    n = len(ch[t]['test'])
    for i in range(n):
        k = f'{t}_{i}'
        r = rf[k]
        OUT.append(dict(k=k, t=t, w=1.0 / n, st=stt[k], v=r.get('top_votes') or 0, a1=r.get('a1_ok', False),
                        pl=plen(t, i)))


def time_frac_map(gamma):
    """cumulative TIME fraction per task in cheap-first order if task time ~ work_proxy**gamma"""
    tw = [ew(ch[k]) ** gamma for k in order]
    T = sum(tw)
    c = 0
    m = {}
    for k, x in zip(order, tw):
        c += x
        m[k] = c / T
    return m


P = dict(
    T_switch=330, gamma=0.8,        # task time ~ proxy**gamma (1.0 = proxy exact; <1 = fixed overhead + decode caps)
    nv_full_min=640,                # NVARC pass-A work minutes for the whole hidden set (stock run 645 wall)
    nv_setup=5, handoff=14,         # NVARC start-up; grace(2)+cell8(3)+routing(1)+vLLM cold start(8-9)
    end_sweep=692, drain=12,        # sweep at 12h-20min-8min; ramp/drain/prefill-dip minutes lost
    R=385,                          # Kaggle aggregate tok/s at 45K-cap contexts (Kaggle decode-only 479 @KV30-52% = rental; rental G2 0-160 min avg 398 incl. commit-prefill dips)
    tok_out=43000,                  # mean completion tokens per routed output at 45K cap (G2: 42951)
    p0=0.30, p1=0.17, p_unr=0.17,   # Qwen single-attempt rates: low-vote tier, no-cand (reached), unreached
    p_nv_solved=0.33,               # Qwen rate on outputs NVARC solves (pure-Qwen case only)
    rate_mult=1.0, tok_mult=1.0,    # cap scenarios
    route_votes=4,
    blank_solve=0.06,               # full-config NVARC solve prob on V100-blank (seq-3072-skipped) outputs
    nv_mean=28.98, nv_sd=1.65,
    sweep_frac=0.5,                 # swept partial traces worth this fraction of a full attempt
    a2_second_commit=0.0,           # extra solve prob from a 2nd forced-commit sample into an empty attempt_2
    conc=24, alpha=1.0,             # alpha: hidden/eval2 transfer of the Qwen gain
)


def run(**kw):
    p = dict(P, **kw)
    tm = time_frac_map(p['gamma'])
    f_time = max(0.0, min(1.0, (p['T_switch'] - p['nv_setup']) / p['nv_full_min'])) if p['T_switch'] > 0 else 0.0

    def nv_out(o):
        return 1.0 if o['st'] == 'solved' else (p['blank_solve'] if o['st'] == 'blank' else 0.0)

    full = sum(o['w'] * nv_out(o) for o in OUT)

    def reached(o):
        return p['T_switch'] > 0 and tm[o['t']] <= f_time + 1e-9

    cut = sum(o['w'] * nv_out(o) for o in OUT if reached(o))
    k = cut / full
    nv_pts = p['nv_mean'] * k
    qstart = (p['T_switch'] + p['handoff']) if p['T_switch'] > 0 else 15
    qmin = max(0, p['end_sweep'] - qstart - p['drain'])
    N = p['R'] * qmin * 60 / (p['tok_out'] * p['tok_mult'])
    Nh = N / 2
    Nsweep = p['conc'] / 2
    q = []
    for o in OUT:
        r = reached(o)
        v = o['v'] if r else 0
        if v < p['route_votes']:
            if v > 0:
                pr = p['p0']
            elif p['T_switch'] == 0:
                pr = {'solved': p['p_nv_solved'], 'failed': p['p0'], 'blank': p['p1']}[o['st']]
            else:
                pr = p['p1'] if r else p['p_unr']
            q.append(((1 if v == 0 else 0), v, o['pl'], o, r, min(1.0, pr * p['rate_mult'])))
    q.sort(key=lambda x: (x[0], x[1], x[2]))
    gain = var = 0.0
    tier0 = sum(1 for x in q if x[0] == 0)
    for j, (tier, v, pl, o, r, pr) in enumerate(q):
        frac = min(1.0, max(0.0, Nh - j))
        if frac <= 0:
            frac = min(1.0, max(0.0, Nh + Nsweep - j)) * p['sweep_frac']
            if frac <= 0:
                break
        solved_nv = r and o['st'] == 'solved'
        if not solved_nv:
            g = min(1.0, pr + (p['a2_second_commit'] if v == 0 else 0.0))
            gain += frac * o['w'] * g
            var += frac * o['w'] ** 2 * g * (1 - g)
        elif not o['a1']:
            gain -= frac * o['w'] * (1 - pr)
            var += frac * o['w'] ** 2 * pr * (1 - pr)
    q_pts = p['alpha'] * 100 * gain / 120
    sd = math.sqrt((p['nv_sd'] ** 2) * max(k, 0.05) + (100 / 120) ** 2 * var)
    E = nv_pts + q_pts
    return dict(T=p['T_switch'], f_time=round(f_time, 3), nv_keep=round(k, 3), nv_pts=round(nv_pts, 2),
                N_hidden=round(N), half_queue=len(q), half_tier0=tier0, q_pts=round(q_pts, 2), E=round(E, 2),
                sd=round(sd, 2), P_le_31_53=round(0.5 * (1 + math.erf((31.53 - E) / (sd * math.sqrt(2)))), 3))


if __name__ == '__main__':
    print('=== base (v4h as built, central assumptions) ===')
    print(run())
    print('=== waterfall: 10-07 projection assumptions -> realistic ===')
    proj = dict(R=389, gamma=1.0, blank_solve=0.0, p0=0.33, p1=0.18, p_unr=0.18, handoff=10, drain=5)
    steps = [('projection-like: rental R=389, time=proxy, V100 NVARC, G2 rates .33/.18, handoff 10', proj),
             ('+ Kaggle throughput R=385 (Kaggle decode = rental; G2 avg incl. prefill dips)', dict(proj, R=385)),
             ('+ real handoff 14 min + drain 12', dict(proj, R=385, handoff=14, drain=12)),
             ('+ shrink G2 rates to .30/.17', dict(gamma=1.0, blank_solve=0.0)),
             ('+ full-config NVARC solves 6% of V100-blank big outputs', dict(gamma=1.0)),
             ('+ task time ~ proxy^0.8 (fixed overhead, decode caps)', dict())]
    for name, kw in steps:
        print(f'{name:88s}', run(**kw))
    print('=== sensitivity of base ===')
    for kw in [dict(gamma=0.6), dict(gamma=1.0), dict(R=300), dict(R=340), dict(R=430), dict(blank_solve=0.0),
               dict(blank_solve=0.12), dict(p0=0.25, p1=0.14, p_unr=0.14), dict(p0=0.33, p1=0.18, p_unr=0.18),
               dict(alpha=0.85), dict(alpha=1.15)]:
        print(kw, run(**kw))
    print('=== knob: T_switch (gamma 0.8 | 1.0 | 0.6) ===')
    for T in (240, 270, 300, 330, 360, 390, 420, 450, 480, 540, 600):
        print(T, run(T_switch=T), '| g1.0 E', run(T_switch=T, gamma=1.0)['E'], '| g0.6 E', run(T_switch=T, gamma=0.6)['E'],
              '| R340 E', run(T_switch=T, R=340)['E'], '| R430 E', run(T_switch=T, R=430)['E'])
    print('=== knob: cap ===')
    print('45K base', run())
    print('v4 (61440, max-len 65536 => ~52-56K eff): rate x1.12 tok x1.15 R 373', run(rate_mult=1.12, tok_mult=1.15, R=373))
    print('v4 pessimistic: rate x1.03 tok x1.15 R 365', run(rate_mult=1.03, tok_mult=1.15, R=365))
    print('v4 optimistic: rate x1.25 tok x1.15 R 373', run(rate_mult=1.25, tok_mult=1.15, R=373))
    print('true 60K (max-len 81920): rate x1.38 tok x1.27 R 347', run(rate_mult=1.38, tok_mult=1.27, R=347))
    print('true 60K pessimistic: rate x1.15', run(rate_mult=1.15, tok_mult=1.27, R=347))
    print('32K cap: rate x0.80 tok x0.76 R 420', run(rate_mult=0.80, tok_mult=0.76, R=420))
    print('=== knob: route_votes ===')
    for rv in (2, 3, 4, 5, 6, 8):
        print(rv, run(route_votes=rv))
    print('=== knob: throughput ===')
    for R in (300, 340, 385, 420, 460):
        print(R, run(R=R))
    print('=== knob: 2nd forced-commit sample into empty attempt_2 of no-candidate outputs ===')
    for a in (0.01, 0.02, 0.04):
        print(a, run(a2_second_commit=a, tok_mult=1.03))
    print('=== pure Qwen (no NVARC) ===')
    for pns in (0.30, 0.38):
        print(pns, run(T_switch=0, p_nv_solved=pns))
    print('=== later T_switch + true 60K ===')
    for T in (360, 390, 420):
        print(T, run(T_switch=T, rate_mult=1.38, tok_mult=1.27, R=347))
