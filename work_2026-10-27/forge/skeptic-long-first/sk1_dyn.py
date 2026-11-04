#!/usr/bin/env python3
"""skeptic of 'long-single-test-first' (r2): DYNAMIC Qwen-phase simulation instead of the static token walk.

Why: ro4/ro8/ro13 price r2 - r1 with a static walk in which the 12 outputs after the budget runs out are worth a flat
0.5 x value. Under r1 the 5 long outputs per half sit exactly in that swept zone at x0.88, so the r2-r1 increment is
mostly "long at 1.0 instead of 0.5". In v7's code the late admissions instead get cap_time = (sweep_at - now - 60) x
rate x 0.85 and admission stops 20 min before the sweep; a cheap natural finisher (21-31K) survives a late
admission much better than a 51-63K candidate trace. So the 0.5 is wrong in both directions; simulate it.

Engine = time-budget lens tb3_qwen_phase_sim.run() (copied, read-only source): decode R(C,ctx) = (556 - 4.3 ctx_K)
x (C/24)^0.8 x speed x 0.93, prefill 1,500 tok/s with decode at 10 % while it runs, v7 policy (C 24, cap_time,
admit margin 20, sweep 12, sweep answer 3,072), optional prefix caching (v7.2: re-prefill = 1,500-token tail).
Queue = the ro4 eval2 half queue (126 outputs at T420, rv3) x 2 halves, ordered by v7 / r1 / r2 / LF keys
(route_patch.py definitions). Outcomes per output:
  REAL   = its own realized 61K trace; G2-45K-only outputs: the 45K natural trace if natural, else a draw from the
           ro4 G2->61K pair class; untraced: a draw from its tier's 61K traces.
  SMOOTH = every output draws a profile from its GROUP pool (cand small / cand big / v0 multi / v0 nt1 / v0 nt1
           long), long pool shrunk toward the v0 parent with a = 4 (prob 4/9 parent), = ro7's convention.
Forced commits: expected success = tier forced precision (61K data) x pf(cut)/0.07 (tb3 pf: 0.07 >= 24K, 0.04 >= 4K).
Long-group scenarios (SMOOTH only): data (own 5/9 + parent 4/9), raw (own only), null (= single-test v0 without
the long effect: draws from the non-long single-test v0 pool), zero (no natural solves; forced lottery only).
Points: 0.607 per w-solve in one half (ro4 PTS = 100/120 x bm4 ALPHA 0.728) -> per-run w-solves / 2 x 0.607."""
import contextlib, io, json, math, os, random, statistics as st, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
RO = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/routing-order/'
os.environ['BM4_QUIET'] = '1'
sys.path.insert(0, RO)
with contextlib.redirect_stdout(io.StringIO()):
    import ro4_sim as S

INF = 10 ** 9
CAP, ANS, SWA, MML = 61440, 6144, 3072, 81920
T = S.T
Q = S.build_queue()
PTS = S.PTS
LONG_MIN = 14000


def long1(x):
    return x['v'] == 0 and x['n_test'] == 1 and x['ptok'] >= LONG_MIN


def group(x):
    if x['v'] > 0:
        return 'cand big' if x['cells'] >= 600 else 'cand small'
    if x['n_test'] > 1:
        return 'v0 multi'
    return 'v0 nt1 long' if x['ptok'] >= LONG_MIN else 'v0 nt1'


def pf(t):
    return 0.07 if t >= 24000 else (0.04 if t >= 4000 else 0.0)


# ---- forced precision by tier (61K realized)
def _fp(pred):
    f = [T[x['k']]['q61'] for x in Q if 'q61' in T[x['k']] and pred(x) and T[x['k']]['q61']['mode'] != 'natural']
    return sum(r['correct'] for r in f) / max(1, len(f)), len(f)


FP_CAND, n_fc = _fp(lambda x: x['v'] > 0)
FP_V0, n_f0 = _fp(lambda x: x['v'] == 0)


# ---- per-item own profile options: list of (L_natural or INF, ok)
def prof_of_q61(q):
    return (q['s1'] if q['mode'] == 'natural' else INF, bool(q['correct']))


def own_options(x):
    r = T[x['k']]
    if 'q61' in r:
        return [prof_of_q61(r['q61'])]
    if 'q45' in r:
        a = r['q45']
        if a['mode'] == 'natural':
            return [(a['s1'], bool(a['correct']))]
        return [prof_of_q61(q) for q in S.pairs[(False, bool(a['correct']))]]
    return None


TIER_POOL = {'cand': [prof_of_q61(T[x['k']]['q61']) for x in Q if x['v'] > 0 and 'q61' in T[x['k']]],
             'v0': [prof_of_q61(T[x['k']]['q61']) for x in Q if x['v'] == 0 and 'q61' in T[x['k']]]}
GPOOL = collections.defaultdict(list)
for x in Q:
    o = own_options(x)
    if o and not (x['v'] > 0 and x['nv'] == 'solved'):
        GPOOL[group(x)].append(o)          # each member = its option list (drawn uniformly inside)
V0_PARENT = [o for g in ('v0 multi', 'v0 nt1', 'v0 nt1 long') for o in GPOOL[g]]


def draw_member(pool, rng):
    o = rng.choice(pool)
    return rng.choice(o)


def make_profile(x, rng, model, long_scn):
    g = group(x)
    if model == 'REAL' or (x['v'] > 0 and x['nv'] == 'solved'):
        o = own_options(x) or TIER_POOL['cand' if x['v'] > 0 else 'v0']
        return rng.choice(o)
    if g == 'v0 nt1 long':
        if long_scn == 'raw':
            return draw_member(GPOOL[g], rng)
        if long_scn == 'null':
            return draw_member(GPOOL['v0 nt1'], rng)
        if long_scn == 'zero':
            return (INF, False)
        n = len(GPOOL[g])
        return draw_member(GPOOL[g], rng) if rng.random() < n / (n + 4.0) else draw_member(V0_PARENT, rng)
    if g.startswith('v0'):
        n = len(GPOOL[g])
        return draw_member(GPOOL[g], rng) if rng.random() < n / (n + 4.0) else draw_member(V0_PARENT, rng)
    return draw_member(GPOOL[g], rng)


def value(x, correct_prob):
    """expected w-solve gain of an answer that is right with prob correct_prob"""
    if x['v'] > 0 and x['nv'] == 'solved':
        return -x['w'] * (1 - correct_prob) if x['a2_only'] else 0.0
    return x['w'] * correct_prob


ORD = {
    'v7': lambda x: (x['v'] == 0, x['v'], x['ptok']),
    'r1': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, not long1(x), x['v'], x['ptok']),
    'r2': lambda x: (not long1(x), x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'] == 0 and x['n_test'] > 1, x['v'], x['ptok']),
    'LF': lambda x: (not long1(x), x['v'] == 0, x['v'], x['ptok']),
    'B': lambda x: (x['v'] == 0, x['v'] > 0 and x['cells'] >= 600, x['v'], x['ptok']),
}


def build_run_queue(seed, model, long_scn, n_long_keep=5):
    rng = random.Random(seed * 1000003 + 17)
    items = []
    for half in range(2):
        longs = [x for x in Q if long1(x)]
        keep = set(id(x) for x in rng.sample(longs, n_long_keep)) if n_long_keep < len(longs) else set(id(x) for x in longs)
        for x in Q:
            if long1(x) and id(x) not in keep:
                continue
            L, ok = make_profile(x, rng, model, long_scn)
            fp = FP_CAND if x['v'] > 0 else FP_V0
            items.append(dict(x, half=half, P=x['ptok'] + 60, L=L, ok=ok, fp=fp, A=1800, grp=group(x)))
    return items


def engine(queue, speed=1.0, pc=False, handoff=8.5, end=700.0, sweep_m=12.0, admit_m=20.0, factor=0.85, conc=24,
           dt=5.0, decode_share=0.10, prate=1500.0, speed0=0.93, pc_tail=1500, kv_cap=1.122e6):
    t = (420 + handoff) * 60.0; E = end * 60.0; SW = E - sweep_m * 60; AD = SW - admit_m * 60; SDL = E - 90
    nq = len(queue)
    speed *= speed0
    qi = 0; seqs = []; pre = []
    rate = 15.0; gain = 0.0; swept = False
    adm_grp = collections.Counter(); nat_grp = collections.Counter(); gain_grp = collections.Counter()
    kv_over = kv_tot = 0.0
    adm_time = {}
    while True:
        while qi < nq and len(seqs) < conc and t < AD:
            capt = int(max(0, SW - t - 60) * rate * factor)
            pr = queue[qi]; qi += 1
            cap = max(512, min(CAP, MML - pr['P'] - ANS - 200, capt))
            s = dict(pr, cap=cap, tok=0, ph='pre1', t0=t, need=0)
            seqs.append(s); pre.append([s, pr['P']])
            adm_grp[pr['grp']] += 1
            if pr['grp'] == 'v0 nt1 long':
                adm_time.setdefault('long', []).append((t / 60.0, cap))
        if t >= SW and not swept:
            swept = True
            for s in seqs:
                if s['ph'] in ('dec', 'pre1', 'pre2', 'ans'):
                    s['ph'] = 'swpre'
                    s['cut'] = s['tok']
                    pre[:] = [x for x in pre if x[0] is not s]
                    if s['tok'] < 60:
                        s['ph'] = 'gone'; continue
                    pre.append([s, (pc_tail if pc else s['P'] + s['tok'])])
                    s['need'] = min(SWA, s['A'])
            seqs[:] = [s for s in seqs if s['ph'] != 'gone']
        if swept and (not seqs or t >= SDL):
            break
        if not seqs and qi >= nq:
            break
        budget = prate * dt
        pend = sum(x[1] for x in pre)
        busy = min(1.0, pend / budget) if budget else 0
        used = budget
        while pre and used > 0:
            x = pre[0]; d = min(x[1], used); x[1] -= d; used -= d
            if x[1] <= 0:
                pre.pop(0); s = x[0]
                s['ph'] = {'pre1': 'dec', 'pre2': 'ans', 'swpre': 'swans'}[s['ph']]
        kv = sum(s['P'] + s['tok'] for s in seqs)
        kv_tot += dt
        if kv > kv_cap:
            kv_over += dt
        dec = [s for s in seqs if s['ph'] in ('dec', 'ans', 'swans')]
        C = len(dec)
        if C:
            ctx = sum(s['P'] + s['tok'] for s in dec) / C / 1000
            R = max(60.0, 556 - 4.3 * ctx) * (C / 24) ** 0.8 * speed
            R *= (1 - (1 - decode_share) * busy)
            per = R * dt / C
            for s in dec:
                if s['ph'] == 'dec':
                    lim = min(s['L'], s['cap'])
                    s['tok'] = min(lim, s['tok'] + per)
                    if s['tok'] >= lim:
                        el = t + dt - s['t0']
                        if s['tok'] > 2000 and el > 60:
                            rate = 0.8 * rate + 0.2 * (s['tok'] / el)
                        if s['L'] <= s['cap']:
                            s['ph'] = 'done'
                            g = value(s, 1.0 if s['ok'] else 0.0)
                            gain += g; gain_grp[s['grp']] += g; nat_grp[s['grp']] += 1
                        else:
                            s['ph'] = 'pre2'
                            pre.append([s, (pc_tail if pc else s['P'] + s['tok'])])
                            s['need'] = min(ANS, s['A'])
                elif s['ph'] in ('ans', 'swans'):
                    s['need'] -= per
                    if s['need'] <= 0:
                        cut = s.get('cut', s['tok'])
                        # a forced trace that was a realized forced-correct at the full cap keeps it only near the full cap
                        if s['L'] >= INF and s['ok'] and cut >= 0.9 * min(CAP, MML - s['P'] - ANS - 200):
                            p = 1.0
                        else:
                            p = s['fp'] * pf(cut) / 0.07
                        g = value(s, p)
                        gain += g; gain_grp[s['grp']] += g
                        s['ph'] = 'done'
            seqs[:] = [s for s in seqs if s['ph'] != 'done']
        t += dt
    return dict(gain=gain, admitted=qi, adm=adm_grp, nat=nat_grp, ggrp=gain_grp, kv_over=kv_over / max(1, kv_tot),
                long_adm=adm_time.get('long', []))


def runs(order, model, long_scn, N, speed, pc, n_long_keep=5):
    out = []
    for s in range(N):
        items = build_run_queue(s, model, long_scn, n_long_keep)
        items.sort(key=lambda x: (ORD[order](x), x['k'], x['half']))
        out.append(engine(items, speed=speed, pc=pc))
    return out


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    lines = []
    pr = lambda s: (print(s, flush=True), lines.append(s))
    pr(f'queue per half {len(Q)}; long single-test v0 per half {sum(long1(x) for x in Q)}; forced precision cand '
       f'{FP_CAND:.3f} (n {n_fc}) v0 {FP_V0:.3f} (n {n_f0}); group pools ' +
       ', '.join(f'{g} {len(v)}' for g, v in sorted(GPOOL.items())))
    for g, v in sorted(GPOOL.items()):
        flat = [p for o in v for p in o]
        nc = sum(1 for o in v for p in o if p[0] < INF and p[1]) / sum(len(o) for o in v)
        pr(f'   pool {g:12s}: members {len(v):3d}  natural-correct share {nc:.3f}  (option-weighted)')
    scen = [('REAL', 'data'), ('SMOOTH', 'data'), ('SMOOTH', 'raw'), ('SMOOTH', 'null'), ('SMOOTH', 'zero')]
    for pc in (False, True):
        for speed in (1.0, 1.15, 1.3):
            pr(f'\n===== engine speed x{speed}  prefix caching {"ON (v7.2)" if pc else "off (v7/v7.1)"}  N {N}')
            for model, ls in scen:
                res = {o: runs(o, model, ls, N, speed, pc) for o in ('v7', 'r1', 'r2', 'LF')}
                def d(a, b):
                    x = [ra['gain'] - rb['gain'] for ra, rb in zip(res[a], res[b])]
                    return PTS * st.mean(x) / 2, PTS * (st.pstdev(x) / len(x) ** 0.5) / 2
                la = {o: st.mean(r['adm']['v0 nt1 long'] for r in res[o]) for o in res}
                ln = {o: st.mean(r['nat']['v0 nt1 long'] for r in res[o]) for o in res}
                adm = {o: st.mean(r['admitted'] for r in res[o]) for o in res}
                kvo = {o: st.mean(r['kv_over'] for r in res[o]) for o in res}
                r2r1, e1 = d('r2', 'r1'); lfv7, e2 = d('LF', 'v7'); r1v7, e3 = d('r1', 'v7'); r2v7, e4 = d('r2', 'v7')
                pr(f'  {model:6s} long={ls:4s} | pts r2-r1 {r2r1:+.2f}+-{e1:.2f}  LF-v7 {lfv7:+.2f}+-{e2:.2f}  '
                   f'r1-v7 {r1v7:+.2f}  r2-v7 {r2v7:+.2f} | admitted v7 {adm["v7"]:.1f} r1 {adm["r1"]:.1f} r2 {adm["r2"]:.1f}'
                   f' | long admitted/natural per run: v7 {la["v7"]:.1f}/{ln["v7"]:.1f} r1 {la["r1"]:.1f}/{ln["r1"]:.1f} '
                   f'r2 {la["r2"]:.1f}/{ln["r2"]:.1f} | KV>1.12M time share v7 {kvo["v7"]:.1%} r2 {kvo["r2"]:.1%}')
    # prevalence: 3 long per half (training-set rate 2.2% of tasks ~ 2.6 per half) instead of 5
    pr('\n===== prevalence 3 long per half (instead of 5), SMOOTH long=data')
    for pc, speed in ((False, 1.0), (True, 1.15)):
        res = {o: runs(o, 'SMOOTH', 'data', N, speed, pc, n_long_keep=3) for o in ('r1', 'r2')}
        x = [a['gain'] - b['gain'] for a, b in zip(res['r2'], res['r1'])]
        pr(f'  speed x{speed} pc {pc}: r2-r1 {PTS * st.mean(x) / 2:+.2f} +- {PTS * st.pstdev(x) / len(x) ** 0.5 / 2:.2f} pts')
    # where r1 admits its long outputs (minutes after cell 1, cap given) at v7 speed, SMOOTH data, first 5 seeds
    pr('\n===== r1: admission minute and cap of the long outputs (seeds 0-4), speed x1.0 and x1.15+PC')
    for pc, speed in ((False, 1.0), (True, 1.15)):
        rr = runs('r1', 'SMOOTH', 'data', 5, speed, pc)
        pr(f'  speed x{speed} pc {pc}: ' + ' | '.join(', '.join(f'{m:.0f}m/{c / 1e3:.0f}K' for m, c in r['long_adm']) or '-' for r in rr))
    open(os.path.join(HERE, 'sk1_dyn_output.txt'), 'w').write('\n'.join(lines))
