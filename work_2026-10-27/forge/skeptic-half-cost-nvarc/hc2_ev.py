"""skeptic-half-cost-nvarc, step 2: expected public points of 'half-cost NVARC (64 seqs / 8 views) + earlier switch'
vs v7 (full cost, T420, rv3), with the repo's newest joint model (time-budget lens tb5 = tb4 NVARC completions on
Kaggle per-task seconds + kgmon labels, anchored to 28.98; tb3 discrete-time Qwen sim on the realistic v7 queue;
0.31 pts per Qwen solve; haircut 0.6 on the Qwen part only, NVARC part not haircut).
Half-cost changes:
  * NVARC per-task seconds x r (r = 0.61 claimed; 0.634 uncapped sum-ratio, 0.654 median from hc1; 0.70 if the
    pass-B warm start is ~10 %), TTT seconds x 0.5 (64 vs 128 sequences); NVARC points x q (quality factor).
  * votes: 8-view votes ~ Binomial(v16, 0.5) (thinning of the 16-view count), NVARC-solved floored at 1 (their
    coverage loss is inside q). Routing rv2 (lever) or rv3 on the 8-view count. Qwen rate class kept from v16.
  * routed NVARC-solved outputs whose correct grid is attempt_2 only (a1 False) lose w*(1-p)*0.9 when a Qwen grid
    overwrites attempt_2 (tb3 counts no loss; added here for both arms).
Usage: python hc2_ev.py [NR]"""
import sys, random, statistics as st, io, contextlib
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/time-budget')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
with contextlib.redirect_stdout(io.StringIO()):
    import tb3_qwen_phase_sim as S
    import tb4_nvarc_marginal as N4
import model_kaggle_labels as K

NR = int(sys.argv[1]) if len(sys.argv) > 1 else 16
OUTKG = K.build_out(99, 0)
SC = 28.98 / (sum(N4.SOLV[k] for k in N4.keys) * 100 / 120)


def completions(tasks, r=1.0, rt=1.0):
    order = sorted(tasks, key=lambda k: N4.EW[k]); t = N4.OFFS[:]; ev = []
    for k in order:
        i = min(range(4), key=lambda j: t[j]); s = t[i]
        tot = N4.TOT[k] * r; tr = N4.TR[k] * rt
        ev.append((s, s + tr, s + tot, k)); t[i] = s + tot
    return ev


def nv_pts(T, r=1.0, rt=1.0, nb=600, seed=9):
    rng = random.Random(seed); acc = 0.0
    for _ in range(nb):
        ev = completions([rng.choice(N4.keys) for _ in range(240)], r, rt)
        acc += N4.pts_at(ev, T)
    return SC * acc / nb


def thin(out, rng, on):
    res = []
    for o in out:
        o = dict(o)
        if on and 0 < o['v'] < 50:
            v8 = sum(rng.random() < 0.5 for _ in range(o['v']))
            if o['st'] == 'solved':
                v8 = max(1, v8)
            o['v16'] = o['v']; o['v'] = v8
        else:
            o['v16'] = o['v']
        res.append(o)
    return res


def routed(out, T_eff, rv):
    f = (T_eff - 5) / 640; res = []; loss = 0.0
    for o in out:
        reach = S._tm[o['t']] <= f + 1e-9; v = o['v'] if reach else 0
        if v < rv:
            v16 = o['v16'] if reach else 0
            res.append(dict(P=1.15 * o['pl'], v=v, tier=(0 if v > 0 else 1), mult=(1.0 if v16 > 0 else 0.57),
                            solved_nv=(reach and o['st'] == 'solved'), a1=o['a1'], w=o['w']))
    return res


def a2_loss(rt, admitted_frac):
    # NVARC-solved on attempt_2 only, routed with an NVARC candidate: a Qwen grid (answered ~0.9) that is wrong
    # (1 - 0.30) replaces attempt_2. Two halves; public pts = w * 100/120 / 2 per half-solve.
    return sum(x['w'] for x in rt if x['solved_nv'] and not x['a1'] and x['v'] > 0) * 2 * admitted_frac * 0.9 * 0.7 * 100 / 120 / 2


def qwen(S_sw, T_eff, rv, thin_on, kw, nr=NR):
    sol = []; los = []; adm = []
    for s in range(nr):
        rng = random.Random(1000 + s)
        rt = routed(thin(OUTKG, rng, thin_on), T_eff, rv)
        r = S.run(s, realq=True, tsw=S_sw, routed=rt, **kw)
        frac = min(1.0, r['admitted'] / max(1, 2 * len(rt)))
        sol.append(r['solves']); los.append(a2_loss(rt, frac)); adm.append((r['admitted'], 2 * len(rt)))
    return st.mean(sol), st.mean(los), st.mean(a for a, _ in adm), st.mean(b for _, b in adm)


ENG = [('v7 engine', dict()), ('v7.2 engine (PC)', dict(pc=True))]
Q = (0.90, 0.93, 0.95, 0.97, 1.00)
NV_BASE = nv_pts(420)
print(f'NVARC anchored pts, full cost: T420 {NV_BASE:.2f}; scale {SC:.3f}')
for r in (0.61, 0.654, 0.70):
    print(f'  half-cost r={r}: ' + ' '.join(f'T{T}:{nv_pts(T, r, 0.5):.2f}' for T in (240, 260, 280, 300, 330, 360, 390, 420, 450)) + '  (x q)')
for ename, kw in ENG:
    qb, lb, ab, nb = qwen(420, 420, 3, False, kw)
    print(f'\n===== {ename}: v7 baseline T420 rv3@16: NVARC {NV_BASE:.2f}, Qwen solves {qb:.1f} (admitted {ab:.0f} of {nb:.0f} routed, both halves), a2-loss {lb:.2f}')
    for hc in (1.0, 0.6):
        print(f'   E_base(haircut {hc}) = {NV_BASE + hc * 0.31 * qb - lb:.2f}')
    for r in (0.61, 0.654, 0.70):
        for rv in (2, 3):
            rows = []
            for Ssw in (240, 260, 280, 300, 330, 360, 390, 420, 450):
                T_eff = 5 + (Ssw - 5) / r
                nv = nv_pts(Ssw, r, 0.5)
                qs, ls, a, n = qwen(Ssw, T_eff, rv, True, kw)
                rows.append((Ssw, nv, qs, ls, a, n))
            print(f'  r {r} rv{rv}@8views:')
            for Ssw, nv, qs, ls, a, n in rows:
                d = {(q, hc): q * nv + hc * 0.31 * qs - ls - (NV_BASE + hc * 0.31 * qb - lb) for q in Q for hc in (1.0, 0.6)}
                print(f'    S{Ssw}: NVARC(q=1) {nv:5.2f} ({nv - NV_BASE:+.2f}) Qwen {qs:5.1f} ({qs - qb:+5.1f} solves; adm {a:5.1f}/{n:5.1f}) a2-loss {ls:.2f} | '
                      'dE hc0.6 ' + ' '.join(f'q{q:.2f}:{d[(q, 0.6)]:+.2f}' for q in Q) + ' | hc1.0 q.95 {:+.2f} q1 {:+.2f}'.format(d[(0.95, 1.0)], d[(1.0, 1.0)]))
            best = {}
            for q in Q:
                b = max(rows, key=lambda x: q * x[1] + 0.6 * 0.31 * x[2] - x[3])
                best[q] = (b[0], q * b[1] + 0.6 * 0.31 * b[2] - b[3] - (NV_BASE + 0.6 * 0.31 * qb - lb))
            print('    best S per q (hc0.6): ' + ' '.join(f'q{q:.2f}->S{b[0]} {b[1]:+.2f}' for q, b in best.items()))
            # breakeven q at the best S (hc 0.6)
            bq = None
            for qq in [x / 1000 for x in range(850, 1001)]:
                b = max(q_ * 0 + (qq * x[1] + 0.6 * 0.31 * x[2] - x[3]) for q_, x in [(0, row) for row in rows])
                if b - (NV_BASE + 0.6 * 0.31 * qb - lb) >= 0:
                    bq = qq; break
            print(f'    breakeven q (hc0.6, best S): {bq}')
