"""half-cost-skeptic, part 1: does half-cost NVARC (64 TTT seqs / 8 views, time x k) with an earlier switch buy enough
Qwen value to beat v7 (full-cost NVARC, T_switch 420)?

Reuses the repo's own machinery unchanged (read-only imports):
  - NVARC side: tb4_nvarc_marginal (Kaggle full-cost per-task seconds argszeroreg dev120, kgmon top-2 labels, cheap-first,
    4 ranks, partial credit for tasks in decode), anchored to the stock NVARC mean 28.98 exactly as tb5 does.
    Half-cost = every per-task time (train and total) x k, NVARC points x q.
  - Qwen side: tb3_qwen_phase_sim.run (v7 policy, measured engine, realistic queue from the 104 measured 61,440-cap
    traces), queue routed from build_out(99, 0) labels exactly as tb5, Qwen starting at T + 8.5 min.
    Half-cost changes to the queue: reach map with times x k; NVARC votes thinned to 8 views (Binomial(v, 0.5),
    floor 1); outputs NVARC loses (prob 1 - q among solved ones) become failed with 1 vote (so Qwen can recover them).
  - Points: 0.31 per Qwen solve (bm10), haircut 0.6 on the Qwen part only (tb5 convention; NVARC anchored to LB).
  - a2 displacement: a routed NVARC-solved output whose right grid is only attempt_2 (a1 False) loses its credit when
    Qwen answers it wrongly (v7 merge: Qwen grid -> attempt_2 for every routed output with a candidate; A3 never fires
    below route_votes 3). Charged at 0.31 x 0.7 per admitted such output (Qwen ~30% right), not haircut.
Usage: python hc1_halfcost_joint.py [N_seeds]
"""
import sys, random, statistics as st, math
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/time-budget')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/own_results')
sys.path.insert(0, r'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research2/adv_tswitch')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import tb3_qwen_phase_sim as S
    import tb4_nvarc_marginal as N4
    import model_kaggle_labels as K
    import model_v4h as M

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
OUTKG = K.build_out(99, 0)
TM = K.kaggle_tm(M.order)          # eval2 Kaggle per-task time fraction map (cheap-first proxy order)


# ------------------------------------------------------------------ NVARC side (tb4 machinery, times x k)
def completions_k(tasks, k):
    order = sorted(tasks, key=lambda t: N4.EW[t]); tt = N4.OFFS[:]; ev = []
    for t in order:
        r = min(range(4), key=lambda i: tt[i])
        s = tt[r]; ev.append((s, s + k * N4.TR[t], s + k * N4.TOT[t], t)); tt[r] = s + k * N4.TOT[t]
    return ev


SC = 28.98 / (sum(N4.SOLV[t] for t in N4.keys) * 100 / 120)


def nvarc_pts(T, k, nb=1500, seed=9):
    rng = random.Random(seed); v = 0.0
    for _ in range(nb):
        ev = completions_k([rng.choice(N4.keys) for _ in range(240)], k)
        v += N4.pts_at(ev, T)
    return v / nb * SC


# ------------------------------------------------------------------ Qwen side
def routed_half(T, k, q, thin, rv, rng):
    f = (T - 5) / (640 * k); res = []
    for o in OUTKG:
        r = TM[o['t']] <= f + 1e-9
        st_ = o['st']; v = o['v'] if r else 0; a1 = o['a1']
        if r and st_ == 'solved' and rng.random() > q:      # NVARC loses this output at half cost
            st_ = 'failed'; v = 1
        elif r and thin and 0 < v < 99:
            v = max(1, sum(rng.random() < 0.5 for _ in range(v)))
        if v < rv:
            res.append(dict(P=1.15 * o['pl'], v=v, tier=(0 if v > 0 else 1), mult=(1.0 if v > 0 else 0.57),
                            solved_nv=(r and st_ == 'solved'), a2risk=(r and st_ == 'solved' and not a1)))
    return res


_LASTQ = []


def real_queue_rec(rng, k=8, routed=None):      # = tb3 real_queue, plus the a2risk flag carried through
    q = []
    for half in range(2):
        for o in routed:
            i = min(range(len(S.PROF_BY_P)), key=lambda j: abs(S.PROF_BY_P[j]['P'] - o['P']))
            lo = max(0, min(len(S.PROF_BY_P) - k, i - k // 2))
            pr = dict(rng.choice(S.PROF_BY_P[lo:lo + k]))
            pr.update(P=int(o['P']) + 60, mult=o['mult'], tier=o['tier'], v=o['v'], a2risk=o['a2risk'])
            if o['solved_nv']:
                pr['ok'] = False; pr['mult'] = 0.0
            if pr['ok'] and rng.random() > pr['mult']:
                pr['ok'] = False
            q.append(pr)
    q.sort(key=lambda x: (x['tier'], x['v'], x['P']))
    _LASTQ[:] = [q]
    return q


S.real_queue = real_queue_rec


def qwen(T, k, q, thin, rv, eng, ns=NS):
    sol = []; pen = []; adm = []; qlen = []
    for s in range(ns):
        rng = random.Random(1000 + s)
        rt = routed_half(T, k, q, thin, rv, rng)
        r = S.run(s, realq=True, tsw=T, routed=rt, **eng)
        Q = _LASTQ[0]
        n_a2 = sum(1 for x in Q[:r['admitted']] if x['a2risk'])
        sol.append(r['solves']); pen.append(0.31 * 0.7 * n_a2); adm.append(r['admitted']); qlen.append(len(Q))
    return st.mean(sol), st.mean(pen), st.mean(adm), st.mean(qlen)


ENG = {'v7': dict(), 'v7.2 (PC)': dict(pc=True)}
QS = (0.90, 0.93, 0.95, 0.97, 1.00)

if __name__ == '__main__':
    EN = sys.argv[2] if len(sys.argv) > 2 else 'v7'
    nv420 = nvarc_pts(420, 1.0)
    print(f'NVARC anchored public pts: full-cost T420 {nv420:.2f}')
    if EN == 'v7':
        for k in (0.61, 0.66, 0.72):
            print(f'  half-cost k={k}: ' + ' '.join(f'T{T}:{nvarc_pts(T, k, nb=600):.2f}' for T in (240, 260, 280, 300, 330, 360, 400, 420)))
    for ename, eng in ((n, e) for n, e in ENG.items() if n.startswith(EN)):
        b_sol, b_pen, b_adm, b_ql = qwen(420, 1.0, 1.0, False, 3, eng)
        print(f'\n===== engine {ename}: BASELINE v7 full-cost T420 rv3: Qwen solves {b_sol:.2f} admitted {b_adm:.1f}/{b_ql:.0f} '
              f'a2-pen {b_pen:.2f} | E(hc1) {nv420 + 0.31 * b_sol - b_pen:.2f} E(hc0.6) {nv420 + 0.186 * b_sol - b_pen:.2f}')
        for k in (0.61, 0.66):
            for T in (260, 300, 340, 420):
                nvk = nvarc_pts(T, k, nb=600)
                for thin, rv in (((False, 3), (True, 2), (True, 3)) if k == 0.61 else ((True, 2),)):
                    rows = []
                    for q in (0.90, 0.95, 1.00):
                        sol, pen, adm, ql = qwen(T, k, q, thin, rv, eng)
                        d1 = q * nvk + 0.31 * sol - pen - (nv420 + 0.31 * b_sol - b_pen)
                        d6 = q * nvk + 0.186 * sol - pen - (nv420 + 0.186 * b_sol - b_pen)
                        rows.append((q, sol, adm, ql, pen, d1, d6))
                    # interpolate breakeven q for the haircut 0.6 delta (linear in q between the scanned points)
                    def be(idx):
                        pts = [(r[0], r[idx]) for r in rows]
                        for (qa, da), (qb, db) in zip(pts, pts[1:]):
                            if da <= 0 <= db or da >= 0 >= db:
                                return qa + (qb - qa) * (0 - da) / (db - da) if db != da else qa
                        return None
                    b6, b1 = be(6), be(5)
                    lab = f'k{k} T{T} {"thin8" if thin else "votes16"} rv{rv}'
                    print(f'  {lab:28s} nvarc(q=1) {nvk:.2f} | ' + ' | '.join(
                        f'q{r[0]:.2f}: Qs {r[1]:5.2f} adm {r[2]:5.1f}/{r[3]:.0f} pen {r[4]:.2f} d {r[5]:+.2f}/{r[6]:+.2f}' for r in rows)
                        + f' | breakeven q (hc1 / hc0.6) {b1 if b1 is None else round(b1, 3)} / {b6 if b6 is None else round(b6, 3)}')
