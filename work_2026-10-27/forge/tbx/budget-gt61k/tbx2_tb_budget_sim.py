"""tbx2 (critic item 4, part 2): Qwen phase under TB (inline commit) with a per-request thinking budget of 61,440 vs
69,632 vs max-fit, on ONE simulator that joins the two existing machines:
  * tb3's queue, clock and policy (forge/time-budget/tb3_qwen_phase_sim.py, imported read-only): the realistic v7
    queue (real_queue: 252 routed outputs over both halves, tier 0 = votes 1-2 first at mult 1.0, tier 1 = blank /
    unreached at mult 0.57, NVARC-solved outputs count 0), T_switch 420 + 8.5 min handoff, qwen end 700, sweep 12 min
    before the end, admission closes 20 min before the sweep, cap = min(budget, length cap, cap_time) with
    cap_time = (sweep - now - 60 s) x rate x 0.85 and rate = v7's EMA, forced-commit value pf(cut) (0.07 at >= 24K),
    the deadline sweep re-prefills every in-flight trace (ship spec: unchanged under TB), lost after end - 90 s;
  * el2's engine (forge/engine-layout/el2_kv_pressure_sim.py, constants imported read-only): TP4 block pool 917 x
    1,600 tokens, 9 GDN blocks per running request (TB needs no align), step = kappa (70.8 + 11.91 ms/GB KV) x
    (1 + penalty), MTP 2.6 tok/step/seq, 2,048-token step budget, prefill at 1,600 tok/s of engine time, vLLM V1
    recompute preemption of the latest-admitted request when a block cannot be allocated.
TB: the commit phrase (20 tokens) + answer are decoded inside the running request (no re-prefill); v7 two-stage
  (calibration arm) frees the request and re-prefills prompt + trace + phrase as a new request.
Budget above 61,440 (only for traces that are still thinking at 61,440): continuation value accrues at
  r = m x R_REF solves per 1M extension tokens (x the output's tier mult), R_REF = 7.29/1M = the NET marginal value of
  the last 12-16K before the cap (tbx1 part C: G2c 49->61K + HOLD 45->61K, 90% CI 3.15-11.93); natural closes in the
  extension at m x 11.4/1M (tbx1 part A any-finish rate 45-61K: 13 / 1.143M), which only shortens the request. The
  forced commit at the higher budget keeps the 61,440 value pf = 0.07 (+ the accrued continuation value).
  Max-fit budget = 81,920 - prompt - 3,072 (answer cap; forced answers are <= 2,730 tokens = a 30x30 grid) - 20 - 128.
Calibration: kappa is fitted so the v7 two-stage arm admits as many outputs as tb3 'REALQ v7 baseline' (109.5),
  so solve deltas sit on tb3's scale and C1 applies (1 sim solve = 0.31 pts, x0.6 haircut = 0.19).
Run: python tbx2_tb_budget_sim.py [seeds] > tbx2_tb_budget_sim_output.txt
"""
import importlib.util, math, random, statistics as st, sys

F = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.argv_saved = list(sys.argv)
S = load('tb3', F + 'time-budget/tb3_qwen_phase_sim.py')
E = load('el2', F + 'engine-layout/el2_kv_pressure_sim.py')
N_BLOCKS, BLK, A_MS, B_MTP, R_PF, TPS = E.N_BLOCKS, E.BLK, E.A_MS, E.B_MTP, E.R_PF, E.TPS
FC = 20                 # TB phrase tokens (FORCE_COMMIT is 21 with its trailing blank line)
CAP0 = 61440
R_REF = 7.29            # tbx1 C, net marginal solves per 1M tokens, last 12-16K before the cap
H_ANY = 11.4            # tbx1 A, any natural close per 1M alive tokens, 45-61K


class Out:
    __slots__ = ('P', 'L', 'ok', 'A', 'mult', 'cap', 'tok', 't0', 'u', 'val', 'req', 'phase', 'cut')


class Req:
    __slots__ = ('o', 'ctx_target', 'computed', 'gen_left', 'kind', 'adm')

    def __init__(self, o, ctx, gen, kind):
        self.o, self.ctx_target, self.computed, self.gen_left, self.kind, self.adm = o, ctx, 0, gen, kind, None


def run(seed, mode='tb', B=CAP0, ans_cap=6144, m=0.0, r_ref=R_REF, h_any=H_ANY, kappa=0.782, step_penalty=0.0,
        nblocks=N_BLOCKS, G=9, conc=24, handoff=8.5, end=700.0, sweep_m=12.0, admit_m=20.0, factor=0.85, K=10,
        swa=3072, tier_only=None, a_ms=A_MS, b_ms=B_MTP):
    rng = random.Random(seed)
    queue = S.real_queue(rng)
    urng = random.Random(10007 * seed + 3)
    U = [urng.expovariate(1.0) for _ in queue]          # common random numbers for the extension closes
    nq = len(queue)
    t = (420 + handoff) * 60.0; Tend = end * 60; SW = Tend - sweep_m * 60; AD = SW - admit_m * 60; SDL = Tend - 90
    qi = 0; active = []; waiting = []; running = []
    free = nblocks; adm_ctr = 0; rate = 15.0; swept = False
    solves = 0.0; gen = 0.0; n_pre = 0; recompute = 0; n_forced = n_done = n_swept = n_lost = 0
    ext_tok = 0.0; ext_val_tok = 0.0; n_ext = 0; pf_time = 0.0

    def lcap(P):
        return 81920 - P - ans_cap - FC - 128

    def release(r):
        nonlocal free
        if r in running:
            running.remove(r)
            free += math.ceil(r.computed / BLK) + G
        elif r in waiting:
            waiting.remove(r)
            if r.adm is not None:
                free += math.ceil(r.computed / BLK) + G

    def value_at(o, cut):
        """expected solves of a forced / swept commit at `cut` stage-1 tokens"""
        v = S.pf(cut) * o.mult
        if cut > CAP0 and o.L > CAP0:
            v += r_ref * m * (cut - CAP0) / 1e6 * o.mult
        return v

    while True:
        # client admissions (24 client slots; a slot is held until the output is answered)
        while qi < nq and len(active) < conc and t < AD:
            pr = queue[qi]; u = U[qi]; qi += 1
            o = Out()
            o.P, o.L, o.ok, o.A, o.mult = pr['P'], pr['L'], pr['ok'], pr['A'], pr['mult']
            capt = int(max(0, SW - t - 60) * rate * factor)
            Bq = B if (tier_only is None or pr['tier'] in tier_only) else CAP0
            o.cap = max(512, min(Bq, lcap(o.P), capt))
            o.tok = 0; o.t0 = t; o.u = u; o.val = 0.0; o.phase = 's1'; o.cut = 0
            if o.L <= CAP0:
                s1 = min(o.L, o.cap)
            elif o.cap > CAP0 and m > 0:      # still thinking at 61,440: natural close in the extension?
                lx = CAP0 + u / (h_any * m) * 1e6
                s1 = min(lx, o.cap)
                o.L = lx if lx <= o.cap else 10 ** 9
                o.L = max(o.L, CAP0 + 1)
            else:
                s1 = o.cap
            r = Req(o, o.P, int(s1), 's1')
            o.req = r
            active.append(o); waiting.append(r)
        # deadline sweep: cut every in-flight output, re-prefill prompt + trace + phrase, answer <= 3,072
        if t >= SW and not swept:
            swept = True
            for o in list(active):
                release(o.req)
                if o.tok < 60:
                    active.remove(o); continue
                o.phase = 'sw'; o.cut = o.tok; n_swept += 1
                r = Req(o, o.P + int(o.tok) + FC, min(swa, o.A), 'sw')
                o.req = r; waiting.append(r)
        if swept and (not active or t >= SDL):
            n_lost += len(active)
            break
        if not active and qi >= nq:
            break
        # engine: admit FCFS while blocks allow (el2 rule)
        while waiting and len(running) < conc:
            r = waiting[0]
            need = G + math.ceil(min(r.ctx_target - r.computed, 2048 * K) / BLK) + (math.ceil(r.computed / BLK) if r.computed else 0)
            if need > free:
                break
            waiting.pop(0)
            adm_ctr += 1; r.adm = adm_ctr
            free -= G + (math.ceil(r.computed / BLK) if r.computed else 0)
            running.append(r)
        if not running:
            t += 1.0
            continue
        running.sort(key=lambda x: x.adm)
        n_dec = sum(1 for r in running if r.computed >= r.ctx_target)
        budget = max(0, 2048 - 3 * n_dec) * K
        i = 0; pf_tokens = dec_tokens = 0
        while i < len(running):
            r = running[i]
            old_b = math.ceil(r.computed / BLK)
            if r.computed < r.ctx_target:
                take = min(r.ctx_target - r.computed, budget); is_pf = True
            else:
                take = min(r.gen_left, TPS * K); is_pf = False
            new_b = math.ceil((r.computed + take) / BLK)
            while new_b - old_b > free and len(running) > i + 1:
                v = running.pop()
                free += math.ceil(v.computed / BLK) + G
                n_pre += 1; recompute += v.computed
                v.ctx_target = max(v.ctx_target, v.computed); v.computed = 0; v.adm = None
                waiting.insert(0, v)
            if new_b - old_b > free:
                v = running.pop(i)
                free += old_b + G
                n_pre += 1; recompute += v.computed
                v.ctx_target = max(v.ctx_target, v.computed); v.computed = 0; v.adm = None
                waiting.insert(0, v)
                continue
            free -= new_b - old_b
            r.computed += take
            if is_pf:
                budget -= take; pf_tokens += take
            else:
                r.gen_left -= take; dec_tokens += take
                if r.kind == 's1':
                    before = r.o.tok
                    r.o.tok += take
                    if r.o.tok > CAP0:
                        ext_tok += r.o.tok - max(before, CAP0)
                        ext_val_tok += (r.o.tok - max(before, CAP0)) * r.o.mult
            i += 1
        kv_gb = sum(r.computed for r in running) * 8192 / 1e9
        step_ms = kappa * (a_ms + b_ms * kv_gb) * (1 + step_penalty)
        dt = K * step_ms / 1000.0 + pf_tokens / R_PF
        pf_time += pf_tokens / R_PF
        t += dt
        gen += dec_tokens
        # completions
        for r in [x for x in running if x.computed >= x.ctx_target and x.gen_left <= 0]:
            o = r.o
            if r.kind == 's1':
                el = t - o.t0
                if o.tok > 2000 and el > 60:
                    rate = 0.8 * rate + 0.2 * (o.tok / el)
                if o.L <= o.cap:                       # natural close (measured, or in the extension)
                    if o.L <= CAP0:
                        solves += o.ok
                    else:
                        solves += value_at(o, o.tok); n_ext += 1
                    n_done += 1
                    running.remove(r); free += math.ceil(r.computed / BLK) + G
                    active.remove(o)
                    continue
                n_forced += 1
                if o.cap > CAP0:
                    n_ext += 1
                o.val = value_at(o, o.tok)
                if mode == 'tb':                       # inline: phrase + answer decoded in the same request
                    r.kind = 'ans'; r.gen_left = FC + min(o.A, ans_cap)
                    r.ctx_target = r.computed
                else:                                  # v7: free, re-prefill prompt + trace + phrase
                    running.remove(r); free += math.ceil(r.computed / BLK) + G
                    r2 = Req(o, o.P + int(o.tok) + FC, min(o.A, ans_cap), 'ans')
                    o.req = r2; waiting.append(r2)
            elif r.kind == 'ans':
                solves += o.val; n_done += 1
                running.remove(r); free += math.ceil(r.computed / BLK) + G
                active.remove(o)
            elif r.kind == 'sw':
                solves += value_at(o, o.cut); n_done += 1
                running.remove(r); free += math.ceil(r.computed / BLK) + G
                active.remove(o)
    return dict(solves=solves, gen=gen, pre=n_pre, recompute=recompute, admitted=qi, done=n_done, forced=n_forced,
                swept=n_swept, lost=n_lost, ext_tok=ext_tok, ext_val_tok=ext_val_tok, n_ext=n_ext, pf_min=pf_time / 60,
                t_end=t / 60)


def mean_runs(seeds, **kw):
    return [run(s, **kw) for s in seeds]


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seeds = range(N)
    # calibrate kappa: v7 two-stage arm admits tb3's REALQ v7 count (109.5)
    k = 0.782
    for _ in range(4):
        a = st.mean(r['admitted'] for r in mean_runs(range(12), mode='v7', kappa=k))
        k *= (a / 109.5) ** 1.3
    print(f'kappa = {k:.3f} (v7 two-stage admitted matched to tb3 REALQ v7 = 109.5); seeds {N} (common random numbers)')
    print(f'R_REF {R_REF}/1M (net marginal, tbx1 C), H_ANY {H_ANY}/1M; C1: 1 sim solve = 0.31 pts, x0.6 haircut on deltas\n')
    base = mean_runs(seeds, mode='v7', kappa=k)
    tb0 = mean_runs(seeds, mode='tb', kappa=k, step_penalty=0.02)

    def line(name, rs, ref, pts=True):
        d = [a['solves'] - b['solves'] for a, b in zip(rs, ref)]
        sem = st.pstdev(d) / len(d) ** 0.5
        g = st.mean(a['gen'] / b['gen'] - 1 for a, b in zip(rs, ref))
        mm = {kk: st.mean(r[kk] for r in rs) for kk in rs[0]}
        s = (f'{name:44s} solves {mm["solves"]:6.2f} d {st.mean(d):+6.2f} +- {sem:.2f}'
             + (f' = {0.31 * 0.6 * st.mean(d):+.2f} pts (x0.6)' if pts else '')
             + f' | gen {mm["gen"] / 1e6:5.2f}M ({g:+5.1%}) adm {mm["admitted"]:5.1f} forced {mm["forced"]:4.1f} '
             f'pre {mm["pre"]:5.1f} recomp {mm["recompute"] / 1e6:4.2f}M pf-min {mm["pf_min"]:4.1f} swept {mm["swept"]:4.1f} '
             f'lost {mm["lost"]:3.1f} ext {mm["n_ext"]:4.1f} outs / {mm["ext_tok"] / 1e6:4.2f}M tok')
        print(s, flush=True)
        return st.mean(d), mm

    print('== reference arms (deltas vs v7 two-stage)')
    line('v7 two-stage 61,440 (calibration)', base, base, pts=False)
    line('TB 61,440, +2% step penalty', tb0, base)
    line('TB 61,440, no penalty', mean_runs(seeds, mode='tb', kappa=k), base)
    print('   (sk2 on el2 alone: TB +21..27% gen tokens vs v7; tb3 REALQ + PC: +2.65 solves)\n')

    print('== budget arms under TB (+2% penalty), deltas vs TB 61,440; continuation m x 7.29/1M')
    res = {}
    for bname, kw in (('69,632 (answer cap 3,072)', dict(B=69632, ans_cap=3072)),
                      ('max-fit (81,920 - P - 3,268)', dict(B=10 ** 9, ans_cap=3072))):
        for m in (0.0, 0.3, 0.6, 1.0):
            rs = mean_runs(seeds, mode='tb', kappa=k, step_penalty=0.02, m=m, **kw)
            d, mm = line(f'{bname} m={m}', rs, tb0)
            res[(bname, m)] = (d, mm)
        # break-even: d(m) = d0(m) + r * X / 1e6, with X = mult-weighted extension tokens (from the m=0.6 run)
        d0 = res[(bname, 0.0)][0]
        X = res[(bname, 0.6)][1]['ext_val_tok']
        dz = mean_runs(seeds, mode='tb', kappa=k, step_penalty=0.02, m=0.6, r_ref=0.0, **kw)
        c06 = st.mean(a['solves'] - b['solves'] for a, b in zip(dz, tb0))
        print(f'   {bname}: pure cost at m=0.6 with zero value {c06:+.2f} solves; mult-weighted extension tokens {X / 1e6:.3f}M/run '
              f'-> break-even continuation rate r* = {-c06 / (X / 1e6):.2f} per 1M = {-c06 / (X / 1e6) / R_REF:.2f} x R_REF '
              f'(= {-c06 / (X / 1e6) / 6.13:.2f} x the critic 6.13)')
        print()

    print('== sensitivity (69,632, m=0.6 unless stated), deltas vs the matching 61,440 arm')
    for name, kw, refkw in (
            ('no KV limit (pool x10): opportunity cost only', dict(nblocks=9170), dict(nblocks=9170)),
            ('engine x1.25 (kappa / 1.25)', dict(kappa=k / 1.25), dict(kappa=k / 1.25)),
            ('engine x0.85', dict(kappa=k / 0.85), dict(kappa=k / 0.85)),
            ('extension only for tier 0 (votes 1-2)', dict(tier_only=(0,)), dict()),
            ('69,632 with answer cap kept at 6,144', dict(ans_cap=6144), dict()),
            ('cap factor 1.0 (EOR-style) both arms', dict(factor=1.0), dict(factor=1.0)),
    ):
        ref = mean_runs(seeds, mode='tb', kappa=refkw.pop('kappa', k), step_penalty=0.02, **refkw)
        kk = dict(B=69632, ans_cap=3072, m=0.6); kk.update(kw)
        kap = kk.pop('kappa', k)
        rs = mean_runs(seeds, mode='tb', kappa=kap, step_penalty=0.02, **kk)
        line(name, rs, ref)
