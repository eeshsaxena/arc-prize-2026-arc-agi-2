"""vbm1 (mechanism check of tbx/budget-gt61k/tbx2): re-run the thinking-budget question (61,440 vs 65,536 vs
69,632 vs max-fit under TB) on the vLLM 0.27.1-faithful engine forge/tbx/qb-admission/qb_engine.py instead of el2.

Why: tbx2 runs on el2's engine, which differs from vLLM 0.27.1 in two mechanisms the budget question depends on:
  (1) admission: vLLM 0.27.1 admits a waiting / preempted request only when its FULL current sequence fits
      (SchedulerConfig.scheduler_reserve_full_isl = True -> kv_cache_manager.allocate_slots full_sequence_must_fit,
      work_2026-10-23/research/c4_verify/raw/v0271/vllm_v1_core_kv_cache_manager.py lines 472-488; scheduler.py
      line 982) and admits nothing in a step that preempted (scheduler.py line 684). el2 / tbx2 admit when
      G + the blocks of the next <= 20,480 tokens are free, so a resumed 65K request starts a recompute it may not
      finish and is preempted again (cascades);
  (2) step time: tbx2 = 1.059 x (70.8 + 11.91 ms/GB KV) = 75.0 + 12.6 ms/GB; the Kaggle 4xL4 fit (qb1) is
      62.0 + 2.33 ms/request + 6.12 ms/GB. The KV slope sets how much MORE an extension token at 61-80K context
      costs than an average token, i.e. most of the budget-raise cost.
Everything else is tbx2's: tb3's realistic queue (real_queue, 252 outputs, tier mult, NVARC-solved = 0), v7 clock
(server up 428.5 min, sweep 688, admit margin 20 min, sweep window to end - 90 s), cap = min(budget, length cap,
cap_time) with the EMA rate, pf(cut) forced value, continuation value r x (cut - 61,440) / 1e6 x mult for outputs
still thinking at 61,440 (natural closes in the extension at 11.4/1M), TB = phrase + answer decoded in place,
+2% TB step penalty, answer cap 6,144 at 61,440 and 3,072 for raised budgets.
Value is bookkeeping only, so d(r) = cost + r X / 1e6 and r* = -cost / X from one run per arm (paired seeds).
Points: C1 x0.6 = 0.186 per sim solve.
Run: python vbm1_qb_budget.py [seeds] > vbm1_qb_budget_output.txt
"""
import importlib.util, random, statistics as st, sys

F = 'C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = load('tb3', F + 'time-budget/tb3_qwen_phase_sim.py')
E = load('qb', F + 'tbx/qb-admission/qb_engine.py')
CAP0 = 61440
R_REF = 7.29
H_ANY = 11.4
PTS = 0.31 * 0.6


def queue(seed):
    rng = random.Random(seed)
    q = S.real_queue(rng)
    u = random.Random(10007 * seed + 3)
    src = []
    for pr in q:
        x = u.expovariate(H_ANY / 1e6)       # natural close inside the extension (tokens past 61,440)
        if pr['L'] <= CAP0:
            s1n = pr['L']
        else:
            s1n = CAP0 + max(1, int(x))
        src.append(dict(P=pr['P'], s1n=s1n, s2=pr['A'], ok=pr['ok'], mult=pr['mult'], alive=pr['L'] > CAP0))
    return src


def cut_of(o):
    if o.req is not None and o.req.stage == 9:                     # deadline sweep commit
        return o.req.P - o.P - E.FC, True
    return o.s1, False


def value(o, info, r):
    """solves credited to one finished output; r = continuation rate per 1M tokens past 61,440"""
    cut, sw = cut_of(o)
    if not sw and not o.forced and cut <= CAP0:
        return float(info['ok'])
    v = S.pf(cut) * info['mult']
    if info['alive'] and cut > CAP0:
        v += r * (cut - CAP0) / 1e6 * info['mult']
    return v


def ext_tokens(o, info):
    if not info['alive']:
        return 0.0
    cut, _ = cut_of(o)
    return max(0, cut - CAP0) * info['mult']


def run(seed, budget, ans, mode='tb', pen=0.02, kappa=1.0, full_isl=True, nblocks=917, conc=24):
    src = queue(seed)
    res = E.simulate(iter([(s['P'], s['s1n'], s['s2']) for s in src]), mode=mode, conc=conc, nblocks=nblocks,
                     t_sweep=E.T_SWEEP, sweep_window=E.SWEEP_WINDOW, think_cap=budget, answer_cap=ans,
                     step_penalty=kappa * (1 + pen) - 1, full_isl=full_isl)
    fin = res['finished']
    return dict(gen=res['gen'], pre=res['pre'], recomp=res['recompute'], outputs=res['outputs'],
                swept=res['swept'], sweep_done=res['sweep_done'],
                v0=sum(value(o, src[o.idx], 0.0) for o in fin),
                X=sum(ext_tokens(o, src[o.idx]) for o in fin),
                n_ext=sum(1 for o in fin if src[o.idx]['alive'] and cut_of(o)[0] > CAP0))


ARMS = [('61,440 (ans 6,144)', CAP0, 6144), ('65,536 (ans 3,072)', 65536, 3072), ('69,632 (ans 3,072)', 69632, 3072),
        ('max-fit (ans 3,072)', 10 ** 9, 3072)]


def block(title, seeds, **ekw):
    print(f'== {title}')
    v7 = [run(s, CAP0, 6144, mode='v7', pen=0.0, **ekw) for s in seeds]
    ref = None
    rows = {}
    for name, B, A in ARMS:
        rs = [run(s, B, A, **ekw) for s in seeds]
        if ref is None:
            ref = rs
            d7 = [a['v0'] - b['v0'] for a, b in zip(rs, v7)]
            print(f'   v7 two-stage: solves {st.mean(r["v0"] for r in v7):6.2f} outputs {st.mean(r["outputs"] for r in v7):5.1f} '
                  f'gen {st.mean(r["gen"] for r in v7) / 1e6:5.2f}M pre {st.mean(r["pre"] for r in v7):5.1f}')
            print(f'   TB 61,440 vs v7: {st.mean(d7):+.2f} +- {st.pstdev(d7) / len(d7) ** 0.5:.2f} solves = '
                  f'{PTS * st.mean(d7):+.2f} pts; gen {st.mean(a["gen"] / b["gen"] - 1 for a, b in zip(rs, v7)):+.1%}')
        d = [a['v0'] - b['v0'] for a, b in zip(rs, ref)]
        cost = st.mean(d); sem = st.pstdev(d) / len(d) ** 0.5
        X = st.mean(r['X'] for r in rs) / 1e6
        rstar = -cost / X if X > 0 else float('nan')
        g = st.mean(a['gen'] / b['gen'] - 1 for a, b in zip(rs, ref))
        pts = [PTS * (cost + m * R_REF * X) for m in (1.0, 0.6, 0.3)]
        mm = {k: st.mean(r[k] for r in rs) for k in ('outputs', 'pre', 'recomp', 'swept', 'sweep_done', 'n_ext', 'v0')}
        rows[name] = (cost, X, rstar)
        print(f'   {name:20s} solves(r=0) {mm["v0"]:6.2f} cost {cost:+6.2f} +- {sem:.2f}  X {X:5.3f}M  '
              + (f'r* {rstar:6.2f}/1M = {rstar / R_REF:4.2f}x R_REF  ' if X > 0 else ' ' * 31)
              + 'pts m=1/0.6/0.3 ' + ' / '.join(f'{p:+.3f}' for p in pts)
              + f' | out {mm["outputs"]:5.1f} gen {g:+5.1%} pre {mm["pre"]:5.1f} recomp {mm["recomp"] / 1e6:4.2f}M '
              f'swept {mm["swept"]:4.1f} (done {mm["sweep_done"]:4.1f}) ext-outs {mm["n_ext"]:4.1f}', flush=True)
    print()
    return rows


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    which = sys.argv[2] if len(sys.argv) > 2 else 'all'
    seeds = range(N)
    print(f'seeds {N} (paired, common random numbers); R_REF {R_REF}/1M; C1 x0.6 = {PTS:.3f} pts per sim solve\n')
    if which in ('all', 'a'):
        block('qb engine, vLLM 0.27.1 admission (full sequence must fit), Kaggle-fitted step, native speed', seeds)
    if which in ('all', 'b'):
        block('qb engine, el2-style first-chunk admission (full_isl=False): isolates the admission rule', seeds,
              full_isl=False)
    if which in ('all', 'c'):
        block('qb engine x1.15 faster decode (kappa 0.87, toward tb3 calibration)', seeds, kappa=0.87)
    if which in ('all', 'd'):
        block('qb engine x0.85 slower decode (kappa 1.18)', seeds, kappa=1.18)
