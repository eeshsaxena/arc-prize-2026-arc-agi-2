"""VA4 (verify-admission-mechanism): TB-under-preemption exposure by concurrency. The patched thinking-budget holder
must survive preempt / re-add (G-TB0 T7 is a CPU model of it; G-TB1 arm D is the only real-engine test). If arm D
fails, lowering C is the cheap way to avoid preemptions without dropping TB. This counts, per run, all
preemptions (and runs with none) and the token cost of each C, on the qb-admission engine (TB, 2% penalty, v7 clock,
917 blocks).
Usage: python va4_preempt_exposure.py [n_seeds]
"""
import random, statistics as st, sys
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
TR = E.load_traces()
FORCED = [x for x in TR if x[1] is None]


def src_base(seed):
    rng = random.Random(seed)
    while True:
        yield TR[rng.randrange(len(TR))]


def src_forced(seed):
    rng = random.Random(seed)
    while True:
        yield FORCED[rng.randrange(len(FORCED))]


def run(seed, src, conc):
    return E.simulate(src(seed), mode="tb", conc=conc, nblocks=917, t_sweep=E.T_SWEEP, sweep_window=E.SWEEP_WINDOW,
                      step_penalty=0.02)


if __name__ == "__main__":
    print(f"{N} seeds; per run: preemptions (all), recompute K tokens, tokens vs C24")
    for name, src in (("qb3 mix", src_base), ("all-forced", src_forced)):
        base = [run(s, src, 24) for s in range(N)]
        for c in (24, 22, 20, 18):
            rs = base if c == 24 else [run(s, src, c) for s in range(N)]
            d = st.mean(a["gen"] / b["gen"] - 1 for a, b in zip(rs, base))
            zero = sum(1 for r in rs if r["pre"] == 0)
            print(f"   {name:10s} C{c}: preemptions {st.mean(r['pre'] for r in rs):5.1f} (runs with 0: {zero}/{N}), "
                  f"recompute {st.mean(r['recompute'] for r in rs) / 1e3:5.0f}K, tokens {d:+6.2%}", flush=True)
