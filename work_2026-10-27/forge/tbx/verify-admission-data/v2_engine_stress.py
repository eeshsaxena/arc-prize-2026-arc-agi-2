"""V2 (verify-admission-data): stress the qb-admission verdict (TB: C22 / C20 / stagger not positive) on inputs the
analysis did not vary, using its engine (forge/tbx/qb-admission/qb_engine.py, read in full; no code bug found that
biases C24 vs C22) and paired seeds vs TB C24 / no stagger.

Inputs re-derived or found miscalibrated in this verification:
  * step model: v1_step_refit_output.txt (independent clean-row cut, Drafted-based step): 54.7 + 2.57 R + 6.43 KV_GB.
    A larger per-request term is the one channel that favours a lower C.
  * stage-2 / answer length: the trace files have NO stage2_tokens field (keys: cap, closed, correct, finish, key,
    mode, parsed, prompt_tokens, seconds, stage1_text, stage1_tokens), so qb_engine.load_traces sets every forced
    answer to the 900 fallback. Measured values: v7 commit records median 368 (small public grids); the
    sweep-margin skeptic's cached commit ~1.4K. Tried 400 / 1,400 / 2,000.
  * prefill cost: v1 gives 0.58-0.78 ms/token; 1.0 is a stress value (makes every preemption 40% dearer).
  * KV pressure: all-forced mix (every output runs to the 61,440 cap, the survivorship worst case: the 104 traces are
    60.6% capped), and a smaller pool (880 blocks vs 917).
  * combined worst case for C24: all of the above at once.
Usage: python v2_engine_stress.py [n_seeds]
"""
import math, statistics as st, sys, time
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TR = E.load_traces()
DEF = (E.A0, E.AR, E.BKV)
MINE = (54.7, 2.57, 6.43)


def with_s2(tr, s2):
    return [(p, s1, s2) for p, s1, _ in tr]


FORCED = [x for x in TR if x[1] is None]


def lin(per_slot_s, first=1, C=24):
    return lambda t: min(C, first + int(t // per_slot_s))


def two(first, after_min, C=24):
    return lambda t: first if t < after_min * 60 else C


VARS = [("C22", dict(conc=22)), ("C20", dict(conc=20)), ("stagger 60 s", dict(limit=lin(60))),
        ("16->24 @10", dict(limit=two(16, 10))), ("16->24 @20", dict(limit=two(16, 20)))]

ALTS = [
    ("qb3 base (reproduce)", dict(), DEF),
    ("step: v1 refit 54.7+2.57R+6.43KV", dict(), MINE),
    ("answer 400 tokens", dict(tr=with_s2(TR, 400)), DEF),
    ("answer 1,400 tokens", dict(tr=with_s2(TR, 1400)), DEF),
    ("answer 2,000 tokens", dict(tr=with_s2(TR, 2000)), DEF),
    ("prefill 1.0 ms/token", dict(cpf=1.0), DEF),
    ("all-forced mix", dict(tr=FORCED), DEF),
    ("pool 880 blocks", dict(nblocks=880), DEF),
    ("WORST: all-forced+ans2000+cpf1.0+880+v1 step", dict(tr=with_s2(FORCED, 2000), cpf=1.0, nblocks=880), MINE),
]


def run(seed, tr=TR, nblocks=917, **kw):
    return E.simulate(E.random_source(tr, seed), mode="tb", nblocks=nblocks, t_sweep=E.T_SWEEP,
                      sweep_window=E.SWEEP_WINDOW, step_penalty=0.02, **kw)


if __name__ == "__main__":
    t0 = time.time()
    seeds = range(N)
    print(f"{N} paired seeds; cells = mean token delta vs TB C24 no stagger (per-seed sd of the paired difference)")
    print(f"{'alternative':46s} " + " ".join(f"{n:>17s}" for n, _ in VARS) + "   base: pre / recomp / tok/s")
    allc = {}
    for name, kw, step in ALTS:
        E.A0, E.AR, E.BKV = step
        base = [run(s, **kw) for s in seeds]
        cells = []
        for vn, vk in VARS:
            rs = [run(s, **kw, **vk) for s in seeds]
            d = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
            m, sd = st.mean(d), st.pstdev(d)
            allc.setdefault(vn, []).append((m, sd / math.sqrt(N)))
            cells.append(f"{m:+6.2%} (sd {sd:4.2%})")
        print(f"{name:46s} " + " ".join(f"{c:>17s}" for c in cells) +
              f"   {st.mean(b['pre'] for b in base):5.1f} / {st.mean(b['recompute'] for b in base) / 1e3:5.0f}K / "
              f"{st.mean(b['gen'] for b in base) / (E.T_SWEEP + E.SWEEP_WINDOW):4.0f}", flush=True)
    E.A0, E.AR, E.BKV = DEF
    print("max over these alternatives (mean, SE):")
    for vn, _ in VARS:
        m, se = max(allc[vn])
        print(f"   {vn:12s} best {m:+6.2%} (SE {se:4.2%}) -> {m * 100 * 0.028:+.3f} pts at C2 central "
              f"({m * 100 * 0.020:+.3f}..{m * 100 * 0.038:+.3f})")
    print(f"({time.time() - t0:.0f} s)")
