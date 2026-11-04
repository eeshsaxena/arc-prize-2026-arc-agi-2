"""VA3 (verify-admission-mechanism): qb3/qb4 draw every output at random from the 104 traces, but version 7's
route() (work_2026-10-07/hybrid/qwen_phase.py lines 254-273) sorts the queue by (tier, votes, prompt tokens): the
first wave is the SHORTEST-prompt low-vote outputs and prompts grow through the phase (tb3: 112 low-vote outputs, then
140 tier 0; TB completes ~107, so the whole phase is one shortest-to-longest ramp). That moves KV pressure from the
first wave (where the stagger acts) to the end of the phase (near admit_until and the sweep).
This replays that order on the qb-admission engine (TB, 2% penalty, v7 clock, 917 blocks) and also reports the
sweep exposure (outputs still in flight at the sweep, force-committed by Runner.sweep with a re-prefill), which
qb3 reports as 0.0 for its random mix.
Queue model: per seed, 112 draws from the 104 traces sorted by prompt tokens, then 140 more sorted (tier 0). The
1-vote / 2-vote split inside the first tier is ignored (it only makes two shorter ramps).
Usage: python va3_sorted_queue.py [n_seeds]
"""
import math, random, statistics as st, sys, time
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
TR = E.load_traces()
FORCED = [x for x in TR if x[1] is None]


def sorted_queue(pscale=1.0, p_forced=None):
    def f(seed):
        rng = random.Random(seed)
        def draw():
            if p_forced is None:
                x = TR[rng.randrange(len(TR))]
            else:
                pool = FORCED if rng.random() < p_forced else [t for t in TR if t[1] is not None]
                x = pool[rng.randrange(len(pool))]
            return (int(x[0] * pscale), x[1], x[2])
        a = sorted((draw() for _ in range(112)), key=lambda x: x[0])
        b = sorted((draw() for _ in range(140)), key=lambda x: x[0])
        yield from a + b
    return f


def lin(per_slot_s, first=1, C=24):
    return lambda t: min(C, first + int(t // per_slot_s))


def two(first, after_min, C=24):
    return lambda t: first if t < after_min * 60 else C


VARIANTS = [("C22", dict(conc=22)), ("C20", dict(conc=20)), ("stagger 60s/slot", dict(limit=lin(60))),
            ("2-step 16->24 @10", dict(limit=two(16, 10))), ("2-step 16->24 @20", dict(limit=two(16, 20)))]
SCEN = [("v7 sorted queue", sorted_queue()),
        ("v7 sorted queue, prompts x1.5", sorted_queue(1.5)),
        ("v7 sorted queue, 80% forced", sorted_queue(1.0, 0.8))]


def run(seed, src, **v):
    return E.simulate(src(seed), mode="tb", nblocks=917, t_sweep=E.T_SWEEP, sweep_window=E.SWEEP_WINDOW,
                      step_penalty=0.02, **v)


if __name__ == "__main__":
    t0 = time.time()
    print(f"{N} paired seeds per cell, TB mode; cells = mean token delta vs C24 / no stagger (SE); "
          f"then C24 base: Mtok, preemptions, recompute, outputs, swept at the sweep")
    print(f"{'scenario':32s} " + " ".join(f"{n:>17s}" for n, _ in VARIANTS) + "   base Mtok pre recompK out swept")
    for name, src in SCEN:
        seeds = range(N)
        base = [run(s, src) for s in seeds]
        cells, sw = [], []
        for vn, vk in VARIANTS:
            rs = [run(s, src, **vk) for s in seeds]
            d = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
            cells.append(f"{st.mean(d):+6.2%} ({st.pstdev(d) / math.sqrt(N):4.2%})")
            sw.append(st.mean(r["swept"] for r in rs))
        print(f"{name:32s} " + " ".join(f"{c:>17s}" for c in cells) +
              f"   {st.mean(b['gen'] for b in base) / 1e6:5.2f} {st.mean(b['pre'] for b in base):5.1f} "
              f"{st.mean(b['recompute'] for b in base) / 1e3:6.0f} {st.mean(b['outputs'] for b in base):6.1f} "
              f"{st.mean(b['swept'] for b in base):4.1f}", flush=True)
        print(f"{'':32s} " + " ".join(f"{'swept ' + format(x, '.1f'):>17s}" for x in sw))
        # where the base preemptions fall (first 60 min = first wave, last 60 min before admit_until)
        early = st.mean(sum(1 for tt, _ in b["pre_log"] if tt < 3600) for b in base)
        late = st.mean(sum(1 for tt, _ in b["pre_log"] if tt >= E.T_SWEEP - 20 * 60 - 3600) for b in base)
        print(f"{'':32s} base preemptions: first 60 min {early:.1f}, last 60 min before admit_until and after {late:.1f}")
    print(f"({time.time() - t0:.0f} s)")
