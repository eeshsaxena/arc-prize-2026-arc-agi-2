"""VA2 (verify-admission-mechanism): does C=22 / C=20 / a staggered first wave turn positive under TB when the hidden
set puts MORE pressure on the KV pool than the 104-trace mix qb3 used? Paired seeds on the qb-admission engine
(forge/tbx/qb-admission/qb_engine.py, vLLM 0.27.1 admission rules, EXP-T calibrated), TB mode, 2% step penalty,
v7 rerun clock, pool 917 blocks, all as qb3.

Scenarios the qb4 robustness table did not cover (it only forced the FIRST wave):
  all-forced     : every output runs to the 61,440 cap (no natural finishes), so waves stay as synchronised as the
                   engine lets them and the pool is overcommitted for the whole phase (24 x ~70K vs 1.12M)
  80% forced     : forced traces drawn with p 0.8 (trace mix has 63/104 = 61%)
  prompts x1.5   : every prompt 1.5x longer (bigger hidden grids; the length cap shrinks the thinking cap as in
                   qwen_phase.length_cap)
  extreme        : all-forced + prompts x1.5
  pool 870       : 5% fewer KV blocks than the v7 log (hidden rerun memory differs from the commit run)
  KV-bound step  : qb1's no-per-request fit (106.8 + 6.34 KV_GB) on the all-forced mix: the step model most
                   favourable to lower concurrency, on the workload most favourable to it
  graph padding  : C<24 decode batches are padded to the next CUDA-graph size (multiples of 8 tokens, 3 tokens per
                   sequence with MTP k=2: 22 seqs = 66 -> 72 = the cost of 24), applied to the per-request term
Usage: python va2_hidden_scenarios.py [n_seeds]
"""
import math, random, statistics as st, sys, time
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
TR = E.load_traces()
FORCED = [x for x in TR if x[1] is None]
NAT = [x for x in TR if x[1] is not None]


def src_mix(p_forced, pscale=1.0):
    def f(seed):
        rng = random.Random(seed)
        while True:
            pool = FORCED if rng.random() < p_forced else NAT
            P, s1, s2 = pool[rng.randrange(len(pool))]
            yield (int(P * pscale), s1, s2)
    return f


def src_base(pscale=1.0):
    def f(seed):
        rng = random.Random(seed)
        while True:
            P, s1, s2 = TR[rng.randrange(len(TR))]
            yield (int(P * pscale), s1, s2)
    return f


def lin(per_slot_s, first=1, C=24):
    return lambda t: min(C, first + int(t // per_slot_s))


def two(first, after_min, C=24):
    return lambda t: first if t < after_min * 60 else C


VARIANTS = [("C22", dict(conc=22)), ("C20", dict(conc=20)), ("stagger 60s/slot", dict(limit=lin(60))),
            ("2-step 16->24 @10", dict(limit=two(16, 10))), ("2-step 16->24 @20", dict(limit=two(16, 20))),
            ("C26", dict(conc=26))]

SCEN = [
    ("base (qb3 mix)", src_base(), {}, None),
    ("80% forced", src_mix(0.8), {}, None),
    ("all-forced", src_mix(1.0), {}, None),
    ("prompts x1.5", src_base(1.5), {}, None),
    ("extreme: all-forced + prompts x1.5", src_mix(1.0, 1.5), {}, None),
    ("pool 870 blocks", src_base(), dict(nblocks=870), None),
    ("KV-bound step + all-forced", src_mix(1.0), {}, (106.8, 0.0, 6.34)),
    ("graph padding (C<24)", src_base(), {}, "pad"),
]


class PadAR(float):
    """Per-request coefficient applied to the CUDA-graph-padded sequence count (sched_n x 3 tokens rounded up to a
    multiple of 8). qb_engine.step_time computes AR * sched_n; this float subclass returns AR * padded(sched_n)."""
    def __mul__(self, n):
        if isinstance(n, int) and n >= 8:
            tok = 3 * n
            pad = int(math.ceil(tok / 8.0)) * 8
            return float(self) * pad / 3.0
        return float(self) * n
    __rmul__ = __mul__


def run(seed, src, kw, **v):
    base_kw = dict(mode="tb", nblocks=917, t_sweep=E.T_SWEEP, sweep_window=E.SWEEP_WINDOW, step_penalty=0.02)
    base_kw.update(kw)
    base_kw.update(v)
    return E.simulate(src(seed), **base_kw)


if __name__ == "__main__":
    DEF = (E.A0, E.AR, E.BKV)
    t0 = time.time()
    print(f"{N} paired seeds per cell, TB mode; cells = mean token delta vs C24 / no stagger (SE of the paired mean)")
    print(f"{'scenario':38s} " + " ".join(f"{n:>17s}" for n, _ in VARIANTS) + "   C24 base: Mtok pre recomp(K) outputs")
    for name, src, kw, step in SCEN:
        if step == "pad":
            E.A0, E.AR, E.BKV = DEF[0], PadAR(DEF[1]), DEF[2]
        elif step:
            E.A0, E.AR, E.BKV = step
        else:
            E.A0, E.AR, E.BKV = DEF
        seeds = range(N)
        base = [run(s, src, kw) for s in seeds]
        cells = []
        for vn, vk in VARIANTS:
            rs = [run(s, src, kw, **vk) for s in seeds]
            d = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
            cells.append(f"{st.mean(d):+6.2%} ({st.pstdev(d) / math.sqrt(N):4.2%})")
        print(f"{name:38s} " + " ".join(f"{c:>17s}" for c in cells) +
              f"   {st.mean(b['gen'] for b in base) / 1e6:5.2f} {st.mean(b['pre'] for b in base):5.1f} "
              f"{st.mean(b['recompute'] for b in base) / 1e3:6.0f} {st.mean(b['outputs'] for b in base):6.1f}", flush=True)
    E.A0, E.AR, E.BKV = DEF
    print(f"({time.time() - t0:.0f} s)")
