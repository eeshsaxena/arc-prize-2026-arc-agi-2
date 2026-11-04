"""QB4: robustness of the QB3 verdict (TB arm only), paired seeds vs C24 / no stagger under each alternative.

Alternatives:
  step model     : el2's (kappa 0.782 x rental fit, no per-request term, KV slope 9.31 ms/GB: the most KV-bound);
                   both-log fit (59.5 + 2.31 R + 6.57 KV); no-R fit (106.8 + 6.34 KV) (qb1_step_fit_output.txt)
  prefill cost   : 0.60 / 0.85 ms per token (qb2 sensitivity spans makespan 150.7-162.3 vs 155.0 measured)
  acceptance     : 2.4 / 2.6 tokens per step per sequence
  TB penalty     : 0% / 5% (sk2 range)
  trace mix      : G2c-only (48, the preemption-heavy mix in el5) / holdout-only (56)
  first wave     : worst case = the first 24 outputs all run to the 61,440 cap (the critic's 24 x ~68K case), then random
  horizon        : el2's 280 engine-min instead of 259.5
  admission gate : el2's first-chunk gate (full_isl=False), which the EXP-T log rejects (qb2), to show where el2's
                   +5.7% / +5.2% come from
Prints also, for the base, where the preemptions happen (first 90 min vs later).
"""
import math, random, statistics as st, sys, time
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E
import qb3_variants as V

TR = E.load_traces()
G2C, HOLD = TR[:48], TR[48:]
FORCED = [x for x in TR if x[1] is None]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40

KEYV = [("C22", dict(conc=22)), ("C20", dict(conc=20)), ("stagger 60 s/slot", dict(limit=V.lin(60))),
        ("2-step 16->24 at 10 min", dict(limit=V.two(16, 10))), ("2-step 16->24 at 20 min", dict(limit=V.two(16, 20))),
        ("C26", dict(conc=26)), ("watermark 0.05", dict(watermark=0.05))]


def forced_first(seed):
    rng = random.Random(10_000 + seed)
    for _ in range(24):
        yield FORCED[rng.randrange(len(FORCED))]
    yield from E.random_source(TR, seed)


def run(seed, tr=TR, src=None, t_sweep=E.T_SWEEP, pen=0.02, **kw):
    s = src(seed) if src else E.random_source(tr, seed)
    return E.simulate(s, mode="tb", nblocks=917, t_sweep=t_sweep, sweep_window=E.SWEEP_WINDOW, step_penalty=pen, **kw)


DEF = (E.A0, E.AR, E.BKV)
ALTS = [
    ("calibrated engine (QB3 base)", {}, {}),
    ("step: el2 kappa-scaled rental fit", {"step": (0.782 * 70.8, 0.0, 0.782 * 11.91)}, {}),
    ("step: both-log fit", {"step": (59.5, 2.31, 6.57)}, {}),
    ("step: no per-request term", {"step": (106.8, 0.0, 6.34)}, {}),
    ("prefill 0.60 ms/token", {}, dict(cpf=0.60)),
    ("prefill 0.85 ms/token", {}, dict(cpf=0.85)),
    ("acceptance 2.4", {}, dict(acc=2.4)),
    ("acceptance 2.6", {}, dict(acc=2.6)),
    ("TB penalty 0%", {}, dict(pen=0.0)),
    ("TB penalty 5%", {}, dict(pen=0.05)),
    ("mix G2c-only", {}, dict(tr=G2C)),
    ("mix holdout-only", {}, dict(tr=HOLD)),
    ("first wave all forced (worst case)", {}, dict(src=forced_first)),
    ("horizon 280 engine-min", {}, dict(t_sweep=280 * 60.0)),
    ("el2's first-chunk gate (rejected by EXP-T)", {}, dict(full_isl=False)),
]

if __name__ == "__main__":
    seeds = range(N)
    t0 = time.time()
    print(f"{N} paired seeds per cell; cells = mean token delta vs C24 (SE); last columns: base preemptions, recompute")
    print(f"{'alternative':44s} " + " ".join(f"{n[:14]:>14s}" for n, _ in KEYV) + "   base pre / recomp")
    best = {}
    for name, glob, kw in ALTS:
        E.A0, E.AR, E.BKV = glob.get("step", DEF)
        base = [run(s, **kw) for s in seeds]
        cells = []
        for vn, vk in KEYV:
            rs = [run(s, **kw, **vk) for s in seeds]
            d = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
            m, se = st.mean(d), st.pstdev(d) / math.sqrt(len(d))
            cells.append(f"{m:+6.2%}({se:4.2%})")
            best.setdefault(vn, []).append(m)
        print(f"{name:44s} " + " ".join(f"{c:>14s}" for c in cells) +
              f"   {st.mean(b['pre'] for b in base):5.1f} / {st.mean(b['recompute'] for b in base) / 1e3:5.0f}K", flush=True)
    E.A0, E.AR, E.BKV = DEF
    print(f"range over the {len(ALTS) - 1} alternatives that keep vLLM 0.27.1's gate (excluding the last row):")
    for vn, _ in KEYV:
        xs = best[vn][:-1]
        print(f"   {vn:26s} min {min(xs):+6.2%}  max {max(xs):+6.2%}  (el2-gate row {best[vn][-1]:+6.2%})")
    # where do the base preemptions happen?
    print("base TB C24 (calibrated engine): preemptions / recompute tokens per run by time window, and their cost")
    W = ((0, 30), (30, 60), (60, 90), (90, 180), (180, 260))
    agg = {w: [0, 0.0] for w in W}
    for s in seeds:
        r = run(s)
        for tt, c in r["pre_log"]:
            for w in W:
                if w[0] * 60 <= tt < w[1] * 60:
                    agg[w][0] += 1
                    agg[w][1] += c
    for w in W:
        n, c = agg[w]
        print(f"   {w[0]:3d}-{w[1]:3d} min: {n / N:5.2f} preemptions, {c / N / 1e3:6.1f}K recompute tokens "
              f"= {c / N * E.CPF / 1000 / 60:4.2f} engine-min of prefill")
    tot = sum(c for _, c in agg.values()) / N
    print(f"   total recompute {tot / 1e3:.0f}K tokens = {tot * E.CPF / 1000 / 60:.2f} engine-min = "
          f"{tot * E.CPF / 1000 / E.T_SWEEP:.2%} of the phase: the ceiling on any admission-shaping gain")
    print(f"   ({time.time() - t0:.0f} s)")
