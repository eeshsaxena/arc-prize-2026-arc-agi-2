"""QB3: is max concurrency C=22 (or 20) or a staggered first admission wave positive under TB (inline commit, no
re-prefill, async on)? Paired seeds on the EXP-T-calibrated vLLM 0.27.1 engine (qb_engine.py, qb2 replay: makespan
156.2 vs 155.0 min measured, per-output completion error median +2.2 min).

Workload: infinite queue drawn (seeded) from the 104 Qwen3.8-27B real-cap traces (gold_rental/kit/g2c_traces.jsonl 48
+ meas1/holdout_traces.jsonl 56: prompt, natural length or > 61,440, stage-2 tokens), v7 rerun clock (server up at
T_switch 420 + 8.5 min, sweep at 688 min, admit margin 20 min, sweep window to end - 90 s), pool 917 blocks (v7 log).
TB = one request per output (phrase + answer decoded in place), step x (1 + 2%) output-token-tracking penalty
(sk2 central). v7 rows (two-stage) are included only to reconcile with el2 (el2_output.txt: C22 +5.7%, stagger
60 s/slot +5.2%).
Metric: generated tokens over the whole Qwen phase incl. the sweep (C2's unit), paired per seed vs C24 / no stagger;
mean, per-seed sd, standard error (SE = sd / sqrt(n)). Usage: python qb3_variants.py [n_seeds]
"""
import math, statistics as st, sys, time
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

TR = E.load_traces()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120


def lin(per_slot_s, first=1, C=24):
    return lambda t: min(C, first + int(t // per_slot_s))


def two(first, after_min, C=24):
    return lambda t: first if t < after_min * 60 else C


def three(a, b, t1, t2, C=24):
    return lambda t: a if t < t1 * 60 else (b if t < t2 * 60 else C)


VARIANTS = [
    ("C24 (v7 setting)", dict()),
    ("C22", dict(conc=22)),
    ("C20", dict(conc=20)),
    ("stagger 60 s/slot (el2's)", dict(limit=lin(60))),
    ("stagger 30 s/slot", dict(limit=lin(30))),
    ("2-step 16 then 24 at 5 min", dict(limit=two(16, 5))),
    ("2-step 16 then 24 at 10 min", dict(limit=two(16, 10))),
    ("2-step 16 then 24 at 15 min", dict(limit=two(16, 15))),
    ("2-step 16 then 24 at 20 min", dict(limit=two(16, 20))),
    ("2-step 16 then 24 at 30 min", dict(limit=two(16, 30))),
    ("2-step 12 then 24 at 15 min", dict(limit=two(12, 15))),
    ("2-step 12 then 24 at 25 min", dict(limit=two(12, 25))),
    ("2-step 20 then 24 at 15 min", dict(limit=two(20, 15))),
    ("3-step 12/18/24 at 10/20 min", dict(limit=three(12, 18, 10, 20))),
    ("C22 + 2-step 16 then 22 at 15 min", dict(conc=22, limit=two(16, 15, 22))),
    ("C26 (direction check)", dict(conc=26)),
    ("[aside] vLLM --watermark 0.02", dict(watermark=0.02)),
    ("[aside] vLLM --watermark 0.05", dict(watermark=0.05)),
]


def run(seed, mode, **kw):
    return E.simulate(E.random_source(TR, seed), mode=mode, nblocks=917, t_sweep=E.T_SWEEP,
                      sweep_window=E.SWEEP_WINDOW, step_penalty=0.02 if mode == "tb" else 0.0, **kw)


def table(mode, variants, seeds):
    t0 = time.time()
    base = [run(s, mode) for s in seeds]
    print(f"== {mode.upper()}  ({len(seeds)} paired seeds; base {st.mean(b['gen'] for b in base) / 1e6:.3f}M tokens "
          f"= {st.mean(b['gen'] for b in base) / (E.T_SWEEP + E.SWEEP_WINDOW):.0f} tok/s over the phase, "
          f"{st.mean(b['pre'] for b in base):.1f} preemptions, {st.mean(b['recompute'] for b in base) / 1e3:.0f}K recompute, "
          f"{st.mean(b['outputs'] for b in base):.1f} outputs incl. {st.mean(b['sweep_done'] for b in base):.1f} swept)")
    print(f"   {'variant':36s} {'d tokens':>9s} {'sd':>6s} {'SE':>6s} {'d pre-sweep':>11s} {'preempt':>8s} {'recomp':>7s} "
          f"{'outputs':>8s} {'d out':>6s}")
    out = {}
    for name, kw in variants:
        rs = base if not kw else [run(s, mode, **kw) for s in seeds]
        d = [a["gen"] / b["gen"] - 1 for a, b in zip(rs, base)]
        dm = [a["gen_main"] / b["gen_main"] - 1 for a, b in zip(rs, base)]
        do = [a["outputs"] - b["outputs"] for a, b in zip(rs, base)]
        sd = st.pstdev(d)
        se = sd / math.sqrt(len(d))
        out[name] = (st.mean(d), se)
        print(f"   {name:36s} {st.mean(d):+8.2%} {sd:6.2%} {se:6.2%} {st.mean(dm):+10.2%} {st.mean(r['pre'] for r in rs):8.1f} "
              f"{st.mean(r['recompute'] for r in rs) / 1e3:6.0f}K {st.mean(r['outputs'] for r in rs):8.1f} {st.mean(do):+6.2f}",
              flush=True)
    print(f"   ({time.time() - t0:.0f} s)")
    return out


if __name__ == "__main__":
    seeds = range(N)
    res_tb = table("tb", VARIANTS, seeds)
    res_v7 = table("v7", [v for v in VARIANTS if v[0] in ("C24 (v7 setting)", "C22", "C20", "stagger 60 s/slot (el2's)",
                                                         "2-step 16 then 24 at 15 min")], seeds)
    # TB vs v7 at the v7 setting, for the record (sk2 said +21..27% on el2)
    tb = [run(s, "tb") for s in seeds]
    v7 = [run(s, "v7") for s in seeds]
    d = [a["gen"] / b["gen"] - 1 for a, b in zip(tb, v7)]
    print(f"== TB (2% penalty) vs v7 two-stage, both C24: {st.mean(d):+.1%} tokens (sd {st.pstdev(d):.1%}, "
          f"SE {st.pstdev(d) / math.sqrt(len(d)):.1%}); outputs {st.mean(r['outputs'] for r in tb):.1f} vs "
          f"{st.mean(r['outputs'] for r in v7):.1f}")
