"""skeptic-int4-awq-c32 SK1: price INT4 (AWQ g32 / g128) on the engine-layout EL2 block-pool simulator.

The outside-in kv_demand_sim.py ignored the per-running-request GDN state blocks (9 x 1600-token pages per
request with MTP k=2 in 'none' mode; 12 in 'align' mode; el1 reproduces the log's 15.03x only with G=9).
Here: reuse forge/engine-layout/el2_kv_pressure_sim.py unchanged (imported, read-only) and vary
  N_BLOCKS: FP8 917 (v7 log, 11.9 GiB) ; AWQ g32 ~14.3 GiB -> 1102 ; g128 ~14.7 GiB -> 1133 (QUANT_PLAN 3.2)
            pessimistic AWQ 13.8 GiB -> 1063 (activation / Marlin workspace / drafter peak eats 0.5 GiB)
  A_MS (C-independent step part, rental scale 70.8 ms): INT4 saves d = 5 / 10 / 15 ms of weight read
  C = 24, 26, 28, 32
Same seeds and kappa calibration as EL2 (v7 baseline ~355 tok/s Kaggle full-run speed)."""
import sys, statistics as st
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout")
import el2_kv_pressure_sim as M

seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 16)


def runs(nb, a, **kw):
    M.N_BLOCKS, M.A_MS = nb, a
    out = [M.run(s, kappa=K, **kw) for s in seeds]
    M.N_BLOCKS, M.A_MS = 917, 70.8
    return out


k = 1.0
for _ in range(3):
    tps = st.mean(M.run(s, kappa=k)["tps"] for s in range(6))
    k *= tps / 355.0
K = k
print(f"kappa {K:.3f}; traces {len(M.TR)}")


def summ(name, res, base):
    rel = [a["gen"] / b["gen"] - 1 for a, b in zip(res, base)]
    relo = [a["outputs"] / b["outputs"] - 1 for a, b in zip(res, base)]
    print(f"{name:46s} tok/s {st.mean(r['tps'] for r in res):5.1f}  gen {st.mean(rel):+6.1%} (sd {st.pstdev(rel):.1%})"
          f"  outputs {st.mean(relo):+6.1%}  preempt {st.mean(r['pre'] for r in res):6.1f}"
          f"  recompute {st.mean(r['recompute'] for r in res) / 1e3:6.0f}K", flush=True)


for label, extra in (("BASELINE v7 (none mode, G9)", {}),
                     ("BASELINE v7.2 (prefix align G12 hit .9, +4% no-async)", dict(prefix=True, G=12, step_penalty=0.04))):
    print("==", label)
    base = runs(917, 70.8, **extra)
    summ("FP8 C24 (reference)", base, base)
    for C in (22, 26, 28):
        summ(f"FP8 C{C}", runs(917, 70.8, C=C, **extra), base)
    for nb, nbl in ((1063, "AWQ pess 13.8GiB"), (1102, "AWQ g32 14.3GiB"), (1133, "g128 14.7GiB")):
        for d in (5, 10, 15):
            for C in (24, 26, 28, 32):
                if nbl.startswith("AWQ pess") and d != 10:
                    continue
                summ(f"{nbl} d={d}ms C{C}", runs(nb, 70.8 - d, C=C, **extra), base)
