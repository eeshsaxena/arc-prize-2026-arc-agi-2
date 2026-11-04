"""warm-cache-skeptic WC1: a FULLY warm start (backbone + eagle head AOT-loaded) measured a smaller profiled peak
activation (1.05 vs 1.52 GiB/GPU) -> Available KV 12.34 vs 11.9 GiB -> KV 1,277,146 vs 1,231,485 tokens (+3.71%),
source: work_2026-10-27/exp_f_kaggle/out/expf/server_A_untuned_2.log vs server_A_untuned.log / v4b_v7_commit log.
Price that side effect with the engine-layout EL2 simulator (imported read-only), on top of +4.7..5.1 engine minutes."""
import importlib.util, statistics as st, sys, time
P = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/engine-layout/el2_kv_pressure_sim.py"
spec = importlib.util.spec_from_file_location("el2", P); el2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(el2)
seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
t0 = time.time()
k = 1.0
for _ in range(3):
    k *= st.mean(el2.run(s, kappa=k)["tps"] for s in range(6)) / 355.0
base = [el2.run(s, kappa=k) for s in seeds]
el2.summarize("v7 baseline (cold start, KV 1,231,485)", base)
ratio = 1277146 / 1231485
for name, T, nb in (("warm: +4.7 min only (EL2 row)", 284.7, 917), ("warm: +5.1 min only", 285.1, 917),
                    ("warm: KV +3.71% only", 280.0, round(917 * ratio)), ("warm: +5.1 min AND KV +3.71%", 285.1, round(917 * ratio))):
    el2.N_BLOCKS = nb
    el2.summarize(name, [el2.run(s, kappa=k, T_min=T) for s in seeds], base)
el2.N_BLOCKS = 917
print(f"KV ratio {ratio:.4f}; blocks {round(917 * ratio)}; seeds {len(seeds)}; {time.time() - t0:.0f} s")
