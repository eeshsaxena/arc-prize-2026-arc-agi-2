"""More seeds for the KV-pool side effect (917 -> 951 blocks), el2 simulator, kappa 0.782. Read-only inputs."""
import importlib.util, statistics as st, time
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
spec = importlib.util.spec_from_file_location("el2", B + "work_2026-10-27/forge/engine-layout/el2_kv_pressure_sim.py")
el2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(el2)
seeds = range(100, 148)
t0 = time.time()
def g(nb, T):
    el2.N_BLOCKS = nb
    return [el2.run(s, kappa=0.782, T_min=T) for s in seeds]
base, kv_only, both = g(917, 280.0), g(951, 280.0), g(951, 284.7)
for name, res in (("KV pool 951 only", kv_only), ("warm time + KV 951", both)):
    d = [a["gen"] / b["gen"] - 1 for a, b in zip(res, base)]
    se = st.stdev(d) / len(d) ** 0.5
    print(f"{name:22s} n={len(d)} mean {st.mean(d):+.2%} median {st.median(d):+.2%} sd {st.stdev(d):.2%} se {se:.2%} "
          f"P(<0) {sum(x < 0 for x in d) / len(d):.2f}; preempt {st.mean(r['pre'] for r in res):.0f} vs base {st.mean(r['pre'] for r in base):.0f}")
print(f"{time.time() - t0:.0f}s")
