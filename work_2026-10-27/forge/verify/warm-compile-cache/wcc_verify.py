"""Skeptic check of lever warm-compile-cache. Read-only inputs.
(1) start-up saving matched to the v6/v7 /tmp-copy layout (weights already ~3 s), (2) tokens->points with the repo
conversions + a deliberately generous ceiling, (3) the side effect seen in server_A_untuned_2.log (fully warm start:
peak activation 1.05 vs 1.52 GiB -> KV 1,277,146 vs 1,231,485 tokens) priced with el2's KV-pool simulator."""
import importlib.util, statistics as st
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
# (1) minutes, from el7_output.txt / log greps (v6, v7 load from /tmp: 'Loading weights took 2.76/2.87 s')
cold_v67 = (6.42, 6.43)
warm = {"A_untuned_2 (fully warm)": 1.55, "A3_tuned (eagle recompiled)": 1.98}
tar_extract_min = (0.05, 0.5)      # 0.5-1 GB from /kaggle/input: ~0.4 GiB/s normal NFS (28.75 GiB in 65-81 s) .. incident 0.03 GiB/s
QWEN_ENG = 279.0
TOK_RUN = 5.5e6                    # el7: ~5.5M Qwen tokens per run
sav = []
for c in cold_v67:
    for w in warm.values():
        for x in tar_extract_min:
            sav.append(c - w - x)
lo_m, hi_m = min(sav), max(sav)
print(f"(1) start-up saving vs v6/v7 cold: {lo_m:.2f}..{hi_m:.2f} min = {lo_m/QWEN_ENG:+.2%}..{hi_m/QWEN_ENG:+.2%} engine time")
tok_half = (lo_m / QWEN_ENG * TOK_RUN / 2, hi_m / QWEN_ENG * TOK_RUN / 2)
print(f"    extra Qwen tokens per scored half: {tok_half[0]/1e3:.0f}K..{tok_half[1]/1e3:.0f}K")
# (2) conversions
lam = (2.3, 4.5)        # marginal blank-tier solves per 1M (ENDGAME_ADDENDUM_R2 3.1, used by el7)
avg = 5.87              # MEAS-1 average solves per 1M at 61,440 cap (an upper bound on the MARGINAL tail rate)
for name, rate_lo, rate_hi, pps_lo, pps_hi in (("repo (lambda x 0.31)", lam[0], lam[1], 0.31, 0.31),
                                               ("task default (lambda x 0.3-0.8)", lam[0], lam[1], 0.3, 0.8),
                                               ("generous ceiling (avg 5.87/1M x 0.8)", avg, avg, 0.8, 0.8)):
    s_lo, s_hi = tok_half[0] / 1e6 * rate_lo, tok_half[1] / 1e6 * rate_hi
    print(f"(2) {name:40s} solves/half {s_lo:.2f}..{s_hi:.2f} -> pts {s_lo*pps_lo:+.3f}..{s_hi*pps_hi:+.3f}")
# (3) KV side effect via el2 (N_BLOCKS 917 -> x 1,277,146/1,231,485)
spec = importlib.util.spec_from_file_location("el2", B + "work_2026-10-27/forge/engine-layout/el2_kv_pressure_sim.py")
el2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(el2)
ratio = 1277146 / 1231485
seeds = range(16)
def gen(**kw):
    out = []
    for s in seeds:
        r = el2.run(s, kappa=0.782, **kw)
        out.append(r["gen"] if isinstance(r, dict) else r[0])
    return out
base = gen(T_min=280.0)
warm_t = gen(T_min=284.7)
nb0 = el2.N_BLOCKS
el2.N_BLOCKS = int(round(nb0 * ratio))
warm_kv = gen(T_min=284.7)
el2.N_BLOCKS = nb0
d1 = [w / b - 1 for w, b in zip(warm_t, base)]
d2 = [w / b - 1 for w, b in zip(warm_kv, base)]
print(f"(3) el2 sim, {len(base)} seeds: warm time only {st.mean(d1):+.2%} (sd {st.stdev(d1):.2%}); "
      f"warm time + KV pool {nb0}->{int(round(nb0*ratio))} blocks {st.mean(d2):+.2%} (sd {st.stdev(d2):.2%})")
for g in (st.mean(d1), st.mean(d2)):
    print(f"    {g:+.2%} tokens -> repo conversion (+10% = +0.20..+0.38 pts): {g/0.10*0.20:+.3f}..{g/0.10*0.38:+.3f} pts")
