"""QB5: token deltas -> public points with C2 (+10% Qwen tokens = +0.28 pts, range 0.20-0.38; FORGE_PLAN section 1,
forge/engine-layout/el7_output.txt). Reads the QB3 (n=60) and QB4 (n=40 x 14 alternatives) outputs; re-runs only the
by-product check TB vs v7 two-stage on the calibrated engine at TB penalties 0 / 2 / 5% (sk2 said +21..27% on el2).
"""
import math, re, statistics as st, sys
sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E

D = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission/"
LO, MID, HI = 0.020, 0.028, 0.038   # pts per +1% tokens

q3 = {}
sec = None
for l in open(D + "qb3_variants_n60_output.txt", encoding="utf-8"):
    if l.startswith("== TB "):
        sec = "tb"
    elif l.startswith("== V7"):
        sec = "v7"
    m = re.match(r"\s{3}(\S.{35})\s+([+-][\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", l)
    if m and sec == "tb":
        q3[m.group(1).strip()] = (float(m.group(2)), float(m.group(4)))
q4 = {}
for l in open(D + "qb4_robustness_output.txt", encoding="utf-8"):
    m = re.match(r"\s{3}(\S.{25})\s+min ([+-][\d.]+)%\s+max ([+-][\d.]+)%", l)
    if m:
        q4[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
ROB = {"C22": "C22", "C20": "C20", "stagger 60 s/slot (el2's)": "stagger 60 s/slot",
       "2-step 16 then 24 at 10 min": "2-step 16->24 at 10 min", "2-step 16 then 24 at 20 min": "2-step 16->24 at 20 min",
       "C26 (direction check)": "C26", "[aside] vLLM --watermark 0.05": "watermark 0.05"}
print(f"{'variant (TB, vs C24 + no stagger)':38s} {'tokens (SE)':>15s} {'pts central':>11s} {'pts C2 range':>15s}   "
      f"{'tokens over 14 model alternatives':>34s} -> pts")
for name, (d, se) in q3.items():
    if name.startswith("C24"):
        continue
    s = f"{name:38s} {d:+7.2f}% ({se:.2f}%) {d * MID:+11.3f} {min(d * LO, d * HI):+7.3f}..{max(d * LO, d * HI):+.3f}"
    if name in ROB and ROB[name] in q4:
        a, b = q4[ROB[name]]
        s += f"   {a:+6.2f}% .. {b:+6.2f}%{'':16s} -> {min(a * HI, a * LO):+.3f}..{max(b * HI, b * LO):+.3f}"
    print(s)

print("\nby-product, TB vs v7 two-stage (both C24) on the calibrated engine:")
TR = E.load_traces()
N = 40
v7 = [E.simulate(E.random_source(TR, s), mode="v7", nblocks=917, t_sweep=E.T_SWEEP, sweep_window=E.SWEEP_WINDOW)
      for s in range(N)]
for pen in (0.0, 0.02, 0.05):
    tb = [E.simulate(E.random_source(TR, s), mode="tb", nblocks=917, t_sweep=E.T_SWEEP, sweep_window=E.SWEEP_WINDOW,
                     step_penalty=pen) for s in range(N)]
    d = [a["gen"] / b["gen"] - 1 for a, b in zip(tb, v7)]
    g = st.mean(d) * 100
    print(f"   TB penalty {pen:.0%}: {g:+5.1f}% tokens (SE {st.pstdev(d) / math.sqrt(N) * 100:.1f}%) -> "
          f"{g * LO:+.2f}..{g * HI:+.2f} pts (central {g * MID:+.2f}); outputs {st.mean(r['outputs'] for r in tb):.1f} vs "
          f"{st.mean(r['outputs'] for r in v7):.1f}; v7 prefill {st.mean(r['pf'] for r in v7) / 1e6:.2f}M tokens")
print("   (sk2 on el2: +21.2..+27.0% -> central +0.59..+0.76 pts)")
