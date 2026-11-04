"""S2 micro-levers: cross-check of #4 eor-retune and #6 warm-compile-cache on the CALIBRATED engine (forge/tbx/
qb-admission/qb_engine.py, vLLM 0.27.1 scheduler rules, Kaggle-fitted step; TB = forced phrase + answer decoded in
place; a swept trace is a NEW request that re-prefills prompt + trace, i.e. v7.4 without prefix cache).

Tokens only (qb_engine has no solve model and an endless output source, so it overstates what late admissions are
worth; eor_tb_sim.py prices value). What this adds: does the shorter sweep window still finish every swept commit
under the faithful scheduler, and how many tokens does each change buy under TB.
Rerun clock as qb_engine: server up 428.5 min, qwen end 700 min.
  base   : sweep 12 min before the end (window 10.5 min to end - 90 s), admit margin 20 min
  EOR    : sweep 6 (window 4.5 min), admit 10
  WCC    : server up 4.4 min earlier (FORGE wcc_verify 3.94..4.83 min), same margins
Run: python -I qb_eor_wcc_check.py [N]  (CPU, ~1-2 min)
"""
import math
import statistics as st
import sys

sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E  # noqa: E402

MID = 0.028  # pts per +1% Qwen tokens (C2)
UP, END = 428.5, 700.0


def arm(sweep_m, admit_m, up=UP):
    return dict(t_sweep=(END - sweep_m - up) * 60.0, sweep_window=(sweep_m - 1.5) * 60.0, admit_margin=admit_m * 60.0)


ARMS = [
    ("base sweep 12 / admit 20", arm(12, 20)),
    ("EOR safe: sweep 6 / admit 10", arm(6, 10)),
    ("sweep 8 / admit 10", arm(8, 10)),
    ("admit 10 only", arm(12, 10)),
    ("sweep 6 only", arm(6, 20)),
    ("WCC: server up -4.4 min", arm(12, 20, UP - 4.4)),
    ("WCC + EOR safe", arm(6, 10, UP - 4.4)),
]

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    TR = E.load_traces()
    for mode, pen in (("tb", 0.02), ("v7", 0.0)):
        print(f"\n== mode {mode} (step penalty {pen:.0%}), N={N} paired seeds, 917 blocks")
        res = {}
        for name, kw in ARMS:
            res[name] = [E.simulate(E.random_source(TR, s), mode=mode, nblocks=917, step_penalty=pen, **kw)
                         for s in range(N)]
        b = res[ARMS[0][0]]
        for name, _ in ARMS:
            a = res[name]
            d = [x["gen"] / y["gen"] - 1 for x, y in zip(a, b)]
            g, se = st.mean(d) * 100, st.pstdev(d) / math.sqrt(N) * 100
            lost = st.mean(x["swept"] - x["sweep_done"] for x in a)
            print(f"  {name:30s} gen {st.mean(x['gen'] for x in a) / 1e6:5.2f}M ({g:+5.2f}% SE {se:.2f}% = {g * MID:+.3f} pts)"
                  f" outputs {st.mean(x['outputs'] for x in a):5.1f} forced {st.mean(x['forced'] for x in a):5.1f}"
                  f" swept {st.mean(x['swept'] for x in a):4.1f} sweep-lost {lost:4.1f}"
                  f" sweep-gen {st.mean(x['gen_sweep'] for x in a) / 1e3:5.1f}K")
