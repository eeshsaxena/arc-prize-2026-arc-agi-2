"""S2 micro-levers, #4 EOR safe under TB on a SLOW host (forum 753315: some 4x L4 hosts decode up to 3x slower).
Calibrated engine (qb_engine.py), TB mode, the whole decode/prefill step scaled by (1 + penalty): 0.25 / 0.5 / 1.0 / 2.0
= 1.25x / 1.5x / 2x / 3x slower. Question: does the shorter sweep window (6 min) ever lose a swept commit when the host
is slow from the start (the client's rate EMA adapts)? Tokens only; N paired seeds.
Run: python -I qb_eor_slowhost.py [N]
"""
import statistics as st
import sys

sys.path.insert(0, "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/forge/tbx/qb-admission")
import qb_engine as E  # noqa: E402

UP, END = 428.5, 700.0


def arm(sweep_m, admit_m):
    return dict(t_sweep=(END - sweep_m - UP) * 60.0, sweep_window=(sweep_m - 1.5) * 60.0, admit_margin=admit_m * 60.0)


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    TR = E.load_traces()
    for pen in (0.25, 0.5, 1.0, 2.0):
        b = [E.simulate(E.random_source(TR, s), mode="tb", nblocks=917, step_penalty=pen, **arm(12, 20)) for s in range(N)]
        a = [E.simulate(E.random_source(TR, s), mode="tb", nblocks=917, step_penalty=pen, **arm(6, 10)) for s in range(N)]
        d = st.mean(x["gen"] / y["gen"] - 1 for x, y in zip(a, b)) * 100
        print(f"host {1 + pen:.2f}x slower: base gen {st.mean(y['gen'] for y in b) / 1e6:4.2f}M outputs "
              f"{st.mean(y['outputs'] for y in b):5.1f} swept {st.mean(y['swept'] for y in b):3.1f} lost "
              f"{st.mean(y['swept'] - y['sweep_done'] for y in b):3.1f} | EOR safe {d:+5.2f}% tokens outputs "
              f"{st.mean(x['outputs'] for x in a):5.1f} swept {st.mean(x['swept'] for x in a):3.1f} lost "
              f"{st.mean(x['swept'] - x['sweep_done'] for x in a):3.1f}")
