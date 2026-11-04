"""Completeness critic c3: decode tokens displaced per prefilled token (c), event-based, from vLLM 10-s logger rows.
For every maximal run of rows with prompt tok/s > 200 (a prefill episode) during steady running >= 16 and waiting 0,
baseline gen = median gen of the up-to-3 clean rows (prompt < 50) on each side; displaced = sum(baseline - gen) over the
episode rows AND the 2 rows after it (to catch a slow recovery); c = displaced / prefilled. Compare with the OLS c of
forge/verify/tb_skeptic/c_regress_output.txt (EXP-T 0.021-0.032; v7 commit 0.22) and the c ~0.24 the TB skeptic
eyeballed (forge/verify/tb_skeptic/reprefill_c_sens.py docstring)."""
import re, statistics as st
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
LOGS = {"EXP-T real caps": B + "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log",
        "v7 commit": B + "work_2026-10-23/v4b_v7_commit/vllm_server.log",
        "v6 commit": B + "work_2026-10-23/v4b_v6_commit/vllm_server.log"}
pat = re.compile(r"prompt throughput: ([\d.]+).*?generation throughput: ([\d.]+).*?Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
for name, p in LOGS.items():
    R = []
    for l in open(p, encoding="utf-8", errors="replace"):
        m = pat.search(l)
        if m:
            R.append(tuple(float(x) for x in m.groups()))
    i, ev = 0, []
    while i < len(R):
        if R[i][0] > 200 and R[i][2] >= 16 and R[i][3] == 0:
            j = i
            while j + 1 < len(R) and R[j + 1][0] > 200:
                j += 1
            before = [R[k][1] for k in range(max(0, i - 6), i) if R[k][0] < 50 and R[k][2] >= 16][-3:]
            after = [R[k][1] for k in range(j + 3, min(len(R), j + 9)) if R[k][0] < 50 and R[k][2] >= 16][:3]
            if before and after:
                base = st.median(before + after)
                rows = range(i, min(len(R), j + 3))
                disp = sum(max(0.0, base - R[k][1]) for k in rows) * 10
                pre = sum(R[k][0] for k in range(i, j + 1)) * 10
                ev.append((pre, disp, base, j - i + 1, min(R[k][1] for k in range(i, j + 1))))
            i = j + 1
        else:
            i += 1
    if not ev:
        print(f"{name}: no clean episodes"); continue
    P = sum(e[0] for e in ev); D = sum(e[1] for e in ev)
    big = [e for e in ev if e[0] > 40000]
    print(f"{name:16s} episodes {len(ev):3d}  prefilled {P/1e6:.2f}M  displaced {D/1e6:.3f}M  c = {D/P:.3f}  "
          f"(episodes >40K prefill: {len(big)}, c = {sum(e[1] for e in big)/max(1,sum(e[0] for e in big)):.3f}; "
          f"median rows/episode {st.median(e[3] for e in ev)}; median base gen {st.median(e[2] for e in ev):.0f}, median min gen {st.median(e[4] for e in ev):.0f})")
