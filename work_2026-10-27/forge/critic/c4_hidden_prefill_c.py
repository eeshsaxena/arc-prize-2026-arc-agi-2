"""Completeness critic c4 (supersedes c3, which is biased low): vLLM V1's logger credits a request's prompt tokens in
the row where its prefill COMPLETES, so a ~70K chunked re-prefill shows as ~5 rows of gen ~30 tok/s with prompt 0,
then one row of ~7K prompt tok/s. Row-level OLS (forge/verify/tb_skeptic/c_regress_output.txt: EXP-T c 0.021-0.032)
and c3 therefore miss the displacement. Here: for each credited prompt spike (> 3,000 tok/s x 10 s), walk back over
the contiguous depressed rows (gen < 0.6 x the run's clean median, prompt 0) and count displaced decode =
sum(median - gen) over those rows + the spike row. c = displaced / credited prompt tokens."""
import re, statistics as st
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
pat = re.compile(r"prompt throughput: ([\d.]+).*?generation throughput: ([\d.]+).*?Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
for name, p in {"EXP-T real caps": B + "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"}.items():
    R = [tuple(float(x) for x in m.groups()) for m in (pat.search(l) for l in open(p, encoding="utf-8", errors="replace")) if m]
    clean = [r[1] for r in R if r[2] >= 16 and r[0] == 0 and r[3] == 0]
    med = st.median(clean)
    P = D = 0.0; n = 0; lens = []
    for i, r in enumerate(R):
        if r[0] > 3000 and r[2] >= 12:
            k = i - 1; L = 0
            while k >= 0 and R[k][0] == 0 and R[k][1] < 0.6 * med and L < 12:
                k -= 1; L += 1
            D += sum(med - R[j][1] for j in range(k + 1, i + 1) if R[j][1] < med) * 10
            P += r[0] * 10; n += 1; lens.append(L)
    tot = sum(r[1] for r in R) * 10
    print(f"{name}: clean median gen {med:.0f} tok/s; credited spikes {n}, prompt {P/1e6:.2f}M, displaced decode {D/1e6:.2f}M -> c = {D/P:.3f}; "
          f"median depressed rows before a spike {st.median(lens)}; displaced = {D/(tot+D):.1%} of potential decode over the run")
