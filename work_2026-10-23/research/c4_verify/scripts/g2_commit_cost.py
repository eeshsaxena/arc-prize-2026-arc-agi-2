# Commit re-prefill share of engine time from G2 records (vLLM 0.27.1, prefix caching off, 45K cap).
import json, sys
p = sys.argv[1] if len(sys.argv) > 1 else "/c/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/qwen38/g2_results/g2.jsonl"
R = [json.loads(l) for l in open(p)]
dec = sum(r["stage1_tokens"] + r.get("stage2_tokens", 0) for r in R)
init = sum(r["prompt_tokens"] for r in R)
com = [r for r in R if r["stage1_finish"] == "length"]
rep = sum(r["prompt_tokens"] + r["stage1_tokens"] + 20 for r in com)
print("n", len(R), "commits", len(com), "decode", dec, "initial prefill", init, "commit re-prefill", rep)
for Rd in (400, 430, 480):
    for Rp in (1400, 1700, 2000):
        td, ti, tc = dec / Rd, init / Rp, rep / Rp
        print(f"Rd {Rd} Rp {Rp}: commit share {tc / (td + ti + tc):.3f}")
