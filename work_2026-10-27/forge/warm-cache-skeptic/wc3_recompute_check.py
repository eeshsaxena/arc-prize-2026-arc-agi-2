"""WC3: is KV preemption/recompute real on Kaggle? Integrate the server's prompt throughput over the EXP-T run and compare
with the prefill the client actually requested (stage-1 prompts + forced-commit re-prefills = prompt + trace + FC).
Excess prompt tokens = vLLM V1 recompute after preemption (prefix caching is off in v7/EXP-T)."""
import json, re
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/"
pt = gt = 0.0
ts = []
for l in open(B + "vllm_server.log", errors="ignore"):
    m = re.search(r"(\d\d-\d\d \d\d:\d\d:\d\d).*Avg prompt throughput: ([0-9.]+) tokens/s, Avg generation throughput: ([0-9.]+)", l)
    if m:
        ts.append(m.group(1)); pt += float(m.group(2)) * 10; gt += float(m.group(3)) * 10
req_p = req_g = 0
n = nf = 0
for l in open(B + "g2c_traces_T.jsonl"):
    r = json.loads(l); n += 1
    P, s1, s2 = r["prompt_tokens"], r["stage1_tokens"] or 0, r.get("stage2_tokens") or 0
    req_p += P; req_g += s1
    if r["mode"] == "forced":
        nf += 1; req_p += P + s1 + 30; req_g += s2
print(f"EXP-T: {n} outputs ({nf} forced); log span {ts[0]} .. {ts[-1]} ({len(ts)} 10-s samples)")
print(f"server prompt tokens (integrated) {pt / 1e6:.2f}M vs client-requested prefill {req_p / 1e6:.2f}M -> excess {(pt - req_p) / 1e6:+.2f}M ({pt / req_p - 1:+.0%})")
print(f"server generation tokens (integrated, incl. MTP-accepted) {gt / 1e6:.2f}M vs client completion tokens {req_g / 1e6:.2f}M")
print(f"excess prefill at ~1,335-1,600 tok/s = {(pt - req_p) / 1600 / 60:.1f}..{(pt - req_p) / 1335 / 60:.1f} engine-min; at ~0.3 decode-tok per prefilled tok = {0.3 * (pt - req_p) / 1e6:.2f}M decode-equivalent ({0.3 * (pt - req_p) / gt:+.1%} of generation)")
