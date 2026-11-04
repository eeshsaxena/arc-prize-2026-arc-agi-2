"""GPU-time (not token) saving of the 32K/M1 abort rule, with context-dependent throughput
tok/s = 1/(a + b*ctx), a=1.38e-3, b=3.1e-8 (methods_external fit to the rental bench: 614 tok/s short, 400 at 32K).
Engine seconds of a trace = sum over generated tokens of (a + b*(prompt + position)); re-prefill of a forced commit is
charged at 1/2000 s per prompt token (v4 commit log: ~2.0K tok/s prefill during commit waves)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
D = {x["key"]: x for x in json.load(open(os.path.join(HERE, "abort_inputs_exact.json")))}
PT = {json.loads(l)["key"]: json.loads(l)["prompt_tokens"] for l in open(os.path.join(HERE, "..", "trace_mining", "per_trace.jsonl"))}
a, b, PF = 1.38e-3, 3.1e-8, 1 / 2000
def gen_sec(p, n):  # closed form of sum_{x<n} a + b*(p+x)
    return n * a + b * (p * n + n * n / 2)
def trace_sec(p, t, forced):
    s = gen_sec(p, t)
    if forced:
        s += PF * (p + t)  # stage-2 re-prefill of prompt + trace
    return s
base = pol = 0.0
tb = tp = 0
for k, x in D.items():
    p = PT[k]
    f60 = x["t60"] > 0 and x["c32768"]["kind"] != "nat"
    sb = trace_sec(p, x["t60"], forced=x["t60"] >= 61440)
    c = x["c32768"]
    abort = c["kind"] != "nat" and c["newrows"] < 1
    if abort:
        sp = trace_sec(p, c["t"], forced=True)   # policy as simulated: commit at 32K (replay)
        sp_nc = gen_sec(p, 32768)                # variant: close the stream, no commit
    else:
        sp = sp_nc = sb
    base += sb; pol += sp
    tb += x["t60"]; tp += (c["t"] if abort else x["t60"])
    D[k]["_nc"] = sp_nc
nc = sum(v["_nc"] for v in D.values())
lines = [f"tokens: policy/base = {tp/tb:.3f} (saving {100*(1-tp/tb):.1f}%)",
         f"engine-seconds with commit at 32K: policy/base = {pol/base:.3f} (saving {100*(1-pol/base):.1f}%)",
         f"engine-seconds, abort WITHOUT commit: policy/base = {nc/base:.3f} (saving {100*(1-nc/base):.1f}%)",
         f"solves/engine-hour ratio (14 vs 15 solves): with commit {14/pol/(15/base):.2f}x, no commit {14/nc/(15/base):.2f}x"]
print("\n".join(lines)); open(os.path.join(HERE, "abort_gputime_output.txt"), "w").write("\n".join(lines) + "\n")
