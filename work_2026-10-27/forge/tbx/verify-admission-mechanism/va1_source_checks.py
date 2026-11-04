"""VA1 (verify-admission-mechanism): check, line by line, the vLLM 0.27.1 / qwen_phase mechanics the qb-admission
verdict rests on, and print the evidence (file, line, text). Read-only; no simulation.

Claims checked:
  M1 admission gate = full current sequence (prompt + output so far) must fit, for WAITING and PREEMPTED alike
  M2 nothing is admitted in a step that preempted
  M3 FCFS victim = last of running; victim's computed tokens reset to 0; victim prepended to waiting (head of line)
  M4 prefix caching is OFF in the measured Kaggle runs (so a preemption is a full recompute) and watermark default 0
  M5 waiting loop stops at the first request that does not fit (head-of-line blocking) and needs token budget > 0
  M6 per-request GDN blocks: 'Maximum concurrency' line reproduces 61 blocks / request at 81,920 (52 att + 9 GDN)
  M7 qwen_phase: one --concurrency value drives both client slots and server --max-num-seqs; admission loop,
     admit_until, the time cap in solve(), the 30 s wake-up
  M8 CUDA-graph capture sizes in the Kaggle log (C22 decode = 66 tokens is padded to 72, the C24 size)
"""
import re

V = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23/research/c4_verify/raw/v0271/"
Q = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-07/hybrid/qwen_phase.py"
LOG = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"


def show(path, pats, ctx=0, maxhits=3):
    lines = open(path, encoding="utf-8", errors="ignore").read().split("\n")
    for p in pats:
        hits = [i for i, l in enumerate(lines) if re.search(p, l)][:maxhits]
        if not hits:
            print(f"   MISSING {p!r} in {path.rsplit('/', 1)[-1]}")
        for i in hits:
            for j in range(max(0, i - ctx), min(len(lines), i + ctx + 1)):
                print(f"   {path.rsplit('/', 1)[-1]}:{j + 1}: {lines[j].strip()[:150]}")


print("M1 full-sequence admission gate")
show(V + "vllm_v1_core_sched_scheduler.py", [r"full_sequence_must_fit=self.scheduler_reserve_full_isl"])
show(V + "vllm_v1_core_kv_cache_manager.py", [r"if full_sequence_must_fit:", r"full_num_tokens = min\(request.num_tokens",
                                              r"RequestStatus.PREEMPTED,"])
show(V + "vllm_config_scheduler.py", [r"scheduler_reserve_full_isl: bool = True", r"watermark: float = Field\(default=0.0"])
print("M2 no admission in a step that preempted")
show(V + "vllm_v1_core_sched_scheduler.py", [r"if not preempted_reqs and self._pause_state"])
print("M3 FCFS victim, reset, prepend")
show(V + "vllm_v1_core_sched_scheduler.py", [r"preempted_req = self.running.pop\(\)", r"request.num_computed_tokens = 0$",
                                             r"self.waiting.prepend_request\(request\)"])
show(V + "vllm_config_scheduler.py", [r'policy: SchedulerPolicy = "fcfs"'])
print("M4 prefix caching off in the measured Kaggle run")
show(LOG, [r"enable_prefix_caching=False"], maxhits=1)
log = open(LOG, encoding="utf-8", errors="ignore").read()
print("   EXP-T log: enable_prefix_caching=False present:", "enable_prefix_caching=False" in log)
print("M5 head-of-line: waiting loop breaks when the head does not fit; needs token_budget > 0")
show(V + "vllm_v1_core_sched_scheduler.py", [r"while \(self.waiting or self.skipped_waiting\) and token_budget > 0"])
print("M6 per-request blocks at 81,920")
for l in log.split("\n"):
    if "GPU KV cache size" in l or "Maximum concurrency" in l:
        print("   log:", l.strip()[-90:])
m = re.search(r"Maximum concurrency for 81,920 tokens per request: ([\d.]+)x", log)
kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
print(f"   908 blocks / 61 per request = {908 / 61:.2f}x (log {m.group(1)}x)")
print("M7 qwen_phase admission / server flags")
show(Q, [r'"--max-num-seqs", str\(args.concurrency\)', r"len\(pending\) < args.concurrency and now < args.admit_until",
         r"args.admit_until = args.sweep_at - args.admit_margin", r"cap_time = int\(max\(0, remaining - 60\) \* self.rate \* 0.85\)",
         r"asyncio.wait\(pending, timeout=30"])
print("M8 CUDA graph capture sizes (Kaggle EXP-T log)")
c = re.search(r"'cudagraph_capture_sizes': \[([\d, ]+)\]", log)
print("   capture sizes:", c.group(1) if c else "not found")
if c:
    sizes = [int(x) for x in c.group(1).split(",")]
    for R in (20, 22, 23, 24, 26):
        tok = 3 * R
        pad = min(s for s in sizes if s >= tok)
        print(f"   R {R}: decode batch {tok} tokens -> captured graph {pad} (= cost of {pad / 3:.1f} sequences)")
