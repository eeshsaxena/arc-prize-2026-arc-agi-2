"""Per-stage startup breakdown of every vLLM 0.27.1 server log from a real Kaggle 4x L4 run (and the rental for
comparison). Stages are cut at log timestamps (1 s resolution) plus vLLM's own 'took X s' lines.
Usage: python server_startup.py  (paths are hard-coded below, relative to the repo root)"""
import re, os, sys, datetime as dt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LOGS = [
    ("v4 commit 10-23", "work_2026-10-23/v4b_v4_commit/vllm_server.log"),
    ("v5 commit 10-23", "work_2026-10-23/v4b_v5_commit/vllm_server.log"),
    ("v6 commit 10-23", "work_2026-10-23/v4b_v6_commit/vllm_server.log"),
    ("v7 commit 10-23", "work_2026-10-23/v4b_v7_commit/vllm_server.log"),
    ("exp1 pilot 10-26", "work_2026-10-27/exp1_pilot_kaggle/out/exp1/vllm_server.log"),
    ("EXP-T 10-27", "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"),
    ("EXP-F A 10-27", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned.log"),
    ("EXP-F A3 10-27", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A3_tuned.log"),
    ("EXP-F A2 10-27", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned_2.log"),
    ("EXP-F1 A 10-27", "work_2026-10-27/exp_f_kaggle/out/expf/server_A_untuned.log"),
    ("EXP-F1 A3 10-27", "work_2026-10-27/exp_f_kaggle/out/expf/server_A3_tuned.log"),
    ("EXP-F1 A2 10-27", "work_2026-10-27/exp_f_kaggle/out/expf/server_A_untuned_2.log"),
    ("EXP-P OFF 10-27", "work_2026-10-27/exp_p_kaggle/out/expp/server_OFF.log"),
    ("EXP-P ON 10-27", "work_2026-10-27/exp_p_kaggle/out/expp/server_ON.log"),
    ("EXP-P OFF2 10-27", "work_2026-10-27/exp_p_kaggle/out/expp/server_OFF_2.log"),
    ("rental R1 v73", "work_2026-10-27/gold_rental/v73_rehearsal_out/v73/R1_v73/vllm_server.log"),
    ("rental R3 v7", "work_2026-10-27/gold_rental/v73_rehearsal_out/v73/R3_v7/vllm_server.log"),
]
TS = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")


def t(line):
    m = TS.search(line)
    return dt.datetime.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S") if m else None


def parse(path):
    L = open(path, encoding="utf-8", errors="replace").read().splitlines()
    ev, took = {}, {}
    def first(key, pat, last=False):
        for l in (reversed(L) if last else L):
            if re.search(pat, l) and t(l):
                ev[key] = t(l); return
    first("banner", r"version 0\.27")
    first("engine", r"Initializing a V1 LLM engine")
    first("w0", r"parallel_state.py.*rank=0 ")
    first("w3", r"parallel_state.py.*rank=3 ")
    first("nccl", r"vLLM is using nccl")
    first("load0", r"Starting to load model")
    first("loaded", r"Model loading took")
    first("compile_dir", r"Using cache directory: .*backbone")
    first("warm_done", r"Initial profiling/warmup run took", )
    first("kv", r"GPU KV cache size")
    first("graphs", r"Graph capturing finished")
    first("ready", r"Application startup complete|Starting vLLM API server|Uvicorn running")
    for key, pat in (("weights_s", r"Loading weights took ([\d.]+) seconds"), ("modelload_s", r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds"),
                     ("compile_s", r"torch.compile took ([\d.]+) s in total"), ("graphcomp_s", r"Compiling a graph for compile range .* takes ([\d.]+) s"),
                     ("warm_s", r"Initial profiling/warmup run took ([\d.]+) s"), ("graphs_s", r"Graph capturing finished in ([\d.]+) secs")):
        took[key] = [float(m.group(1)) for l in L for m in [re.search(pat, l)] if m and ("TP0" in l or "Worker pid" in l or "EngineCore" in l or "pid=" in l)]
    aot = sum("Directly load AOT" in l or "Directly load the compiled graph" in l for l in L)
    kvtok = next((m.group(1) for l in L for m in [re.search(r"KV cache size: ([\d,]+)", l)] if m), "?")
    model = next((re.search(r"model\s+(\S+)", l).group(1) for l in L if "model " in l and "version" not in l and "api_utils" in l and re.search(r"model\s+/", l)), "?")
    return ev, took, aot, kvtok, model


def s(a, b, ev):
    return f"{(ev[b] - ev[a]).total_seconds():5.0f}" if a in ev and b in ev else "    ?"

print(f"{'run':18} {'model dir':52} {'boot>eng':>8} {'eng>w0':>6} {'w0>w3':>5} {'w3>nccl':>7} {'nccl>load':>9} {'wts_s':>12} {'load>cmp':>8} {'compile_s':>14} {'warm_s':>7} {'cmp..kv':>7} {'kv>ready':>8} {'TOTAL':>6} {'aot':>3} kv")
for name, rel in LOGS:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        print(name, "missing"); continue
    ev, took, aot, kvtok, model = parse(p)
    w = ",".join(f"{x:.1f}" for x in took["weights_s"][:1])
    c = ",".join(f"{x:.0f}" for x in took["compile_s"][:2])
    wm = ",".join(f"{x:.0f}" for x in took["warm_s"][:1])
    print(f"{name:18} {model[-52:]:52} {s('banner','engine',ev):>8} {s('engine','w0',ev):>6} {s('w0','w3',ev):>5} {s('w3','nccl',ev):>7} {s('nccl','load0',ev):>9} "
          f"{w:>5}/{s('load0','loaded',ev):>5}s {s('loaded','compile_dir',ev):>8} {c:>14} {wm:>7} {s('compile_dir','kv',ev):>7} {s('kv','ready',ev):>8} {s('banner','ready',ev):>6} {aot:>3} {kvtok}")
