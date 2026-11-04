"""Host-health readout for a Kaggle 4x L4 output dir (commit run, EXP kernel, X1-T-K): was this run on a slow host,
and if so which kind (storage IO, CPU/compile, inter-GPU link)? Read-only; CPU only; standard library only.

Usage:  python -X utf8 host_health.py <out_dir> [<out_dir> ...]
        python -X utf8 host_health.py --selftest      (the real 10-23..10-27 Kaggle runs on disk)

What it reads (any that exist):
  * the Kaggle notebook log (*.log that is a JSON list of {stream_name,time,data});
  * every vLLM server log (vllm_server.log, server_*.log).
What it prints, per run:
  * NVARC start-up (hybrid notebooks only): main import, serialized per-rank import gap, rank-0 cold read of the 4B model;
  * the v6 storage-insurance copy: rc, MB/s, and the mount type of the weights and of the vLLM bundle;
  * vLLM start-up stages: boot, worker spawn, NCCL init, weights, torch.compile, warm-up, total (= G-C 2a basis);
  * steady decode: median generation tok/s over 10 s windows with >= 16 running, no waiting and < 100 prompt tok/s,
    with the KV usage of those windows (decode speed falls with KV, so compare like with like).
Flags (thresholds are the healthy 10-23..10-27 range x ~1.5, see NOTES.md section 2):
  IO_SLOW_COPY      copy < 150 MB/s or not finished          (healthy 399-492 MB/s)
  IO_SLOW_WEIGHTS   weight load > 20 s from /tmp/qwen, or > 100 s from /kaggle/input (healthy 2.8-3.5 / 35-66 s)
  IMPORT_SLOW       serialized per-rank NVARC import gap > 75 s (healthy 41-47; v4 61)
  CPU_SLOW          torch.compile > 200 s or warm-up > 130 s (healthy 153-156 / 74-92, very tight)
  STARTUP_2A        server up > 600 s after 'GPU memory used before server start' (G-C 2a FAILs)
  DECODE_SLOW       steady decode < 0.75 x the healthy reference at the same KV band (possible slow inter-GPU link)
"""
import glob
import json
import os
import re
import statistics as st
import sys
import datetime as dt

TS = re.compile(r"(\d\d-\d\d \d\d:\d\d:\d\d)")
GEN = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, "
                 r"Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
# Healthy Kaggle reference (steady decode, this script's own --selftest on 10-23..10-27 runs), filled at the bottom.
REF = None


def ts(line):
    m = TS.search(line)
    return dt.datetime.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S") if m else None


def nb_lines(path):
    try:
        rows = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(rows, list) or not rows or "data" not in rows[0]:
        return None
    out = []
    for r in rows:
        for l in r["data"].replace("\r", "\n").split("\n"):
            if l.strip():
                out.append((r["time"], l))
    return out


def server_stages(path):
    L = open(path, encoding="utf-8", errors="replace").read().splitlines()
    first = lambda pat: next((ts(l) for l in L if re.search(pat, l) and ts(l)), None)  # noqa: E731
    took = lambda pat: next((float(m.group(1)) for l in L for m in [re.search(pat, l)] if m), None)  # noqa: E731
    ev = {k: first(p) for k, p in (("banner", r"version 0\.\d+"), ("engine", r"Initializing a V1 LLM engine"),
                                   ("w0", r"parallel_state.py.*rank=0 "), ("w3", r"parallel_state.py.*rank=3 "),
                                   ("nccl", r"vLLM is using nccl"), ("kv", r"GPU KV cache size"),
                                   ("graphs", r"Graph capturing finished"))}
    d = lambda a, b: (ev[b] - ev[a]).total_seconds() if ev.get(a) and ev.get(b) else None  # noqa: E731
    model = next((m.group(1) for l in L for m in [re.search(r"model='([^']+)'", l)] if m), "?")
    gens = [tuple(float(x) for x in m.groups()) for l in L for m in [GEN.search(l)] if m]
    steady = [(g, kv) for p, g, run, wait, kv in gens if run >= 16 and wait == 0 and p < 100 and g > 0]
    return {
        "model": model,
        "boot_s": d("banner", "engine"), "spawn_s": d("engine", "w3"), "nccl_s": d("w3", "nccl"),
        "weights_s": took(r"Loading weights took ([\d.]+) seconds"),
        "compile_s": took(r"torch.compile took ([\d.]+) s in total"),
        "warm_s": took(r"Initial profiling/warmup run took ([\d.]+) s"),
        "kv_to_graphs_s": d("kv", "graphs"), "banner_to_graphs_s": d("banner", "graphs"),
        "aot": sum("Directly load" in l for l in L),
        "steady_n": len(steady),
        "steady_gen": st.median([g for g, _ in steady]) if steady else None,
        "steady_kv": st.median([kv for _, kv in steady]) if steady else None,
        "steady": steady,
    }


def nb_facts(L):
    f = lambda pat: next((t for t, l in L if re.search(pat, l)), None)  # noqa: E731
    out = {}
    starts = [f(rf"\[Rank {k}\] start!") for k in range(4)]
    gaps = [b - a for a, b in zip(starts, starts[1:]) if a is not None and b is not None]
    out["rank_gap_s"] = max(gaps) if gaps else None
    out["rank3_start_s"] = starts[3]
    loads = [int(m.group(1)) * 60 + int(m.group(2)) for t, l in L
             for m in [re.search(r"Loading checkpoint shards: 100%.*?\[(\d\d):(\d\d)<", l)] if m]
    out["nvarc_cold_load_s"] = max(loads) if loads else None
    cp = next((l for t, l in L if "[storage] copy" in l), None)
    out["copy_line"] = cp
    if cp:
        m = re.search(r"copy (finished rc \S+|killed while copying|killed before start).*?(\d+) s, (\d+) MB/s", cp)
        out["copy_state"] = m.group(1) if m else "?"
        out["copy_mbs"] = int(m.group(3)) if m else None
        out["weights_mount"] = (re.search(r"source \S+: (\S+)", cp) or [None, "?"])[1]
        out["bundle_mount"] = (re.search(r"vLLM bundle: (\S+)", cp) or [None, "?"])[1]
    gm = f(r"GPU memory used before server start")
    up = f(r"\] server up")
    out["server_up_s"] = up - gm if gm is not None and up is not None else None
    m = next((re.search(r"(\d+) completion tokens in ([\d.]+) min = (\d+) tok/s", l) for t, l in L if "completion tokens in" in l), None)
    out["qwen_toks"] = int(m.group(3)) if m else None
    return out


def ref_ratio(gen, kv):
    """observed / healthy reference at the same KV band (REF = list of (kv, gen) from healthy Kaggle runs)"""
    if REF is None or gen is None or kv is None:
        return None
    near = [g for k, g in REF if abs(k - kv) <= 8]
    return gen / st.median(near) if len(near) >= 3 else None


def readout(d, quiet=False):
    flags, rows = [], []
    logs = [p for p in glob.glob(os.path.join(d, "*.log")) if not re.search(r"server", os.path.basename(p))]
    L = next((x for x in (nb_lines(p) for p in logs) if x), None)
    srv = sorted(set(glob.glob(os.path.join(d, "**", "vllm_server.log"), recursive=True)
                     + glob.glob(os.path.join(d, "**", "server_*.log"), recursive=True)))
    nb = nb_facts(L) if L else {}
    if nb.get("copy_line"):
        rows.append(f"copy: {nb['copy_state']} at {nb['copy_mbs']} MB/s; weights on {nb['weights_mount']}, vLLM bundle on {nb['bundle_mount']}")
        if not str(nb["copy_state"]).startswith("finished rc 0") or (nb["copy_mbs"] or 0) < 150:
            flags.append("IO_SLOW_COPY")
    if nb.get("rank_gap_s") is not None:
        rows.append(f"NVARC: max serialized rank-import gap {nb['rank_gap_s']:.0f} s, rank 3 starts at {nb['rank3_start_s']:.0f} s, "
                    f"rank-0 cold 4B read {nb['nvarc_cold_load_s']} s")
        if nb["rank_gap_s"] > 75:
            flags.append("IMPORT_SLOW")
    if nb.get("server_up_s") is not None:
        rows.append(f"server up {nb['server_up_s']:.0f} s after 'GPU memory used' (2a limit 600)")
        if nb["server_up_s"] > 600:
            flags.append("STARTUP_2A")
    if nb.get("qwen_toks"):
        rows.append(f"Qwen phase final line: {nb['qwen_toks']} tok/s (commit run, 24 outputs)")
    for p in srv:
        s = server_stages(p)
        fm = lambda x: "?" if x is None else f"{x:.0f}"  # noqa: E731
        local = s["model"].startswith("/tmp/") or s["model"].startswith("/workspace/")
        r = ref_ratio(s["steady_gen"], s["steady_kv"])
        rows.append(f"{os.path.relpath(p, d)}: boot {fm(s['boot_s'])} | spawn {fm(s['spawn_s'])} | nccl {fm(s['nccl_s'])} | weights "
                    f"{s['weights_s']} s ({'local' if local else 'input mount'}) | compile {fm(s['compile_s'])} | warm {fm(s['warm_s'])} | "
                    f"banner->graphs {fm(s['banner_to_graphs_s'])} s | AOT loads {s['aot']} | steady decode "
                    f"{fm(s['steady_gen'])} tok/s at KV {fm(s['steady_kv'])}% (n={s['steady_n']})"
                    + (f" = {r:.2f}x healthy" if r else ""))
        if s["weights_s"] is not None and s["weights_s"] > (20 if local else 100):
            flags.append("IO_SLOW_WEIGHTS")
        if (s["compile_s"] or 0) > 200 or (s["warm_s"] or 0) > 130:
            flags.append("CPU_SLOW")
        if r is not None and r < 0.75:
            flags.append("DECODE_SLOW")
    if not quiet:
        print(f"== {d}")
        for x in rows:
            print("   " + x)
        print("   FLAGS:", " ".join(sorted(set(flags))) or "none (healthy on every measured stage)")
    return flags, srv


HEALTHY = [  # real Kaggle 4x L4 runs, 10-23..10-27 (all scored or benched normally)
    "work_2026-10-23/v4b_v4_commit", "work_2026-10-23/v4b_v5_commit", "work_2026-10-23/v4b_v6_commit",
    "work_2026-10-23/v4b_v7_commit", "work_2026-10-27/exp_t_kaggle/out", "work_2026-10-27/exp_p_kaggle/out",
    "work_2026-10-27/exp_f_kaggle/out2", "work_2026-10-27/exp1_pilot_kaggle/out",
]


def build_ref(root):
    ref = []
    for rel in HEALTHY:
        for p in glob.glob(os.path.join(root, rel, "**", "*server*.log"), recursive=True):
            ref += [(kv, g) for g, kv in server_stages(p)["steady"]]
    return ref


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    REF = build_ref(root)
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        print(f"healthy steady-decode reference: {len(REF)} windows; by KV band (median gen tok/s):")
        for lo in range(0, 100, 10):
            g = [x for k, x in REF if lo <= k < lo + 10]
            if g:
                print(f"   KV {lo:2d}-{lo + 9:2d}%: n={len(g):4d}  median {st.median(g):6.1f}  p10 {sorted(g)[len(g) // 10]:6.1f}  "
                      f"p90 {sorted(g)[len(g) * 9 // 10]:6.1f}")
        bad = 0
        for rel in HEALTHY:
            fl, _ = readout(os.path.join(root, rel))
            bad += bool(set(fl) - {"IO_SLOW_WEIGHTS"})
        print(f"\nSELFTEST: {len(HEALTHY) - bad}/{len(HEALTHY)} healthy runs carry no CPU/IO-copy/import/2a/decode flag "
              f"(IO_SLOW_WEIGHTS can fire on an input-mount cold read and is informational there)")
    else:
        for d in sys.argv[1:]:
            readout(d)
