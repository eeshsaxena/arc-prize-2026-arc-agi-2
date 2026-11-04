"""v6 commit read-out (work_2026-10-23/v6_commit_readout.py), CPU only, on the real v4/v5 commit outputs and on
synthetic v6-like variants of the v5 output (healthy + 8192 helps, zombie requests, KV dip with 8192, copy not used,
no aborts, server abort sentinel). Run: python v6_tests/test_readout.py   (V6_TEST_TMP = parent dir for temp files)"""
import contextlib, importlib.util, io, json, os, re, shutil, sys, tempfile

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-23"
spec = importlib.util.spec_from_file_location("ro", ROOT + "/v6_commit_readout.py")
ro = importlib.util.module_from_spec(spec); spec.loader.exec_module(ro)
V5, V4 = ROOT + "/v4b_v5_commit", ROOT + "/v4b_v4_commit"
FAIL = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
    if not ok:
        FAIL.append(name)

def run(d, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        V = ro.main([d, "--baseline", V5] + list(extra))
    return {n.split(" ")[0]: (s, dd) for s, n, dd in V}, {n.split(" ")[0]: n for s, n, dd in V}, buf.getvalue()

# ---- the real v5 commit as its own baseline: every v5 criterion passes; 6a / 8a fail (v5 has neither A1 nor the copy)
v, names, out = run(V5, "--max-batched-expected", "0")
fails = sorted(k for k, (s, d) in v.items() if s == "FAIL")
check("v5 commit: only 6a (no aborts) and 8a (no [storage] line) fail", fails == ["6a", "8a"], f"{fails}")
check("v5 baseline numbers: KV 1,231,485, server up 430 s, eval 3 -> 4, decode median ~477 on 68 windows, wave median "
      "~1688 on 24 windows, probe 6476", "1,231,485" in v["2b"][1] and v["2a"][1] == "430 s" and v["1b"][1] == "NVARC 3 -> hybrid 4"
      and "68 windows 8-75" in v["9a"][1] and "median 476.6" in v["9a"][1] and "wave 24 windows median 1687.85" in v["9b"][1]
      and "probe max 6475.9" in v["9b"][1], f"{v['9a'][1]} | {v['9b'][1]}")
check("v5: server-generated tokens == client tokens + the probe's 444 (ratio 0.999-1.001), no window over 24",
      v["7b"][0] == "PASS" and re.search(r"= (0\.99\d|1\.00\d)", v["7b"][1]) and "+probe" in v["7b"][1] and v["7a"][0] == "PASS", v["7b"][1])
check("v5: 8192 verdict N/A (flag not set)", v["VERDICT"][1].startswith("N/A"))
v, _, _ = run(V4, "--max-batched-expected", "0")
check("v4 commit: same picture (ratio ~1.000, wave median ~2030 = the 2.0-2.1K the plan quotes)",
      v["7b"][0] == "PASS" and "wave 24 windows median 2030.5" in v["9b"][1], v["9b"][1])

# ---- synthetic v6 runs built from the v5 output
def make(td, name, srv_edit=None, recs_edit=None, nb_edit=None):
    d = os.path.join(td, name)
    os.makedirs(d)
    s = open(V5 + "/vllm_server.log", encoding="utf-8", errors="ignore").read()
    s = s.replace("'max_num_seqs': 24,", "'max_num_seqs': 24, 'max_num_batched_tokens': 8192,", 1)
    s = s.replace("Filesystem type for checkpoints: NFS.", "Filesystem type for checkpoints: OVERLAY.")
    s = srv_edit(s) if srv_edit else s
    open(d + "/vllm_server.log", "w", encoding="utf-8").write(s)
    R = [json.loads(l) for l in open(V5 + "/qwen_records.jsonl")]
    for r in R[:3]:
        r.update(mode="aborted", finish="a1_abort", stage1=6144)
    R = recs_edit(R) if recs_edit else R
    open(d + "/qwen_records.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R))
    L = json.load(open(V5 + "/arc-agi2-hybrid-v4b.log"))
    for e in L:
        if "final merge:" in e["data"]:
            e["data"] = e["data"].replace("admitted 24/24;", f"admitted 24/24, aborted {sum(1 for r in R if r.get('mode') == 'aborted')};")
    i = next(k for k, e in enumerate(L) if "Writing qwen_phase.py" in e["data"])
    L.insert(i, {"stream_name": "stdout", "time": L[i]["time"], "data":
                 "[storage] copy finished rc 0 (start: gpu, 316 s after cell 1): 28.75 of 28.75 GiB, 66 files, 0 size mismatches, "
                 "95 s, 325 MB/s; source /kaggle/input/models/x: nfs4 a:/m on /kaggle/input; /tmp: overlay overlay on /; "
                 "vLLM bundle: nfs4 a:/m on /kaggle/input -> /tmp/qwen\n"})
    L = nb_edit(L) if nb_edit else L
    json.dump(L, open(d + "/arc-agi2-hybrid-v4b.log", "w"))
    return d

def scale_wave(s, f):
    """Multiply 'Avg prompt throughput' of every window after the v5 decode plateau (window 76 on) by f."""
    out, n = [], 0
    for l in s.splitlines(keepends=True):
        if "Avg prompt throughput" in l:
            n += 1
            if n >= 76:
                l = re.sub(r"Avg prompt throughput: ([\d.]+)", lambda m: f"Avg prompt throughput: {float(m.group(1)) * f:.1f}", l)
        out.append(l)
    return "".join(out)

with tempfile.TemporaryDirectory(dir=os.environ.get("V6_TEST_TMP") or None) as td:
    d = make(td, "healthy", srv_edit=lambda s: scale_wave(s, 1.8))
    v, _, out = run(d)
    fails = sorted(k for k, (s, dd) in v.items() if s == "FAIL")
    check("healthy v6 (3 aborts, copy used from OVERLAY, prefill wave x1.8): no FAIL, no WARN, verdict ADOPT 8192",
          not fails and not any(s == "WARN" for s, _ in v.values()) and v["VERDICT"][1] == "ADOPT 8192", f"{fails} {v['VERDICT']}")
    check("healthy v6: A1 rows 6a/6b/6c/6d and storage rows 8a/8b/8c pass",
          all(v[k][0] == "PASS" for k in ("6a", "6b", "6c", "6d", "8a", "8b", "8c")), str({k: v[k][0] for k in ("6a", "6b", "6c", "6d", "8a", "8b", "8c")}))
    d = make(td, "noeffect")  # 8192 on, but the prefill wave is no faster than v5's
    v, _, _ = run(d)
    check("8192 without a faster prefill wave -> REJECT (rebuild with MAX_BATCHED=0), the v6 run itself still passes",
          v["VERDICT"][1].startswith("REJECT 8192") and "wave prefill median" in v["VERDICT"][1]
          and not any(s == "FAIL" for s, _ in v.values()), v["VERDICT"][1])
    d = make(td, "kvdip", srv_edit=lambda s: scale_wave(s.replace("GPU KV cache size: 1,231,485 tokens", "GPU KV cache size: 1,101,000 tokens"), 1.8))
    v, _, _ = run(d)
    check("KV 1.10M with 8192 -> 2b WARN 'rebuild with MAX_BATCHED=0' (not a v6 failure) and verdict REJECT",
          v["2b"][0] == "WARN" and "MAX_BATCHED=0" in v["2b"][1] and v["VERDICT"][1].startswith("REJECT") and "KV" in v["VERDICT"][1]
          and not any(s == "FAIL" for s, _ in v.values()), f"{v['2b']} {v['VERDICT']}")
    d = make(td, "kvlow_noflag", srv_edit=lambda s: s.replace("'max_num_batched_tokens': 8192, ", "").replace(
        "GPU KV cache size: 1,231,485 tokens", "GPU KV cache size: 1,101,000 tokens"))
    v, _, _ = run(d, "--max-batched-expected", "0")
    check("KV 1.10M WITHOUT the flag -> 2b FAIL", v["2b"][0] == "FAIL", f"{v['2b']}")
    def slowdecode(s):
        out, n = [], 0
        for l in s.splitlines(keepends=True):
            if "Avg prompt throughput" in l:
                n += 1
                if 8 <= n <= 75:
                    l = re.sub(r"Avg generation throughput: ([\d.]+)", lambda m: f"Avg generation throughput: {float(m.group(1)) * 0.9:.1f}", l)
            out.append(l)
        return scale_wave("".join(out), 1.8)
    d = make(td, "slowdecode", srv_edit=slowdecode)
    v, _, _ = run(d)
    check("decode 10% slower on the plateau -> REJECT with the decode reason", v["VERDICT"][1].startswith("REJECT")
          and "decode" in v["VERDICT"][1], v["VERDICT"][1])
    def zombies(s):  # aborted requests keep decoding: Running stays 24 while 3 stage-2 requests wait, and extra tokens
        out, n = [], 0
        for l in s.splitlines(keepends=True):
            if "Avg prompt throughput" in l:
                n += 1
                if 76 <= n <= 90:
                    l = l.replace(re.search(r"Waiting: \d+ reqs", l).group(0), "Waiting: 3 reqs")
                    l = re.sub(r"Running: \d+ reqs", "Running: 24 reqs", l)
                    l = re.sub(r"Avg generation throughput: ([\d.]+)", lambda m: f"Avg generation throughput: {float(m.group(1)) + 400:.1f}", l)
            out.append(l)
        return "".join(out)
    d = make(td, "zombies", srv_edit=zombies)
    v, _, _ = run(d)
    check("zombie requests -> 7a FAIL (Running + Waiting > 24 in 15 windows) and 7b FAIL (server tokens >> client)",
          v["7a"][0] == "FAIL" and "15 windows over" in v["7a"][1] and v["7b"][0] == "FAIL", f"{v['7a']} {v['7b']}")
    def one_transient(s):
        out, n = [], 0
        for l in s.splitlines(keepends=True):
            if "Avg prompt throughput" in l:
                n += 1
                if n == 77:
                    l = re.sub(r"Waiting: \d+ reqs", "Waiting: 2 reqs", l)  # 23 + 2 = 25 for one window
            out.append(l)
        return "".join(out)
    d = make(td, "transient", srv_edit=one_transient)
    v, _, _ = run(d)
    check("one transient window at 25 (disconnect not yet seen when the stage 2 arrived) -> 7a still PASS",
          v["7a"][0] == "PASS" and "1 windows over" in v["7a"][1], v["7a"][1])
    d = make(td, "nocopy", nb_edit=lambda L: [dict(e, data=e["data"].replace("-> /tmp/qwen", "-> original dir").replace(
        "copy finished rc 0", "copy killed while copying")) for e in L],
             srv_edit=lambda s: scale_wave(s.replace("Filesystem type for checkpoints: OVERLAY.", "Filesystem type for checkpoints: NFS."), 1.8))
    v, nm, _ = run(d)
    check("copy not finished in the commit -> 8b WARN '/tmp/qwen path stays untested', no FAIL",
          v["8b"][0] == "WARN" and "untested" in nm["8b"] and v["8b"][1].endswith("-> original dir")
          and not any(s == "FAIL" for s, _ in v.values()), f"{v['8b']}")
    d = make(td, "slowload", srv_edit=lambda s: scale_wave(s.replace("Loading weights took 34.90 seconds", "Loading weights took 120.00 seconds"), 1.8))
    v, _, _ = run(d)
    check("copy used but the weight load took 120 s -> 8c WARN", v["8c"][0] == "WARN" and "120.0" in v["8c"][1], f"{v['8c']}")
    d = make(td, "noabort", recs_edit=lambda R: [dict(r, mode="forced", finish="length") for r in R])
    v, _, _ = run(d)
    check("no aborted record -> 6a FAIL; final 'aborted 0' consistent", v["6a"][0] == "FAIL" and v["6b"][0] == "PASS", f"{v['6a']} {v['6b']}")
    d = make(td, "wrongsentinel", recs_edit=lambda R: [dict(r, finish="abort") if r.get("mode") == "aborted" else r for r in R])
    v, _, _ = run(d)
    check("aborted records with finish 'abort' (the old sentinel) -> 6c FAIL", v["6c"][0] == "FAIL", f"{v['6c']}")
    d = make(td, "errors", recs_edit=lambda R: R[:23] + [dict(R[23], error="RuntimeError('HTTP 400')")])
    v, _, _ = run(d)
    check("an error field -> 3 FAIL", v["3"][0] == "FAIL", f"{v['3']}")
    d = make(td, "worse", nb_edit=lambda L: [dict(e, data=e["data"].replace("NVARC only 3 -> hybrid 4", "NVARC only 3 -> hybrid 2")) for e in L])
    v, _, _ = run(d)
    check("hybrid below NVARC-only -> 1b FAIL", v["1b"][0] == "FAIL", f"{v['1b']}")
    d = make(td, "noflag")
    v, _, _ = run(d, "--max-batched-expected", "4096")
    check("server ran without the expected --max-num-batched-tokens -> 9d FAIL", v.get("9d", ("?",))[0] == "FAIL", f"{v.get('9d')}")
print("RESULT", "ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
