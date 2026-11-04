"""v8_commit_readout.py --mode off (FORGE_PLAN section 3 G-C for a harness-off v7.x commit such as v7.3) and the
auto-detected mode, on copies of the REAL version-7 commit output (work_2026-10-23/v4b_v7_commit). CPU only, network
only on 127.0.0.1.
  * self-check: version 7's own commit, mode auto -> off, reads PASS (the CLI exits 0); the only WARN is G4's
    "'!' x 32 not checkable" (no timing file before v7.3); with a clean v7.3 timing file and an r1 line: 0 FAIL, 0 WARN;
  * auto-detect: a 'harness R' / 'harness A' line or a chain record -> R / A, whose lines are exactly --mode R's
    (harness R/A behaviour unchanged); --mode / --harness override it;
  * every G-C line fails on its defect: 1a (2.5 WARN, 2.0 / missing FAIL), 3b (an unparsed record), G1 (no 'done', a
    'FAILED, keeping' line, no commit eval), G2 (bad cell, missing task, unreadable file), G3 (routed count; a dump
    count alone WARNs), G4 (empty stage-2, a garbage line in the timing file; a file without its start line WARNs),
    G5 ('sweep timed out'), G6 (prefix
    caching in the server args WARNs), G7 (--expect-route-order r1 without the r1 line), R1 (route() exceptions);
  * the real-TB fixture rules (10-28, SATURDAY_BUILDS.md 3.4): 3b does not count an A1 abort that keeps NVARC's
    candidate and FAILs with no parsed record; a defect-1-shaped record outside a TB run FAILs 3b; TB5 on PROBE_TB SKIP
    reads the classified records; TB6 WARNs on a 'watchdog error' line; TB7 is INFO after the plain-restart fallback
    (the end-to-end cases on the real-TB fixtures are test_v73_realtb.py);
  * qwen_phase's garbage note: Runner.finish on a trace with '!' x 32 -> one {"type": "garbage"} timing line (commit
    lines keep type 'commit'), nothing for clean traces, never raises; end to end through main() against the fake
    server, the garbage trace is noted, records and log carry nothing new, and the readout's G4 FAILs on it.
Run: python v8_tests/test_v73_readout_off.py
"""
import contextlib, io, json, os, re, shutil, subprocess, sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402
import v8_commit_readout as RO  # noqa: E402

V7C = C.ROOT + "/work_2026-10-23/v4b_v7_commit"
LOG = "arc-agi2-hybrid-v4b.log"
RL = "route order r1: 167 routed outputs, 0 route() exceptions (v7 key kept); first ['0934a4d8_0']"
CLEAN = [{"type": "start", "t0_epoch": 1.0, "uptime_s": 25200.0, "uptime_epoch": 1.2},
         {"type": "commit", "key": "d35bdbdc_0", "via": "abort", "forced": True, "prompt_tokens": 8500, "t": 9.0,
          "seconds": 20.0, "tokens": 310, "ttft": 3.0},
         {"type": "commit", "key": "faa9f03d_1", "via": "probe", "forced": True, "prompt_tokens": 64740, "t": 1.0,
          "seconds": 64.0, "tokens": 444, "ttft": 11.0}]


def readout(d, extra=()):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        V = RO.main([d] + list(extra))
    return V, {n.split(" ")[0]: (s, x) for s, n, x in V}, buf.getvalue()


def make(td, name, timing=None, log_edit=None, recs_edit=None, sub_edit=None, srv_edit=None):
    d = os.path.join(td, name)
    shutil.copytree(V7C, d)
    if timing is not None:
        with open(os.path.join(d, "qwen_records_timing.jsonl"), "w") as f:
            for t in timing:
                f.write(json.dumps(t) + "\n")
    if log_edit:
        L = json.load(open(os.path.join(d, LOG), encoding="utf-8"))
        json.dump(log_edit(L), open(os.path.join(d, LOG), "w", encoding="utf-8"))
    if recs_edit:
        R = [json.loads(l) for l in open(os.path.join(d, "qwen_records.jsonl"))]
        with open(os.path.join(d, "qwen_records.jsonl"), "w") as f:
            for r in recs_edit(R):
                f.write(json.dumps(r) + "\n")
    if sub_edit:
        p = os.path.join(d, "submission.json")
        s = sub_edit(json.load(open(p)))
        if s is None:
            os.remove(p)
        else:
            json.dump(s, open(p, "w"))
    if srv_edit:
        p = os.path.join(d, "vllm_server.log")
        s = open(p, "rb").read().decode("utf-8", "ignore")  # read before the write below truncates the file
        open(p, "wb").write(srv_edit(s).encode("utf-8"))
    return d


def add_after(key, line):
    """A qwen log line inserted after the first line containing key, with the same clock prefix."""
    def f(L):
        i = next(j for j, e in enumerate(L) if key in e["data"])
        return L[:i + 1] + [dict(L[i], data=L[i]["data"].split("[qwen +")[0] + "[qwen +0.1m] " + line + "\r\n")] + L[i + 1:]
    return f


def sub_log(old, new):
    return lambda L: [dict(e, data=e["data"].replace(old, new)) for e in L]


def drop_log(key):
    return lambda L: [e for e in L if key not in e["data"]]


def fails(v):
    return sorted(k for k, (s, _) in v.items() if s == "FAIL")


def warns(v):
    return sorted(k for k, (s, _) in v.items() if s == "WARN")


GC = ["1a", "1b", "3", "3b", "4", "G1", "G2", "G3", "G4", "G5", "G6", "H0", "T1", "T2", "T3", "R1"]
with tempfile.TemporaryDirectory() as td:
    # ---- self-check on version 7's commit
    V, v, out = readout(V7C)
    C.check("version 7's commit: auto-detected mode off", "mode off (auto: no harness line, no chain record)" in out,
            out.splitlines()[0][-160:])
    C.check("version 7's commit reads PASS in off mode: 0 FAIL, the only WARN is G4's missing timing file",
            fails(v) == [] and warns(v) == ["G4"] and "not checkable: no timing file" in v["G4"][1]
            and out.rstrip().endswith("=> PASS: 0 failed, 1 warnings"), (fails(v), warns(v)))
    C.check("off mode lists every G-C line once, H0 after them, T1-T3 and R1 last",
            all(k in v for k in GC) and [n.split(" ")[0] for _, n, _ in V][-5:] == ["H0", "T1", "T2", "T3", "R1"]
            and not any(re.match(r"H\d*[1-9]", k) for k in v), [n.split(" ")[0] for _, n, _ in V])
    C.check("G-C lines on version 7: 1a 3.0 PASS, 3b 24/24, G2 120 tasks / 172 outputs, G3 (24, 172, 24, 5) both",
            v["1a"] == ("PASS", "3.0 (baseline 3.0)") and v["3b"][0] == "PASS" and "120 tasks, 172 outputs" in v["G2"][1]
            and "(24, 172, 24, 5), version 7 (24, 172, 24, 5)" in v["G3"][1]
            and all(v[k][0] == "PASS" for k in ("1b", "3", "4", "G1", "G2", "G3", "G5", "G6", "H0")), {k: v[k] for k in ("1a", "G3")})
    r = subprocess.run([sys.executable, os.path.join(C.ROOT, "work_2026-10-27/v8_tests/v8_commit_readout.py"), V7C],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    C.check("CLI on version 7's commit (no flag): exit code 0", r.returncode == 0, r.stdout[-300:] + r.stderr[-300:])
    V, v, out = readout(make(td, "clean", CLEAN, add_after("routing:", RL)))
    C.check("version 7's commit + a clean v7.3 timing file + r1 line: 0 FAIL, 0 WARN, G4 PASS, R1 PASS",
            fails(v) == [] and warns(v) == [] and v["G4"][0] == "PASS" and v["R1"][0] == "PASS"
            and "route order r1: 167 routed outputs" in v["G3"][1], (fails(v), warns(v), v["G3"]))
    Vc = V

    # ---- auto-detect; harness R / A lines unchanged
    Vr, vr, _ = readout(V7C, ["--mode", "R"])
    C.check("--mode R on version 7's commit: the harness R lines, which FAIL H1, H2, H4, H5, H12 (as before)",
            fails(vr) == ["H1", "H12", "H2", "H4", "H5"] and "G1" not in vr and "H0" not in vr, fails(vr))
    hline = ("harness R: 4 code tasks (4 routed outputs, expected >= 600 cells) + 20 direct outputs; caps (2048, 2048, "
             "8192), code 2048, budget 110000, 24 slots shared")
    for tag, line, want in (("R", hline, "R"), ("A", hline.replace("harness R", "harness A"), "A"),
                            ("Runavail", "harness R unavailable, v7 direct path: ImportError()", "R")):
        d = make(td, "auto" + tag, CLEAN, add_after("routing:", line))
        Va, _, out = readout(d)
        Vm, _, _ = readout(d, ["--mode", "R"])
        C.check(f"auto: '{line[:30]}...' -> mode {want}, lines == --mode R's", f"mode {want} (auto: 'harness {want}' line"
                in out and Va == Vm, out.splitlines()[0][-120:])
    d = make(td, "autochain", CLEAN, recs_edit=lambda R: R + [{"type": "chain", "task": "x", "keys": ["x_0"],
                                                              "iterations": 1}])
    _, _, out = readout(d)
    C.check("auto: a chain record (no harness line) -> mode R", "mode R (auto: chain records" in out, out.splitlines()[0][-80:])
    _, v, out = readout(make(td, "force", CLEAN, add_after("routing:", hline)), ["--harness", "off"])
    C.check("--harness off (alias of --mode) overrides auto: off lines, H0 FAILs on the harness line",
            "mode off (--mode)" in out and v["H0"][0] == "FAIL" and "G1" in v, v.get("H0"))
    Va, _, _ = readout(make(td, "autooff", CLEAN, add_after("routing:", RL)))
    Vo, _, _ = readout(make(td, "forceoff", CLEAN, add_after("routing:", RL)), ["--mode", "off"])
    C.check("auto on a v7.3-style commit == --mode off", Va == Vo == Vc)

    # ---- each G-C defect
    def case(name, want_fail=(), want_warn=(), extra=(), **kw):
        kw.setdefault("timing", CLEAN)
        _, v, _ = readout(make(td, name, **kw), extra)
        ok = fails(v) == sorted(want_fail) and warns(v) == sorted(want_warn)
        C.check(f"{name}: FAIL {sorted(want_fail)}, WARN {sorted(want_warn)}", ok,
                (fails(v), warns(v), {k: v[k] for k in set(want_fail) | set(want_warn) if k in v}))
        return v

    case("nvarc25", want_warn=["1a"], log_edit=sub_log("Pass-A-only score: 3.0", "Pass-A-only score: 2.5"))
    case("nvarc20", want_fail=["1a"], log_edit=sub_log("Pass-A-only score: 3.0", "Pass-A-only score: 2.0"))
    case("nvarc_missing", want_fail=["1a"], log_edit=drop_log("Pass-A-only score"))

    def unparsed(R):
        R[5]["parsed"] = False
        return R
    case("unparsed", want_fail=["3b"], recs_edit=unparsed)
    case("no_done", want_fail=["G1"], log_edit=drop_log("[qwen +23.5m] done"))
    case("failed_line", want_fail=["G1"], log_edit=add_after("final merge:", "FAILED, keeping submission.json as is: "
                                                             "RuntimeError('x')"))
    case("no_eval", want_fail=["1b", "G1"], log_edit=drop_log("commit eval"))
    case("traceback", want_warn=["G1"], log_edit=add_after("final merge:", "Traceback (most recent call last):"))

    def bad_cell(s):
        s["0934a4d8"][0]["attempt_2"][0][0] = 10
        return s
    case("bad_cell", want_fail=["G2"], sub_edit=bad_cell)

    def no_attempt(s):
        del s["0934a4d8"][0]["attempt_1"]
        return s
    case("no_attempt", want_fail=["G2"], sub_edit=no_attempt)
    case("missing_task", want_fail=["G2"], sub_edit=lambda s: {k: x for k, x in s.items() if k != "0934a4d8"})
    case("no_submission", want_fail=["G2"], sub_edit=lambda s: None)
    case("routed23", want_fail=["G3"], log_edit=sub_log("routing: 24 of 172", "routing: 23 of 172"))
    case("dumps6", want_warn=["G3"], log_edit=sub_log("NVARC dumps for 5 outputs", "NVARC dumps for 6 outputs"))

    def empty2(R):
        R[0]["stage2"] = 0
        return R
    case("empty_stage2", want_fail=["G4"], recs_edit=empty2)

    def forced_no2(R):
        R[16].pop("stage2")
        return R
    case("forced_without_stage2", want_fail=["G4"], recs_edit=forced_no2)
    v = case("garbage_line", want_fail=["G4"], timing=CLEAN + [{"type": "garbage", "key": "eee78d87_0", "mode": "aborted",
                                                                "at_char": 1200}])
    C.check("G4 names the garbage trace", "eee78d87_0" in v["G4"][1], v["G4"])
    v = case("timing_no_start", want_warn=["G4"], timing=CLEAN[1:])
    C.check("G4: a timing file without its start line is not a clean '!' check", "without its start line" in v["G4"][1],
            v["G4"])
    case("sweep_timeout", want_fail=["G5"], log_edit=add_after("final merge:", "sweep timed out; keeping what finished"))
    case("prefix_cache", want_warn=["G6"], srv_edit=lambda s: s.replace("'max_num_seqs': 24,", "'max_num_seqs': 24, "
                                                                        "'enable_prefix_caching': True,", 1))
    case("expect_r1_missing", want_fail=["G7"], extra=["--expect-route-order", "r1"])
    case("expect_r1_ok", extra=["--expect-route-order", "r1"], log_edit=add_after("routing:", RL))
    case("expect_v7_ok", extra=["--expect-route-order", "v7"])
    case("r1_exceptions", want_fail=["R1"], log_edit=add_after("routing:", RL.replace("0 route()", "2 route()")))

    # 3b (real-TB fixture rules, SATURDAY_BUILDS.md 3.4): an A1 abort that keeps NVARC's candidate is not counted; a
    # defect-1-shaped record is exempt only in a TB run (3c), so here (no --inline-commit, no TB line) it FAILs 3b
    def cand(R):
        R[9].update(votes=1, parsed=False)
        R[9].pop("stage2")
        return R
    v = case("cand_abort", recs_edit=cand)
    k9 = [json.loads(l) for l in open(os.path.join(V7C, "qwen_records.jsonl"))][9]["key"]
    C.check("3b names the NVARC-candidate abort it does not count; no 3c line outside a TB run",
            "1 A1 aborts of NVARC-candidate outputs" in v["3b"][1] and k9 in v["3b"][1] and "3c" not in v, v["3b"])

    def d1_shape(tb):
        def f(R):
            R[4].update(cap=6130, stage1=6145, votes=1, parsed=False, **({"tb": True} if tb else {}))
            R[4].pop("stage2")
            return R
        return f
    case("defect1_shape_no_tb_votes1", recs_edit=d1_shape(False))  # a candidate abort: not counted either way

    def d1_blank_unparsed(R):
        R[4].update(cap=6130, stage1=6145, parsed=False, tb=True)
        return R
    case("defect1_shape_outside_a_tb_run", want_fail=["3b"], recs_edit=d1_blank_unparsed)

    def all_cand(R):
        for r in R:
            r.update(votes=1, parsed=False, mode="aborted", finish="a1_abort")
            r.pop("stage2", None)
        return R
    case("no_record_parsed", want_fail=["3b", "6b"], recs_edit=all_cand)  # 3b needs >= 1 parsed; 6b: 'aborted 15'

# ---- qwen_phase: the garbage note
qp8 = C.load(C.QP_V8, "qp8_ro_off")
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.TOKDIR)
run = qp8.Runner(types.SimpleNamespace(seq_rate_prior=15.0), tok, {}, {}, None)
BANG = "Thinking." + "!" * 40 + "\n</think>\n\n[[1, 2]]"
for k, text in (("a_0", "x</think>\n\n[[1, 2]]"), ("b_0", BANG), ("c_0", "!" * 31 + "</think>[[3]]")):
    run.finish(k, text, {"key": k, "mode": "natural", "t0": time.time()})
run.note_garbage("d_0", None, {})  # not a str: must not raise
C.check("finish(): one garbage entry, for the '!' x 40 trace only (31 '!' is not garbage); answers as before",
        run.timing == [{"type": "garbage", "key": "b_0", "mode": "natural", "at_char": 9}]
        and set(run.answers) == {"a_0", "b_0", "c_0"} and [r["key"] for r in run.records] == ["a_0", "b_0", "c_0"], run.timing)
run.timing.insert(0, {"key": "a_0", "via": "stage2", "forced": False, "prompt_tokens": 9, "t": 1.0, "seconds": 1.0,
                      "tokens": 3})
with tempfile.TemporaryDirectory() as td:
    args = types.SimpleNamespace(records=os.path.join(td, "qwen_records.jsonl"), uptime0=None)
    qp8.write_timing(args, run)
    L = [json.loads(l) for l in open(os.path.join(td, "qwen_records_timing.jsonl"))]
    C.check("write_timing: start, the commit line typed 'commit' (key order as before), the garbage line typed 'garbage'",
            [x["type"] for x in L] == ["start", "commit", "garbage"] and list(L[1])[-1] == "type", L)

# ---- end to end through main(): a garbage trace is noted in the timing file only
ch, sol, nv, rf = C.eval2()
srv = C.FakeServer(ch)
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
votes = {k: rf[k]["top_votes"] for k in keys_all if rf[k]["top_votes"] > 0}
first = [k for k, _, _ in qp8.route(ch, votes, 3, tok)[:6]]
BAD = first[2]


def script(server, ent):
    if ent["kind"] != "direct":
        return None
    if ent["stage"] == "commit":
        return {"text": "[[5, 5], [5, 5]]", "finish": "stop"}
    bang = "!" * 64 if ent["id"] == BAD else ""
    return {"text": "Let me look at the rows." + bang + "\n</think>\n\nThe answer:\n[[1, 2], [3, 4]]", "finish": "stop"}


srv.script = script
with tempfile.TemporaryDirectory() as td:
    shutil.copy(C.NVARC, os.path.join(td, "submission.json"))
    C.write_dumps(os.path.join(td, "dumps"), keys_all, nv, rf)
    out = C.run_main(qp8, ["--end-time", str(time.time() + 3 * 3600), "--submission", os.path.join(td, "submission.json"),
                           "--tasks", C.CH, "--dumps", os.path.join(td, "dumps"), "--model-dir", C.TOKDIR, "--no-server",
                           "--url", srv.url, "--records", os.path.join(td, "qwen_records.jsonl"), "--server-log",
                           os.path.join(td, "server.log"), "--min-start", "0", "--max-outputs", "6"])
    recs = [json.loads(l) for l in open(os.path.join(td, "qwen_records.jsonl"))]
    T = [json.loads(l) for l in open(os.path.join(td, "qwen_records_timing.jsonl"))]
    g = [t for t in T if t["type"] == "garbage"]
    C.check(f"main(): the '!' x 64 trace of {BAD} -> exactly one garbage line; records carry no new field; log silent",
            [t["key"] for t in g] == [BAD] and all(set(r) <= {"key", "votes", "prompt_tokens", "cap", "stage1", "finish",
                                                              "mode", "stage2", "parsed", "seconds"} for r in recs)
            and len(recs) == 6 and "garbage" not in out and "final merge:" in out, (g, out[-300:]))
    d = os.path.join(td, "commit")
    shutil.copytree(V7C, d)
    shutil.copy(os.path.join(td, "qwen_records_timing.jsonl"), d)
    _, v, _ = readout(d)
    C.check("readout of that timing file: G4 FAIL naming the trace", v["G4"][0] == "FAIL" and BAD in v["G4"][1], v["G4"])

# ================================================================ v7.3 TB: tb_verdicts + the args parser (G-C TB0-TB7)
TBP = RO.TB_PHRASE


def tbv(text, recs, args, expect=False, allow_death=False):
    V = RO.tb_verdicts(text, recs, args, expect, allow_death)
    return {n.split(" ")[0]: (s, x) for s, n, x in V}, V


def tb_log(on=True, probe="OK", pids=532, guard="3/3", forced=8, exact=8, fb=0, gon=True, lost=0, restarts=0,
           extra_lines=()):
    L = [f"inline commit: {'ON' if on else 'OFF (patched holder not installed; version 7 commit)'}"]
    if probe:
        L.append(f"PROBE_TB {probe}: key faa9f03d_1, phrase expected at 511, first '</think>' at 511, {pids} ids, "
                 f"finish length, 25s" if probe != "SKIP" else "PROBE_TB SKIP: key faa9f03d_1 closed its thinking at "
                 "token 300 < 511 by itself; the guard decides")
    if guard:
        L.append(f"inline commit: guard passed ({guard} forced records exact)")
    L += list(extra_lines)
    L.append(f"inline commit: forced {forced}, exact {exact}, fallbacks {fb}, guard {'on' if gon else 'off'}; "
             f"watchdog: {lost} lost streams, {restarts} restarts")
    return "\n".join("12:00:00 [qwen +1.0m] " + x for x in L) + "\n"


def tb_recs(n_forced=8, n_other=16, no_tb=0, not_exact=0, fallback=0, retok=0):
    R = []
    for i in range(n_forced):
        r = {"key": f"f_{i}", "tb": True, "mode": "forced", "stage2": 100 + i}
        if i >= not_exact:
            r.update(tb_exact=True, tb_p0=17000)
        R.append(r)
    for i in range(fallback):
        R.append({"key": f"fb_{i}", "tb": True, "mode": "forced", "tb_fallback": True, "tb_exact": False, "stage2": 50})
    for i in range(retok):
        R.append({"key": f"rt_{i}", "tb": True, "mode": "forced", "tb_exact": True, "tb_p0": 1, "tb_ids": "retokenized",
                  "stage2": 9})
    for i in range(n_other):
        r = {"key": f"o_{i}", "mode": "natural" if i % 2 else "aborted"}
        if i >= no_tb:
            r["tb"] = True
        R.append(r)
    return R


GARGS = {"max_num_seqs": 24, "reasoning_config": {"reasoning_parser": "", "reasoning_start_str": "<think>",
                                                  "reasoning_end_str": TBP}}

# the parser reads a ReasoningConfig(...) non-default args line (ast.literal_eval refuses it)
line = ("non-default args: {'model': '/x', 'max_num_seqs': 24, 'reasoning_config': ReasoningConfig("
        "reasoning_parser='', reasoning_start_str='<think>', reasoning_end_str='" + TBP.replace("\n", "\\n") + "')}")
pa = RO.parse_args_text(line.split("non-default args:", 1)[1])
C.check("parse_args_text reads ReasoningConfig(...): dict, reasoning_end_str == TB_PHRASE, other fields kept",
        isinstance(pa, dict) and pa.get("max_num_seqs") == 24
        and pa.get("reasoning_config", {}).get("reasoning_end_str") == TBP, pa.get("reasoning_config"))
C.check("parse_args_text on a plain dict still works (ast.literal_eval path)",
        RO.parse_args_text(" {'max_num_seqs': 24, 'kv_cache_dtype': 'fp8'}") == {"max_num_seqs": 24, "kv_cache_dtype": "fp8"})

# a good TB run: TB0-TB7 all PASS (no forced record present only WARNs TB2)
v, _ = tbv(tb_log(), tb_recs(), GARGS)
C.check("TB good run: TB0-TB7 all PASS", all(v[k][0] == "PASS" for k in
        ("TB0", "TB1", "TB2", "TB3", "TB4", "TB5", "TB6", "TB7")), {k: v[k] for k in v})

# TB absent: no line + expect False -> no TB lines at all; expect True -> only TB0, FAIL
v, V = tbv("routing: 24 of 172\nfinal merge: ...\n", [], {})
C.check("TB: no 'inline commit' line and expect False -> no TB lines", V == [], V)
v, V = tbv("routing: 24 of 172\n", [], {}, expect=True)
C.check("TB: --inline-commit but no 'inline commit' line -> only TB0 FAIL", [n.split()[0] for _, n, _ in V] == ["TB0"]
        and v["TB0"][0] == "FAIL", V)

cases = [
    ("TB0 OFF at start", tb_log(on=False), tb_recs(), GARGS, False, {"TB0": "FAIL"}),
    ("TB1 PROBE SKIP", tb_log(probe="SKIP"), tb_recs(), GARGS, False, {"TB1": "WARN"}),
    ("TB1 PROBE FAIL", tb_log(probe="FAIL"), tb_recs(), GARGS, False, {"TB1": "FAIL"}),
    ("TB1 no PROBE line", tb_log(probe=None), tb_recs(), GARGS, False, {"TB1": "FAIL"}),
    ("TB2 exact != forced", tb_log(exact=7), tb_recs(not_exact=1), GARGS, False, {"TB2": "FAIL", "TB4": "FAIL"}),
    ("TB2 fallbacks > 0", tb_log(fb=2), tb_recs(), GARGS, False, {"TB2": "FAIL"}),
    ("TB2 guard off", tb_log(gon=False), tb_recs(), GARGS, False, {"TB2": "FAIL"}),
    ("TB2 forced 0 (no forced record)", tb_log(forced=0, exact=0, guard=None), tb_recs(n_forced=0), GARGS, False,
     {"TB2": "WARN"}),
    ("TB3 TB-off line mid-run", tb_log(extra_lines=["inline commit OFF for every new request (PROBE_TB FAIL): version "
     "7 two-stage commit"]), tb_recs(), GARGS, False, {"TB3": "FAIL"}),
    ("TB4 a record without 'tb'", tb_log(), tb_recs(no_tb=1), GARGS, False, {"TB4": "FAIL"}),
    ("TB4 a tb_fallback record", tb_log(fb=1, forced=8, exact=8), tb_recs(fallback=1), GARGS, False, {"TB4": "FAIL"}),
    ("TB5 a re-tokenized record", tb_log(forced=9, exact=9), tb_recs(retok=1), GARGS, False, {"TB5": "FAIL"}),
    ("TB5 probe 0 ids", tb_log(pids=0), tb_recs(), GARGS, False, {"TB5": "FAIL"}),
    ("TB6 ENGINE_DEATH (not allowed)", tb_log(extra_lines=["ENGINE_DEATH: rc 1, /health down, 3 tasks"]), tb_recs(),
     GARGS, False, {"TB6": "FAIL"}),
    ("TB7 reasoning end != TB_PHRASE", tb_log(), tb_recs(), {"reasoning_config": {"reasoning_start_str": "<think>",
     "reasoning_end_str": "</think>"}}, False, {"TB7": "FAIL"}),
    ("TB7 no server args", tb_log(), tb_recs(), {}, False, {"TB7": "FAIL"}),
    # real-TB fixture rules (10-28, SATURDAY_BUILDS.md 3.4)
    ("TB5 PROBE SKIP (no id count) + TB records classified on streamed ids: PASS", tb_log(probe="SKIP"), tb_recs(),
     GARGS, False, {"TB1": "WARN", "TB5": "PASS"}),
    ("TB5 PROBE SKIP + no classified TB record", tb_log(probe="SKIP", forced=0, exact=0, guard=None),
     [{"key": "a_0", "tb": True, "mode": "aborted"}], GARGS, False, {"TB5": "FAIL"}),
    ("TB5 PROBE SKIP + a re-tokenized record", tb_log(probe="SKIP", forced=9, exact=9), tb_recs(retok=1), GARGS, False,
     {"TB5": "FAIL"}),
    ("TB5 PROBE SKIP + only requeued TB records", tb_log(probe="SKIP", forced=0, exact=0, guard=None),
     [{"key": "q_0", "tb": True, "mode": "forced", "requeued": True, "stage2": 9}], GARGS, False, {"TB5": "FAIL"}),
    ("TB6 'watchdog error (ignored)' line WARNs", tb_log(extra_lines=["watchdog error (ignored): KeyError('x')"]),
     tb_recs(), GARGS, False, {"TB6": "WARN"}),
    ("TB7 after the TB server's plain-restart fallback at start: INFO (TB3 FAILs)", tb_log(extra_lines=[
        "server with the inline commit did not come up; restarting as version 7. Log tail: x"]), tb_recs(),
     {"max_num_seqs": 24}, False, {"TB3": "FAIL", "TB7": "INFO"}),
    ("TB7 no reasoning_config, no fallback line: FAIL", tb_log(), tb_recs(), {"max_num_seqs": 24}, False, {"TB7": "FAIL"}),
]
for name, text, recs, args, ad, want in cases:
    v, _ = tbv(text, recs, args, allow_death=ad)
    ok = all(v.get(k, ("?",))[0] == s for k, s in want.items())
    C.check(f"TB defect: {name}", ok, {k: v.get(k) for k in want})

# allow_death (the R2 fault run): ENGINE_DEATH is INFO, guard off / an 'engine death' off-line are OK
ad_text = tb_log(gon=False, lost=2, restarts=1, extra_lines=[
    "ENGINE_DEATH: rc -9, /health down, 2 tasks, 3 in flight, +9.0 min",
    "inline commit OFF for every new request (engine death): version 7 two-stage commit",
    "ENGINE_RESTART ok in 95 s, inline commit OFF; requeued 3 (2 two-stage commits, 1 fresh)"])
v, _ = tbv(ad_text, tb_recs(), GARGS, allow_death=True)
C.check("TB fault run (allow_death): TB2 PASS (guard off OK), TB3 PASS (engine-death off-line OK), TB6 INFO on "
        "ENGINE_DEATH", v["TB2"][0] == "PASS" and v["TB3"][0] == "PASS" and v["TB6"][0] == "INFO",
        {k: v[k] for k in ("TB2", "TB3", "TB6")})

# ---- CLI end to end: a synthetic TB commit dir on top of V7C, read with --inline-commit --expect-route-order r1
TBRL = "route order r1: 167 routed outputs, 0 route() exceptions (v7 key kept); first ['0934a4d8_0']"
TBSUMMARY = ("inline commit: forced 8, exact 8, fallbacks 0, guard on; watchdog: 0 lost streams, 0 restarts")


def tb_commit(td, name, drop_tb=False, **log_kw):
    d = make(td, name, CLEAN, add_after("routing:", TBRL))
    # TB log lines after the routing line
    L = json.load(open(os.path.join(d, LOG), encoding="utf-8"))
    i = next(j for j, e in enumerate(L) if "routing:" in e["data"])
    pre = L[i]["data"].split("[qwen +")[0]
    tbl = [pre + "[qwen +0.2m] inline commit: ON\r\n",
           pre + "[qwen +7.9m] PROBE_TB OK: key faa9f03d_1, phrase expected at 511, first '</think>' at 511, 532 ids, "
           "finish length, 25s\r\n"]
    j = next(k for k, e in enumerate(L) if "final merge:" in e["data"])
    L = L[:j] + [dict(L[i], data=x) for x in tbl] + L[j:]
    k = next(idx for idx, e in enumerate(L) if "final merge:" in e["data"])
    L.insert(k + 1, dict(L[k], data=pre + "[qwen +23.5m] " + TBSUMMARY + "\r\n"))
    json.dump(L, open(os.path.join(d, LOG), "w", encoding="utf-8"))
    # records: every record gets tb; the 8 forced ones get tb_exact
    Rj = [json.loads(l) for l in open(os.path.join(d, "qwen_records.jsonl"))]
    for r in Rj:
        if not drop_tb:
            r["tb"] = True
        if r.get("mode") == "forced":
            r.update(tb_exact=True, tb_p0=17000)
    with open(os.path.join(d, "qwen_records.jsonl"), "w") as f:
        for r in Rj:
            f.write(json.dumps(r) + "\n")
    # server log: reasoning_config into the non-default args
    p = os.path.join(d, "vllm_server.log")
    s = open(p, "rb").read().decode("utf-8", "ignore")
    rc = "'reasoning_config': ReasoningConfig(reasoning_parser='', reasoning_start_str='<think>', reasoning_end_str='" \
        + TBP.replace("\n", "\\n") + "'), "
    s = s.replace("'max_num_seqs': 24,", rc + "'max_num_seqs': 24,", 1)
    open(p, "wb").write(s.encode("utf-8"))
    return d


with tempfile.TemporaryDirectory() as td:
    d = tb_commit(td, "tbgood")
    _, v, out = readout(d, ["--inline-commit", "--expect-route-order", "r1"])
    C.check("CLI --inline-commit on a good TB commit: TB0-TB7 present and PASS; G6 PASS (reasoning_config ignored); "
            "G7/R1 PASS; overall PASS", all(k in v for k in ("TB0", "TB1", "TB2", "TB3", "TB4", "TB5", "TB6", "TB7"))
            and all(v[k][0] == "PASS" for k in ("TB0", "TB1", "TB2", "TB3", "TB4", "TB5", "TB6", "TB7", "G6", "G7"))
            and fails(v) == [] and "=> PASS" in out, {k: v.get(k) for k in ("TB0", "TB2", "TB7", "G6", "G7")})
    # a real --inline-commit run that turned TB off mid-run (ON at start kept, so TB3 is reachable) must FAIL loudly
    d = tb_commit(td, "tboff")
    L = json.load(open(os.path.join(d, LOG), encoding="utf-8"))
    i = next(j for j, e in enumerate(L) if "PROBE_TB OK" in e["data"])
    pre = L[i]["data"].split("[qwen +")[0]
    L.insert(i + 1, dict(L[i], data=pre + "[qwen +9.0m] inline commit OFF for every new request (PROBE_TB FAIL): "
             "version 7 two-stage commit\r\n"))
    json.dump(L, open(os.path.join(d, LOG), "w", encoding="utf-8"))
    _, v, out = readout(d, ["--inline-commit"])
    C.check("CLI --inline-commit, TB turned off mid-run (ON at start kept): TB0 PASS, TB3 FAIL, overall FAIL",
            v["TB0"][0] == "PASS" and v["TB3"][0] == "FAIL" and "=> FAIL" in out, {k: v.get(k) for k in ("TB0", "TB3")})
    # a real --inline-commit run whose ON line is gone: tb_verdicts returns only TB0 FAIL
    d = tb_commit(td, "tbnoon")
    L = json.load(open(os.path.join(d, LOG), encoding="utf-8"))
    L = [e for e in L if "inline commit: ON" not in e["data"]]
    json.dump(L, open(os.path.join(d, LOG), "w", encoding="utf-8"))
    _, v, out = readout(d, ["--inline-commit"])
    C.check("CLI --inline-commit, no 'inline commit: ON' line: TB0 FAIL only, overall FAIL",
            v["TB0"][0] == "FAIL" and "TB3" not in v and "=> FAIL" in out, {k: v.get(k) for k in ("TB0",)})
    # without --inline-commit and with no TB line (version 7's own commit): no TB lines, still PASS
    _, v, out = readout(make(td, "tbnone", CLEAN, add_after("routing:", RL)))
    C.check("no --inline-commit, no TB line: no TB lines added, version-7 commit still PASS",
            not any(k.startswith("TB") for k in v) and "=> PASS" in out, [k for k in v if k.startswith("TB")])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
