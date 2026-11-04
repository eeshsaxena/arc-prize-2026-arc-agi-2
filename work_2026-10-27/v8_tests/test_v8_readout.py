"""v8_commit_readout.py on synthetic v8 commits built from the REAL version-7 commit output
(work_2026-10-23/v4b_v7_commit): the last 4 direct records become 4 code chains with the same tokens (so the final line
and the server-token check stay true), harness log lines are inserted. Healthy -> PASS (the v7 commit's own 1a WARN
stays); each injected defect -> the right FAIL / WARN. Run: python v8_tests/test_v8_readout.py
"""
import contextlib, copy, io, json, os, shutil, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402
import v8_commit_readout as RO  # noqa: E402

V7 = C.ROOT + "/work_2026-10-23/v4b_v7_commit"
LOG = "arc-agi2-hybrid-v4b.log"


def chain_rec(r, n_it=2):
    tok = r.get("stage1", 0) + r.get("stage2", 0)
    its = [{"iteration": 1, "cap_cfg": 2048, "cap": 2048, "cap_eff": 2048, "mode": "forced", "finish": "stop",
            "tokens": tok if n_it == 1 else tok - 1000, "has_code": True, "compiles": True, "sandbox": "ok", "score": 0.5,
            "verified": False, "feedback_level": 0, "kept": 0}]
    if n_it == 2:
        its.append({"iteration": 2, "cap_cfg": 2048, "cap": 2048, "cap_eff": 2048, "mode": "natural", "finish": "stop",
                    "tokens": 1000, "has_code": True, "compiles": True, "sandbox": "ok", "score": 0.7, "verified": False,
                    "feedback_level": 0, "kept": 1})
    return {"type": "chain", "task": r["key"].rsplit("_", 1)[0], "keys": [r["key"]], "votes": [0], "tokens": tok,
            "prompt_tokens": 20000, "requests": 2 * n_it, "iterations": n_it, "stop_reason": "max_iters", "verified": False,
            "best_score": 0.7, "errors": 0, "sandbox_crashes": 0, "seconds": 600.0, "iters": its, "candidates": []}


def make(td, name, edit=None, log_edit=None):
    d = os.path.join(td, name)
    shutil.copytree(V7, d)
    recs = [json.loads(l) for l in open(os.path.join(d, "qwen_records.jsonl"))]
    direct, chains = recs[:-4], [chain_rec(r) for r in recs[-4:]]
    if edit:
        direct, chains = edit(direct, chains)
    with open(os.path.join(d, "qwen_records.jsonl"), "w") as f:
        for r in direct + chains:
            f.write(json.dumps(r) + "\n")
    L = json.load(open(os.path.join(d, LOG), encoding="utf-8"))
    ins = {"routing:": ["harness R: 4 code tasks (4 routed outputs, expected >= 600 cells) + 20 direct outputs; caps "
                        "(2048, 2048, 8192), code 2048, budget 110000, 24 slots shared; renderer jinja (== HF "
                        "apply_chat_template: True), tokens tokenizer.json; arc_code_harness /kaggle/working/arc_code_harness.py",
                        "SANDBOX_CHECK OK: python /tmp/qenv/bin/python, numpy program True, loop killed True (2.1 s), 6 GB "
                        "allocation refused True, network: soft socket block only, prefix [], user None"]}
    ctoks = sum(c["tokens"] for c in chains)
    tail = ["harness final: %d chains (%d started), 8 iterations, 0 verified, 8 programs evaluated (sandbox {'ok': 8}), 0 "
            "lost iterations, 0 sandbox failures, 0 swept; %d chain tokens; stop {'max_iters': 4}; code outputs merged 2; "
            "direct 20 answers" % (len(chains), len(chains), ctoks)]
    out = []
    for e in L:
        out.append(e)
        for k, lines in ins.items():
            if k in e["data"] and "[qwen +" in e["data"]:
                for l in lines:
                    out.append(dict(e, data=e["data"].split("[qwen +")[0] + "[qwen +0.2m] " + l + "\r\n"))
        if "final merge:" in e["data"]:
            for l in tail:
                out.append(dict(e, data=e["data"].split("[qwen +")[0] + "[qwen +23.5m] " + l + "\r\n"))
    if log_edit:
        out = log_edit(out)
    json.dump(out, open(os.path.join(d, LOG), "w", encoding="utf-8"))
    return d


def run(d):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        V = RO.main([d])
    return {n.split(" ")[0]: (s, x) for s, n, x in V}, buf.getvalue()


def sub_log(old, new):
    return lambda L: [dict(e, data=e["data"].replace(old, new)) for e in L]


def nfails(v):
    return sorted(k for k, (s, _) in v.items() if s == "FAIL")


with tempfile.TemporaryDirectory() as td:
    v, out = run(make(td, "healthy"))
    C.check("healthy synthetic v8 commit: no FAIL; only the v7 commit's own 1a WARN", nfails(v) == [] and
            sorted(k for k, (s, _) in v.items() if s == "WARN") == ["1a"], out[-1500:])
    C.check("healthy: v7 criteria kept (1b eval, 2a-c server, 4 probe, 6a-d A1, 7a/7b, 8a-c storage)",
            all(v[k][0] == "PASS" for k in ("1b", "2a", "2b", "2c", "4", "6a", "6b", "6c", "7a", "7b", "8a", "8b", "8c")),
            {k: v[k][0] for k in ("1b", "2a", "4", "6a", "7b", "8b") if k in v})
    C.check("healthy: 3 (v8), H1-H12 present", all(k in v for k in ("3", "H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8", "H9",
                                                                    "H10", "H11", "H12", "H13")) and v["3"][0] == "PASS")
    v, _ = run(make(td, "sbfail", log_edit=sub_log("SANDBOX_CHECK OK: python /tmp/qenv/bin/python, numpy program True",
                                                   "SANDBOX_CHECK FAIL: python /tmp/qenv/bin/python, numpy program False")))
    C.check("SANDBOX_CHECK FAIL -> H2 FAIL", v["H2"][0] == "FAIL")
    v, _ = run(make(td, "mem", log_edit=sub_log("6 GB allocation refused True", "6 GB allocation refused False")))
    C.check("RLIMIT_AS not effective on Kaggle -> H2 FAIL", v["H2"][0] == "FAIL")
    v, _ = run(make(td, "off", log_edit=sub_log("[qwen +23.5m] done", "[qwen +23.5m] harness R off: sandbox self-check failed")))
    C.check("a 'harness R off' line -> H3 FAIL", v["H3"][0] == "FAIL")

    def crash(direct, chains):
        chains[0]["sandbox_crashes"] = 1
        return direct, chains
    v, _ = run(make(td, "crash", crash))
    C.check("a harness-side sandbox failure -> H6 FAIL", v["H6"][0] == "FAIL")

    def h400(direct, chains):
        chains[1]["iters"][1]["error"] = "http: RuntimeError('HTTP 400: maximum context length')"
        return direct, chains
    v, _ = run(make(td, "h400", h400))
    C.check("HTTP 400 on a chain request -> H8 FAIL (context clamp)", v["H8"][0] == "FAIL" and v["H8b"][0] == "WARN")

    def one_it(direct, chains):
        return direct, [chain_rec({"key": c["keys"][0], "stage1": c["tokens"]}, n_it=1) for c in chains]
    v, _ = run(make(td, "noit2", one_it))
    C.check("no iteration >= 2 -> H9 WARN only", v["H9"][0] == "WARN" and nfails(v) == [], nfails(v))

    def tokens(direct, chains):
        chains[0]["tokens"] += 5000
        return direct, chains
    v, _ = run(make(td, "tok", tokens))
    C.check("chain tokens not in the final line -> H12 FAIL", v["H12"][0] == "FAIL")

    def three(direct, chains):
        return direct, chains[:3]
    v, _ = run(make(td, "three", three, log_edit=sub_log("harness R: 4 code tasks (4 routed outputs",
                                                         "harness R: 3 code tasks (3 routed outputs")))
    C.check("only 3 chains -> 3 (v8), H1 and H4 FAIL", v["3"][0] == "FAIL" and v["H1"][0] == "FAIL" and v["H4"][0] == "FAIL")

    def nocode(direct, chains):
        for c in chains:
            for i in c["iters"]:
                i.update(has_code=False, sandbox=None, compiles=None)
        return direct, chains
    v, _ = run(make(td, "nocode", nocode))
    C.check("no program ever evaluated -> H5 FAIL, H5b WARN", v["H5"][0] == "FAIL" and v["H5b"][0] == "WARN")

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
