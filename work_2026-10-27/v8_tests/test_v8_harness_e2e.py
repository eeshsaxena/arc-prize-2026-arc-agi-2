"""(b) v8 --harness R end to end through the real qwen_phase.main() (--no-server) against a fake OpenAI-compatible
SSE server, on 8 real eval2 tasks (rehearsal ev2_ch / ev2_sol / nvarc_submission, NVARC dumps rebuilt from the
route_feats votes), the real Qwen3.8 tokenizer + chat template, the real arc_code_harness sandbox (python -I).

Code-routed tasks (expected output >= 600 cells, NVARC votes < 3) and their scripted chains:
  981571dc (blank)          it1 the REAL numpy transform (from mock_vllm_server.PROG) -> verified, stop
  13e47133 (_0 v1, _1 v0)   it1 no code block (grid answer); it2 identity (wrong); it3 HTTP 400; it4 correct
                            (lookup table) -> verified at it4, both outputs merged
  3a25b0d8 (_1 v2, NVARC a1 right; _0 v3 not routed)
                            it1 hits the length cap -> forced commit -> train-perfect program that crashes on the
                            test input (unverified); it2 HTTP 500; it3 HTTP 500 -> 2 lost iterations, chain stops;
                            NVARC's attempts stay
  20a9e565 (_1 v1; _0 v3 not routed)
                            it1 endless loop (sandbox timeout); it2 wrong shape; it3 syntax error; it4 ZeroDivision
                            -> max_iters, NVARC's attempts stay
  800d221b (v2, NVARC a2 right)
                            it1 train-perfect program with a WRONG test output -> verified; the plan's rule
                            (merge_attempts at votes 2) puts it in a slot: documented, not hidden
Direct outputs (v7 path, same server): 136b0064_0 natural right, 28a6681f_0 length -> forced commit right,
3dc255db_0 natural wrong.
Checks: shared concurrency (3 slots) never exceeded and fully used; iteration-major admission; no request over the
context window; per-chain stop reasons, sandbox kinds, error counts; merge = arc_code_harness.merge_attempts with
NVARC's attempts; v7 rule for direct answers; records (v7 schema for direct, type "chain" for chains); log lines
(SANDBOX_CHECK, harness R plan, final merge line parseable by v6_commit_readout); a harness import failure and a
failed sandbox self-check fall back to the v7 path (requests then byte-identical to the v7 snapshot); a phase
exception falls back to the v7 direct path. Run: python v8_tests/test_v8_harness_e2e.py
"""
import itertools, json, os, re, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ARC_SANDBOX_TOTAL_S"] = "4"
import v8_common as C  # noqa: E402

qp8 = C.load(C.QP_V8, "qp8_r")
qp7 = C.load(C.QP_V7, "qp7_r")
import arc_code_harness as H  # noqa: E402  (the same module object qwen_phase imports)

ch_all, sol_all, nv_all, rf = C.eval2()
CODE = ["981571dc", "13e47133", "3a25b0d8", "20a9e565", "800d221b"]
DIRECT = ["136b0064", "28a6681f", "3dc255db"]
TASKS = {t: ch_all[t] for t in CODE + DIRECT}
SOL = {t: sol_all[t] for t in TASKS}
NV = {t: nv_all[t] for t in TASKS}
KEYS = [f"{t}_{i}" for t in TASKS for i in range(len(TASKS[t]["test"]))]
srv = C.FakeServer(TASKS)

PROG_REAL = C.real_program_981571dc()
IDENT = "def transform(grid):\n    return [row[:] for row in grid]\n"
LOOP = "def transform(grid):\n    while True:\n        pass\n"
SHAPE = "def transform(grid):\n    return [[0]]\n"
SYNTAX = "def transform(grid)\n    return grid\n"
ZERO = "def transform(grid):\n    return [[1 // 0]]\n"


def crash_on_test(task, sol):
    base = C.lookup_program(task, sol)
    tests = [json.dumps(p["input"]) for p in task["test"]]
    return base.replace("def transform(grid):\n", "def transform(grid):\n    if json.dumps(grid) in %r:\n"
                        "        raise ValueError('test input not handled')\n" % (tests,))


CHAIN = {
    "981571dc": {"think": [C.fence(PROG_REAL, "Fill the holes by symmetry.")]},
    "13e47133": {"think": ["The answer grid:\n</think>\n\n[[1, 2], [3, 4]]", C.fence(IDENT), {"status": 400},
                           C.fence(C.lookup_program(TASKS["13e47133"], SOL["13e47133"]))]},
    "3a25b0d8": {"think": [{"length": True}, {"status": 500}, {"status": 500}],
                 "force": [crash_on_test(TASKS["3a25b0d8"], SOL["3a25b0d8"]) + "```"]},
    "20a9e565": {"think": [C.fence(LOOP), C.fence(SHAPE), C.fence(SYNTAX), C.fence(ZERO)]},
    "800d221b": {"think": [C.fence(C.lookup_program(TASKS["800d221b"], SOL["800d221b"], wrong_test=True))]},
}
DIRECT_SCRIPT = {
    "136b0064_0": {"think": "Rule found.\n</think>\n\n" + json.dumps(SOL["136b0064"][0])},
    "28a6681f_0": {"length": True, "commit": json.dumps(SOL["28a6681f"][0])},
    "3dc255db_0": {"think": "Guess.\n</think>\n\n[[1, 1], [1, 1]]"},
}


def script(server, ent):
    if ent["kind"] == "chain":
        seq = CHAIN.get(ent["id"], {}).get(ent["stage"])
        if not seq:
            return None
        x = seq[min(ent["n"], len(seq) - 1)]
        item = dict(x) if isinstance(x, dict) else {"text": x, "finish": "stop"}
        item.setdefault("delay", 0.15)
        return item
    if ent["kind"] == "direct":
        d = DIRECT_SCRIPT.get(ent["id"], {})
        if ent["stage"] == "commit":
            return {"text": d.get("commit", "[[5]]"), "finish": "stop", "delay": 0.15}
        if d.get("length"):
            return {"length": True, "delay": 0.15}
        return {"text": d.get("think", "x\n</think>\n\n[[2]]"), "finish": "stop", "delay": 0.15}
    return None


srv.script = script
ADM = []
JOBS = {"cur": 0, "max": 0}
_cnt = itertools.count()
_orig_step, _orig_solve = qp8.Harness.step, qp8.Runner.solve


async def _counted(coro):
    """Jobs (chain iterations + direct outputs) running at once = slots of the shared --concurrency budget."""
    JOBS["cur"] += 1
    JOBS["max"] = max(JOBS["max"], JOBS["cur"])
    try:
        return await coro
    finally:
        JOBS["cur"] -= 1


def _step(self, ch):
    ADM.append((next(_cnt), "chain", ch.tid, ch.it + 1))
    return _counted(_orig_step(self, ch))


def _solve(self, key, n):
    ADM.append((next(_cnt), "direct", key, 1))
    return _counted(_orig_solve(self, key, n))


qp8.Harness.step, qp8.Runner.solve = _step, _solve


def setup(td, tag):
    d = os.path.join(td, tag)
    os.makedirs(d)
    json.dump(TASKS, open(os.path.join(d, "tasks.json"), "w"))
    json.dump(NV, open(os.path.join(d, "submission.json"), "w"))
    C.write_dumps(os.path.join(d, "dumps"), KEYS, nv_all, rf)
    return d


def argv(d, extra):
    return ["--end-time", time.time() + 3 * 3600, "--submission", os.path.join(d, "submission.json"),
            "--tasks", os.path.join(d, "tasks.json"), "--dumps", os.path.join(d, "dumps"), "--model-dir", C.TOKDIR,
            "--no-server", "--url", srv.url, "--records", os.path.join(d, "rec.jsonl"),
            "--server-log", os.path.join(d, "server.log"), "--min-start", "0", "--concurrency", "3",
            "--think-cap", "1500"] + extra


def recs_of(d, name="rec.jsonl"):
    p = os.path.join(d, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


with tempfile.TemporaryDirectory() as td:
    d = setup(td, "R")
    srv.reset()
    ADM.clear()
    JOBS.update(cur=0, max=0)
    t0 = time.time()
    out = C.run_main(qp8, argv(d, ["--harness", "R", "--code-caps", "3000,2048,2048,2048"]))
    el = time.time() - t0
    print("\n".join("   | " + l for l in out.splitlines()[-40:]))
    R = recs_of(d)
    direct = {r["key"]: r for r in R if r.get("type") != "chain"}
    chains = {r["task"]: r for r in R if r.get("type") == "chain"}
    sub = json.load(open(os.path.join(d, "submission.json")))
    L = list(srv.log)
    C.check(f"run finished in {el:.0f} s without a phase failure", "FAILED" not in out and "harness phase error" not in out
            and "falling back" not in out)
    C.check("SANDBOX_CHECK OK logged", re.search(r"SANDBOX_CHECK OK", out) is not None,
            [l for l in out.splitlines() if "SANDBOX_CHECK" in l])
    C.check("plan line: 5 code tasks (6 routed outputs) + 3 direct outputs",
            "harness R: 5 code tasks (6 routed outputs, expected >= 600 cells) + 3 direct outputs" in out,
            [l for l in out.splitlines() if "harness R:" in l])
    C.check("renderer is the jinja one and equals HF apply_chat_template", "renderer jinja (== HF apply_chat_template: True)" in out)
    C.check("records: 3 direct + 5 chain", sorted(direct) == sorted(f"{t}_0" for t in DIRECT) and sorted(chains) == sorted(CODE),
            (sorted(direct), sorted(chains)))
    v7keys = {"key", "votes", "prompt_tokens", "cap", "stage1", "finish", "mode", "parsed", "seconds"}
    C.check("direct records keep the v7 schema", all(set(r) - {"stage2"} == v7keys for r in direct.values()),
            [sorted(r) for r in direct.values()])
    # ---- concurrency and scheduling
    C.check("shared concurrency: 3 job slots (chains + direct) used at once and never more; server saw <= 3 streams",
            JOBS["max"] == 3 and 1 <= srv.max_inflight <= 3, (JOBS, srv.max_inflight))
    it1 = [a for a in ADM if a[3] == 1]
    later = [a for a in ADM if a[3] > 1]
    C.check("iteration-major: all 8 iteration-1 jobs admitted before any iteration-2+ chain step",
            len(it1) == 8 and later and max(a[0] for a in it1) < min(a[0] for a in later), ADM)
    C.check("no request exceeded the context window (no HTTP 400 except the scripted one)",
            [e["status"] for e in L if e["status"] == 400] == [400] and all(e["prompt_tokens"] + e["max_tokens"] <= 81920 for e in L))
    # ---- per chain
    c = chains["981571dc"]
    C.check("981571dc: real transform verified at iteration 1", c["stop_reason"] == "verified" and c["iterations"] == 1
            and c["verified"] and c["iters"][0]["sandbox"] == "ok" and c["iters"][0]["mode"] == "natural", c["iters"])
    c = chains["13e47133"]
    its = c["iters"]
    C.check("13e47133: no code -> wrong -> HTTP 400 -> verified at iteration 4",
            c["stop_reason"] == "verified" and c["iterations"] == 4 and its[0]["has_code"] is False
            and its[1].get("verified") is False and "HTTP 400" in its[2].get("error", "") and its[3].get("verified") is True
            and c["errors"] == 1, [(i.get("has_code"), i.get("score"), i.get("error", "")[:40]) for i in its])
    C.check("13e47133: iteration 3 prompt carried the iteration-2 feedback (feedback level 0, 1 program kept)",
            its[2].get("kept") == 1 and its[3].get("kept") == 1, [(i.get("kept"), i.get("feedback_level")) for i in its])
    c = chains["3a25b0d8"]
    its = c["iters"]
    C.check("3a25b0d8: length -> forced commit -> unverified (fails on test); 2 x HTTP 500 -> stop 'errors'",
            c["stop_reason"] == "errors" and its[0]["mode"] == "forced" and its[0].get("score") == 1.0
            and its[0].get("verified") is False and c["errors"] == 2 and len(its) == 3, its)
    c = chains["20a9e565"]
    C.check("20a9e565: sandbox kinds timeout / ok / load_error / ok, stop max_iters, no lost iteration",
            [i.get("sandbox") for i in c["iters"]] == ["timeout", "ok", "load_error", "ok"] and c["stop_reason"] == "max_iters"
            and c["errors"] == 0 and c["best_score"] == 0.0, [(i.get("sandbox"), i.get("score")) for i in c["iters"]])
    c = chains["800d221b"]
    C.check("800d221b: verified (wrong on test) at iteration 1", c["verified"] and c["stop_reason"] == "verified")
    C.check("chain records carry tokens / prompt tokens / requests / candidates with code",
            all(r["tokens"] > 0 and r["prompt_tokens"] > 0 and r["requests"] >= 1 for r in chains.values())
            and all(cd.get("code") for r in chains.values() for cd in r["candidates"]))
    # ---- merge
    def att(t, i):
        return [sub[t][i]["attempt_1"], sub[t][i]["attempt_2"]]
    C.check("981571dc_0 (blank): verified grid in attempt_1, right", sub["981571dc"][0]["attempt_1"] == SOL["981571dc"][0],)
    C.check("13e47133_0/_1: both outputs right after the iteration-4 program",
            all(SOL["13e47133"][i] in att("13e47133", i) for i in range(2)))
    C.check("13e47133_0 (1 vote): NVARC attempt_1 kept next to the program",
            NV["13e47133"][0]["attempt_1"] in att("13e47133", 0))
    C.check("3a25b0d8_1 (2 votes, NVARC right): attempts unchanged; _0 (3 votes, not routed) unchanged",
            sub["3a25b0d8"] == NV["3a25b0d8"])
    C.check("20a9e565: NVARC's attempts unchanged on both outputs", sub["20a9e565"] == NV["20a9e565"])
    exp = H.merge_attempts([NV["800d221b"][0]["attempt_1"], NV["800d221b"][0]["attempt_2"]], 2,
                           H.code_ranked([H.TaskOutcome("x", candidates=[H.cand_from_record(cd) for cd in
                                                                         chains["800d221b"]["candidates"]])], 0), None)
    C.check("800d221b_0: attempts == arc_code_harness.merge_attempts (plan 1.8 rule; the verified-but-wrong program "
            "displaces NVARC's right attempt_2 at 2 votes)", att("800d221b", 0) == exp and SOL["800d221b"][0] not in exp
            and NV["800d221b"][0]["attempt_1"] in exp)
    C.check("136b0064_0 direct natural (2 votes): attempt_2 = Qwen's right grid, attempt_1 = NVARC's",
            sub["136b0064"][0]["attempt_2"] == SOL["136b0064"][0] and sub["136b0064"][0]["attempt_1"] == NV["136b0064"][0]["attempt_1"])
    C.check("28a6681f_0 direct forced (2 votes, A3 needs >= 3): attempt_2 = the forced grid",
            sub["28a6681f"][0]["attempt_2"] == SOL["28a6681f"][0] and direct["28a6681f_0"]["mode"] == "forced")
    C.check("only routed outputs changed", all(sub[t][i] == NV[t][i] for t in TASKS for i in range(len(TASKS[t]["test"]))
                                               if f"{t}_{i}" not in {k for r in chains.values() for k in r["keys"]} | set(direct)))
    score = lambda s: sum(g in (s[t][i]["attempt_1"], s[t][i]["attempt_2"]) for t in TASKS for i, g in enumerate(SOL[t]))  # noqa
    C.check("submission score: NVARC -> hybrid improves (+4: 981571dc, 13e47133 x2, 28a6681f... 800d221b loses 1)",
            score(sub) > score(NV), f"{score(NV)} -> {score(sub)}")
    # ---- log lines
    m = re.search(r"final merge: (\d+) Qwen answers, (\d+) attempts changed, (\d+) records, admitted (\d+)/(\d+)"
                  r"(?:, aborted (\d+))?; (\d+) completion tokens in ([\d.]+) min = (\d+) tok/s", out)
    C.check("final merge line in the v6_commit_readout format, records 8, admitted 8/8",
            m is not None and m.group(3) == "8" and m.group(4) == "8" and m.group(5) == "8", m.group(0) if m else out[-500:])
    gen_server = sum(C.ntok(e["sent"]) for e in L if e["status"] == 200)
    C.check("final line's completion tokens == tokens the server sent (readout 7b relies on it)",
            m is not None and int(m.group(7)) == gen_server, f"{m.group(7) if m else '?'} vs server {gen_server}")
    C.check("harness final line", re.search(r"harness final: 5 chains \(5 started\), 13 iterations, 3 verified", out) is not None,
            [l for l in out.splitlines() if "harness final" in l])
    C.check("per-iteration [chain] lines", out.count("[chain] ") == 13, out.count("[chain] "))

    # ---- fallbacks
    # 1) the harness module cannot be imported -> v7 path; requests byte-identical to the v7 snapshot
    d1, d2 = setup(td, "noimport"), setup(td, "v7")
    saved = sys.modules.get("arc_code_harness")
    sys.modules["arc_code_harness"] = None
    try:
        srv.reset()
        o1 = C.run_main(qp8, argv(d1, ["--harness", "R"]))
    finally:
        sys.modules["arc_code_harness"] = saved
    L1 = list(srv.log)
    srv.reset()
    C.run_main(qp7, argv(d2, []))
    L2 = list(srv.log)
    body = lambda L: sorted((e["id"], e["stage"], json.dumps(e["body"], sort_keys=True)) for e in L)  # noqa: E731
    C.check("harness import failure -> 'harness R unavailable', v7 path, requests == v7 snapshot's",
            "harness R unavailable" in o1 and body(L1) == body(L2) and json.load(open(d1 + "/submission.json")) ==
            json.load(open(d2 + "/submission.json")), [l for l in o1.splitlines() if "harness" in l])
    # 2) sandbox self-check fails (no interpreter) -> v7 path
    d3 = setup(td, "nosandbox")
    old_py, old_info = H.SANDBOX_PYTHON, H._SB_INFO
    H.SANDBOX_PYTHON, H._SB_INFO = os.path.join(td, "no_such_python.exe"), None
    try:
        srv.reset()
        o3 = C.run_main(qp8, argv(d3, ["--harness", "R"]))
    finally:
        H.SANDBOX_PYTHON, H._SB_INFO = old_py, old_info
    C.check("sandbox self-check failure -> 'SANDBOX_CHECK FAIL', harness off, only v7 requests",
            "SANDBOX_CHECK FAIL" in o3 and "harness R off: sandbox self-check failed" in o3
            and all(e["kind"] == "direct" for e in srv.log) and len(recs_of(d3)) == len(KEYS) - 2,
            [l for l in o3.splitlines() if "SANDBOX" in l or "harness" in l])
    # 3) the phase itself raises -> records kept, v7 direct path for what nothing answered
    d4 = setup(td, "phasefail")
    orig_push = qp8.Harness.push
    qp8.Harness.push = lambda self, *a: (_ for _ in ()).throw(RuntimeError("injected scheduler bug"))
    try:
        srv.reset()
        o4 = C.run_main(qp8, argv(d4, ["--harness", "R"]))
    finally:
        qp8.Harness.push = orig_push
    s4 = json.load(open(d4 + "/submission.json"))
    C.check("phase exception -> 'harness phase FAILED, falling back', v7 path answers the routed outputs",
            "harness phase FAILED, falling back to the v7 direct path" in o4 and "final merge:" in o4
            and all(e["kind"] == "direct" for e in srv.log) and len(recs_of(d4, "rec_fallback.jsonl")) == len(KEYS) - 2
            and s4["136b0064"][0]["attempt_2"] == SOL["136b0064"][0], [l for l in o4.splitlines() if "harness" in l][:4])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
