"""(g) v8-A --harness A end to end through the real qwen_phase.main() (--no-server) against the fake SSE server, on
real eval2 tasks, the real Qwen3.8 tokenizer + chat template and the real arc_code_harness sandbox + REPL (python -I).

--max-model-len is set just above the largest code task's first prompt + A_COMPACT_ROOM + 7000, so a session that
writes ~3500-token turns must compact after two turns (EXP-2 lost 8 of its first 19 tasks to the window).
Scripted sessions (--a-turns 6):
  981571dc  turn 1 python, turn 2 submit the REAL numpy program -> verified, session ends
  13e47133  turn 1 no tool call (nudge), turn 2 python, turn 3 submit identity (REJECTED), turn 4 HTTP 400 -> the
            loop ends (no burnt turns) -> forced final submit (thinking off) of the right program -> verified (A-final)
  3a25b0d8  turn 1 runs out of tokens while thinking -> force_act python; then ~3500-token python turns -> compaction
            (earlier reasoning dropped, no request over the window), turn 4 a train-perfect program that crashes on the
            test input (unverified), turns run out -> final submit of the same -> NVARC's attempts stay
  20a9e565  endless loop (sandbox timeout), syntax error, REPL ZeroDivision; turns run out -> final ZeroDivision
            program -> unverified, NVARC's attempts stay
Direct outputs (v7 path, same server): 136b0064_0 natural right, 28a6681f_0 length -> forced commit right.
Checks: SANDBOX_CHECK with repl True; plan line; per-session stop reasons and logs in the chain records (mode A);
transcripts only grow between turns except at a compaction; no final prompt opened inside an assistant turn; shared
concurrency never exceeded; merge = arc_code_harness.merge_attempts; v7 rule for direct answers.
Plus: a prefix-caching server that does not come up -> restart without it, v7 direct path for everything.
Run: python v8_tests/test_v8a_e2e.py
"""
import json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ARC_SANDBOX_TOTAL_S"] = "4"
import v8_common as C  # noqa: E402

qp8 = C.load(C.QP_V8, "qp8_a")
import arc_code_harness as H  # noqa: E402

ch_all, sol_all, nv_all, rf = C.eval2()
CODE = ["981571dc", "13e47133", "3a25b0d8", "20a9e565"]
DIRECT = ["136b0064", "28a6681f"]
TASKS = {t: ch_all[t] for t in CODE + DIRECT}
SOL = {t: sol_all[t] for t in TASKS}
NV = {t: nv_all[t] for t in TASKS}
KEYS = [f"{t}_{i}" for t in TASKS for i in range(len(TASKS[t]["test"]))]

TK = H.Tokens(os.path.join(C.TOKDIR, "tokenizer.json"))
_render = H.make_renderer(os.path.join(C.TOKDIR, "chat_template.jinja"))
P0 = {t: TK.count(_render([{"role": "system", "content": H.A_SYSTEM},
                           {"role": "user", "content": H.A_USER.format(problem=H.problem_text(TASKS[t]))}],
                          tools=H.A_TOOLS, preserve_thinking=True)) for t in CODE}
MML = max(P0.values()) + H.A_COMPACT_ROOM + H.CTX_SLACK + 7000
srv = C.FakeServer(TASKS, max_model_len=MML)

PROG_REAL = C.real_program_981571dc()
IDENT = "def transform(grid):\n    return [row[:] for row in grid]\n"
LOOP = "def transform(grid):\n    while True:\n        pass\n"
SYNTAX = "def transform(grid)\n    return grid\n"
ZERO = "def transform(grid):\n    return [[1 // 0]]\n"
BIG = "I keep checking every row and column of the grids. " * 300   # ~3500 tokens of reasoning


def crash_on_test(task, sol):
    base = C.lookup_program(task, sol)
    tests = [json.dumps(p["input"]) for p in task["test"]]
    return base.replace("def transform(grid):\n", "def transform(grid):\n    if json.dumps(grid) in %r:\n"
                        "        raise ValueError('test input not handled')\n" % (tests,))


def call(fn, code, thought="Let me check.", think=True):
    tc = "<tool_call>\n<function=%s>\n<parameter=code>\n%s\n</parameter>\n</function>\n</tool_call>" % (
        fn, code.rstrip("\n"))
    return (thought + "\n</think>\n\n" + tc) if think else tc


CRASH = crash_on_test(TASKS["3a25b0d8"], SOL["3a25b0d8"])
RIGHT_13 = C.lookup_program(TASKS["13e47133"], SOL["13e47133"])
SESS = {
    "981571dc": {"turn": [call("python", "print(len(train), len(test))"), call("submit_transform", PROG_REAL)]},
    "13e47133": {"turn": ["I think I see it.\n</think>\n\nThe answer is a recolouring.",
                          call("python", "print(train[0]['input'][0])"), call("submit_transform", IDENT),
                          {"status": 400}],
                 "final": [call("submit_transform", RIGHT_13, think=False)]},
    "3a25b0d8": {"turn": [{"length": True}, call("python", "print(1)", BIG), call("python", "print(2)", BIG),
                          call("submit_transform", CRASH, BIG)] + [call("python", "print(3)", BIG)] * 4,
                 "force": [call("python", "print(len(train))", think=False)],
                 "final": [call("submit_transform", CRASH, think=False)]},
    "20a9e565": {"turn": [call("submit_transform", LOOP), call("submit_transform", SYNTAX),
                          call("python", "x = 1 // 0")] + [call("python", "print(0)")] * 5,
                 "final": [call("submit_transform", ZERO, think=False)]},
}
DIRECT_SCRIPT = {
    "136b0064_0": {"think": "Rule found.\n</think>\n\n" + json.dumps(SOL["136b0064"][0])},
    "28a6681f_0": {"length": True, "commit": json.dumps(SOL["28a6681f"][0])},
}
FINAL_TAIL = "<think>\n\n</think>\n\n"
_classify = srv.classify


def classify(prompt):
    if H.A_SYSTEM[:120] in prompt:
        tid = next((t for t in CODE if H.problem_text(TASKS[t]) in prompt), "?")
        if prompt.endswith("I need to act now.\n</think>\n\n"):
            return "agent", tid, "force"
        if prompt.endswith(FINAL_TAIL) and H.A_FINAL in prompt[prompt.rfind("<|im_start|>user"):]:
            return "agent", tid, "final"
        return "agent", tid, "turn"
    return _classify(prompt)


def script(server, ent):
    if ent["kind"] == "agent":
        seq = SESS.get(ent["id"], {}).get(ent["stage"])
        if not seq:
            return {"text": call("python", "print('idle')"), "finish": "stop", "delay": 0.05}
        x = seq[min(ent["n"], len(seq) - 1)]
        item = dict(x) if isinstance(x, dict) else {"text": x, "finish": "stop"}
        item.setdefault("delay", 0.1)
        return item
    if ent["kind"] == "direct":
        d = DIRECT_SCRIPT.get(ent["id"], {})
        if ent["stage"] == "commit":
            return {"text": d.get("commit", "[[5]]"), "finish": "stop", "delay": 0.1}
        if d.get("length"):
            return {"length": True, "delay": 0.1}
        return {"text": d.get("think", "x\n</think>\n\n[[2]]"), "finish": "stop", "delay": 0.1}
    return None


srv.classify, srv.script = classify, script


def setup(td, tag):
    d = os.path.join(td, tag)
    os.makedirs(d)
    json.dump(TASKS, open(os.path.join(d, "tasks.json"), "w"))
    json.dump(NV, open(os.path.join(d, "submission.json"), "w"))
    C.write_dumps(os.path.join(d, "dumps"), KEYS, nv_all, rf)
    return d


def argv(d, extra, server=False):
    return (["--end-time", time.time() + 3 * 3600, "--submission", os.path.join(d, "submission.json"),
             "--tasks", os.path.join(d, "tasks.json"), "--dumps", os.path.join(d, "dumps"), "--model-dir", C.TOKDIR,
             "--url", srv.url, "--records", os.path.join(d, "rec.jsonl"),
             "--server-log", os.path.join(d, "server.log"), "--min-start", "0", "--concurrency", "3",
             "--think-cap", "1500", "--max-model-len", MML] + ([] if server else ["--no-server"]) + extra)


def recs_of(d):
    p = os.path.join(d, "rec.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


print(f"first prompts {P0}, --max-model-len {MML}, compaction room {H.A_COMPACT_ROOM}")
with tempfile.TemporaryDirectory() as td:
    d = setup(td, "A")
    srv.reset()
    t0 = time.time()
    out = C.run_main(qp8, argv(d, ["--harness", "A", "--a-turns", "6"]))
    el = time.time() - t0
    print("\n".join("   | " + l for l in out.splitlines()[-30:]))
    R = recs_of(d)
    sess = {r["task"]: r for r in R if r.get("type") == "chain"}
    direct = {r["key"]: r for r in R if r.get("type") != "chain"}
    sub = json.load(open(os.path.join(d, "submission.json")))
    C.check(f"run finished in {el:.0f} s without a phase failure",
            "FAILED" not in out and "harness phase error" not in out and "session error" not in out,
            [l for l in out.splitlines() if "FAILED" in l or "error" in l][:5])
    C.check("SANDBOX_CHECK OK with the REPL", "SANDBOX_CHECK OK" in out and "repl True" in out,
            [l for l in out.splitlines() if "SANDBOX" in l])
    C.check("plan line: 4 code tasks as Mode A sessions + 2 direct outputs",
            "harness A: 4 code tasks" in out and "2 direct outputs" in out and "turns 6" in out,
            [l for l in out.splitlines() if "harness A:" in l])
    C.check("4 session records (mode A) + 2 direct records", set(sess) == set(CODE) and
            all(r.get("mode") == "A" for r in sess.values()) and set(direct) == {"136b0064_0", "28a6681f_0"},
            (sorted(sess), sorted(direct)))
    stops = {t: r["stop_reason"] for t, r in sess.items()}
    C.check("stop reasons", stops == {"981571dc": "verified", "13e47133": "verified", "3a25b0d8": "unverified",
                                      "20a9e565": "unverified"}, stops)
    L13 = sess["13e47133"]["log"]
    C.check("13e47133: nudge, rejected submit, HTTP 400 ends the loop, verified by the final submit",
            any("no tool call" in x for x in L13) and any("verified False" in x for x in L13)
            and any("request failed" in x for x in L13) and sess["13e47133"]["verified"]
            and [c.get("source") for c in sess["13e47133"]["candidates"]][-1] == "A-final"
            and srv.calls.get(("agent", "13e47133", "turn")) == 4, (L13, sess["13e47133"]["candidates"][-1:]))
    L3a = sess["3a25b0d8"]["log"]
    n_comp = sum("compacted" in x for x in L3a)
    C.check("3a25b0d8: forced action after a length turn, >= 1 compaction, no request over the window",
            srv.calls.get(("agent", "3a25b0d8", "force")) == 1 and n_comp >= 1
            and all(e["status"] != 400 for e in srv.log if e["id"] == "3a25b0d8"), L3a)
    # transcripts only grow (prefix caching) except where a compaction rewrote them
    bad = {}
    for t in CODE:
        ps = [e["prompt"] for e in srv.log if e["kind"] == "agent" and e["id"] == t and e["stage"] == "turn"
              and e["status"] == 200]
        bad[t] = sum(not b.startswith(a) for a, b in zip(ps, ps[1:]))
    comps = {t: sum("compacted" in x for x in sess[t]["log"]) for t in CODE}
    C.check("turn prompts extend the previous one, except at each compaction", bad == comps, (bad, comps))
    fin = [e["prompt"] for e in srv.log if e["kind"] == "agent" and e["stage"] == "final"]
    C.check("final submits: 3, none opened inside an unanswered assistant turn",
            len(fin) == 3 and not any("<think>\n<|im_start|>user" in p for p in fin), len(fin))
    over = [e for e in srv.log if e["prompt_tokens"] + e["max_tokens"] > MML]
    C.check("only the scripted 400 is refused; no request over the window",
            not over and [e["id"] for e in srv.log if e["status"] == 400] == ["13e47133"],
            [(e["id"], e["stage"], e["prompt_tokens"], e["max_tokens"]) for e in over][:5])
    C.check("shared concurrency (3) never exceeded", srv.max_inflight <= 3, srv.max_inflight)
    C.check("981571dc_0 merged: the real program's grid", SOL["981571dc"][0] in (sub["981571dc"][0]["attempt_1"],
                                                                               sub["981571dc"][0]["attempt_2"]))
    C.check("13e47133 both outputs merged", all(SOL["13e47133"][i] in (sub["13e47133"][i]["attempt_1"],
                                                                      sub["13e47133"][i]["attempt_2"])
                                                for i in range(len(SOL["13e47133"]))))
    C.check("20a9e565 / 3a25b0d8: NVARC's attempts stay", sub["20a9e565"] == NV["20a9e565"] and
            sub["3a25b0d8"] == NV["3a25b0d8"])
    C.check("direct outputs (v7 rule): 136b0064_0 (2 votes) attempt_2 = Qwen's right grid, attempt_1 = NVARC's; "
            "28a6681f_0 forced commit right in a slot",
            sub["136b0064"][0]["attempt_2"] == SOL["136b0064"][0]
            and sub["136b0064"][0]["attempt_1"] == NV["136b0064"][0]["attempt_1"]
            and SOL["28a6681f"][0] in (sub["28a6681f"][0]["attempt_1"], sub["28a6681f"][0]["attempt_2"]),
            (sub["136b0064"][0], sub["28a6681f"][0]))

    # the prefix-caching server does not come up -> plain restart, v7 direct path for every routed output
    d2 = setup(td, "fallback")
    srv.reset()
    st = {"starts": []}
    import urllib.request
    real_urlopen, real_run, real_start, real_stop = (urllib.request.urlopen, subprocess.run, qp8.start_server,
                                                     qp8.stop_server)

    def fake_start(args):
        st["pc"] = bool(getattr(args, "prefix_cache", False))
        st["starts"].append(st["pc"])
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%d)" % (0 if st["pc"] else 120)])

    def fake_urlopen(url, *a, **k):
        if st.get("pc"):
            raise OSError("not up")
        return real_urlopen(url, *a, **k)

    def fake_run(cmd, *a, **k):
        if cmd and cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="0\n0\n", stderr="")
        return real_run(cmd, *a, **k)

    def fake_stop(proc):
        if proc is not None and proc.poll() is None:
            proc.kill()
    qp8.start_server, qp8.stop_server = fake_start, fake_stop
    urllib.request.urlopen, subprocess.run = fake_urlopen, fake_run
    try:
        o2 = C.run_main(qp8, argv(d2, ["--harness", "A", "--a-turns", "6"], server=True))
    finally:
        qp8.start_server, qp8.stop_server = real_start, real_stop
        urllib.request.urlopen, subprocess.run = real_urlopen, real_run
    kinds = sorted({e["kind"] for e in srv.log})
    C.check("prefix-caching server down -> restarted without it, v7 path only",
            st["starts"] == [True, False] and "server with prefix caching did not come up" in o2
            and "server up" in o2 and kinds == ["direct"] and "FAILED" not in o2,
            (st["starts"], kinds, [l for l in o2.splitlines() if "server" in l][:6]))

print("FAILS:", len(C.FAILS))
sys.exit(1 if C.FAILS else 0)
