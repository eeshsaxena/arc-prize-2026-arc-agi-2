"""(c) v8 --harness R deadline sweep (critic D6) through the real qwen_phase.main() and a fake SSE server, with chain
iterations caught in every state at sweep_at (absolute times are known to the server script):
  981571dc  still thinking (fixed text, then the stream hangs)      -> force-committed into code (FORCE_COMMIT_CODE),
                                                                       the server writes the real transform -> verified
  13e47133  stage 2 (forced commit) cut half-way through the program -> continued from the partial code -> verified
  800d221b  answer started (</think> + an open ```python block) cut  -> continued -> verified
  3a25b0d8  program arrives 3 s before the sweep and sleeps 2 s per input in the sandbox -> the sweep waits for the
            running evaluation (it is shielded from the cancel) -> verified
  20a9e565  iteration 1 ends 25 s before the sweep; iteration 2 is admitted but its time-aware cap is below 2048
            -> not sent ("deadline")
  136b0064_0 (direct) still thinking -> v7 sweep force-commit (FORCE_COMMIT) as before
Also: the time-aware cap binds (cap == cap_time < the configured cap), every hanging stream was disconnected (no
zombie decoding), the merged answers, the token accounting of cut streams, the sweep log lines.
Run: python v8_tests/test_v8_deadline.py   (~2.5 min)
"""
import json, os, re, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ARC_SANDBOX_TOTAL_S"] = "20"  # the slow program needs ~8 s of wall time in the sandbox
import v8_common as C  # noqa: E402

qp8 = C.load(C.QP_V8, "qp8_dl")
import arc_code_harness as H  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402  (warm import: main() then starts in seconds)
AutoTokenizer.from_pretrained(C.TOKDIR)

ch_all, sol_all, nv_all, rf = C.eval2()
CODE = ["981571dc", "13e47133", "800d221b", "3a25b0d8", "20a9e565"]
DIRECT = ["136b0064", "28a6681f"]
TASKS = {t: ch_all[t] for t in CODE + DIRECT}
SOL = {t: sol_all[t] for t in TASKS}
NV = {t: nv_all[t] for t in TASKS}
KEYS = [f"{t}_{i}" for t in TASKS for i in range(len(TASKS[t]["test"]))]
srv = C.FakeServer(TASKS)

E, MARGIN = 150.0, 30.0
T0 = time.time()
END = T0 + E
SWEEP = END - MARGIN
PROG_REAL = C.real_program_981571dc()
P13 = C.lookup_program(TASKS["13e47133"], SOL["13e47133"])
P80 = C.lookup_program(TASKS["800d221b"], SOL["800d221b"])
P3A = C.lookup_program(TASKS["3a25b0d8"], SOL["3a25b0d8"]).replace(
    "def transform(grid):\n", "def transform(grid):\n    import time\n    time.sleep(2)\n")
THINK = "Let me study the symmetry of the grid and which cells are missing in every example. " * 6
H13, H80 = len(P13) // 2, len(P80) // 2


def until(t):
    return max(0.0, t - time.time())


def script(server, ent):
    t, st, n = ent["id"], ent["stage"], ent["n"]
    if ent["kind"] == "chain":
        if t == "981571dc":
            return {"stall": THINK} if st == "think" else {"text": PROG_REAL + "```"}
        if t == "13e47133":
            if st == "think":
                return {"length": True}
            if st == "force":
                return {"stall": P13[:H13]}
            return {"text": P13[H13:] + "\n```"}  # force_cont: the rest of the program
        if t == "800d221b":
            if st == "think":
                return {"stall": THINK + "\n</think>\n\n```python\n" + P80[:H80]}
            return {"text": P80[H80:] + "\n```"}
        if t == "3a25b0d8":
            return {"text": C.fence(P3A), "delay": until(SWEEP - 3)}
        if t == "20a9e565":
            return {"text": C.fence("def transform(grid):\n    return [[0]]\n"), "delay": until(SWEEP - 25)}
    if ent["kind"] == "direct":
        if ent["id"] == "136b0064_0":
            return {"stall": THINK} if st == "think" else {"text": json.dumps(SOL["136b0064"][0])}
        return {"text": "ok\n</think>\n\n[[4]]"}
    return None


srv.script = script
with tempfile.TemporaryDirectory() as td:
    json.dump(TASKS, open(td + "/tasks.json", "w"))
    json.dump(NV, open(td + "/submission.json", "w"))
    C.write_dumps(td + "/dumps", KEYS, nv_all, rf)
    out = C.run_main(qp8, ["--end-time", END, "--submission", td + "/submission.json", "--tasks", td + "/tasks.json",
                           "--dumps", td + "/dumps", "--model-dir", C.TOKDIR, "--no-server", "--url", srv.url,
                           "--records", td + "/rec.jsonl", "--server-log", td + "/server.log", "--min-start", "0",
                           "--concurrency", "8", "--sweep-margin", MARGIN, "--admit-margin", "10",
                           "--seq-rate-prior", "400", "--harness", "R"])
    t_end = time.time()
    print("\n".join("   | " + l for l in out.splitlines()[-30:]))
    R = [json.loads(l) for l in open(td + "/rec.jsonl")]
    chains = {r["task"]: r for r in R if r.get("type") == "chain"}
    direct = {r["key"]: r for r in R if r.get("type") != "chain"}
    sub = json.load(open(td + "/submission.json"))
    L = list(srv.log)

    C.check("phase ran to the sweep and finished inside the sweep margin (well before end_time)",
            "harness sweep:" in out and SWEEP - 2 < t_end < END - 10 and "FAILED" not in out
            and "harness phase error" not in out, f"ended {END - t_end:.0f} s before end_time, {t_end - SWEEP:.0f} s after sweep_at")
    C.check("sweep line: 4 chain iterations in flight", "harness sweep: 4 chain iterations in flight" in out,
            [l for l in out.splitlines() if "sweep" in l])
    C.check("v7 sweep for the direct trace", "sweep: force-committing 1 in-flight traces" in out)
    sw = {t: [i.get("swept") for i in r["iters"]] for t, r in chains.items()}
    C.check("swept modes: thinking -> forced, stage 2 -> forced (continued code), open answer -> continued, sandbox -> eval",
            sw["981571dc"] == ["swept-forced"] and sw["13e47133"] == ["swept-forced"] and sw["800d221b"] == ["swept-continued"]
            and sw["3a25b0d8"] == ["eval"], sw)
    C.check("every swept chain verified and stopped with 'deadline'",
            all(chains[t]["verified"] and chains[t]["stop_reason"] == "deadline" for t in ["981571dc", "13e47133", "800d221b", "3a25b0d8"]),
            {t: (r["verified"], r["stop_reason"]) for t, r in chains.items()})
    c = chains["20a9e565"]
    C.check("20a9e565: iteration 2 not sent (time-aware cap below 2048 near the sweep)",
            len(c["iters"]) == 2 and c["iters"][1].get("skipped") == "deadline" and c["stop_reason"] == "deadline"
            and c["iterations"] == 1 and "[chain] 20a9e565 it2 not sent: deadline" in out, c["iters"][-1])
    it1 = chains["981571dc"]["iters"][0]
    C.check("time-aware cap binds: cap == cap_time < configured 32768", it1["cap"] == it1["cap_time"] < it1["cap_cfg"] == 32768
            and it1["cap_eff"] == it1["cap"], {k: it1.get(k) for k in ("cap_cfg", "cap_time", "cap", "cap_eff")})
    fc = [e for e in L if e["kind"] == "chain" and e["id"] == "981571dc" and e["stage"] == "force"]
    C.check("981571dc sweep request: prompt = iteration prompt + cut text + FORCE_COMMIT_CODE, --sweep-answer-cap 3072",
            len(fc) == 1 and fc[0]["prompt"].endswith(THINK + C.FORCE_COMMIT_CODE) and fc[0]["max_tokens"] == 3072,
            [(e["stage"], e["max_tokens"]) for e in fc])
    cont13 = [e for e in L if e["id"] == "13e47133" and e["stage"] == "force_cont"]
    C.check("13e47133 sweep request continues the cut stage-2 code",
            len(cont13) == 1 and cont13[0]["prompt"].endswith(C.FORCE_COMMIT_CODE + P13[:H13]), len(cont13))
    stalls = [e for e in L if e["sent"] and not e["done"]]
    C.check("every hanging stream was disconnected by the client (no zombie decoding)",
            stalls and all(e["disconnected"] for e in stalls), [(e["id"], e["stage"], e["disconnected"]) for e in stalls])
    C.check("cut-stream tokens are charged (counted locally, no usage chunk arrived)",
            chains["981571dc"]["tokens"] >= C.ntok(THINK) + C.ntok(PROG_REAL + "```") - 2, chains["981571dc"]["tokens"])
    C.check("981571dc_0 right (attempt_1, blank)", sub["981571dc"][0]["attempt_1"] == SOL["981571dc"][0])
    C.check("13e47133 both outputs right", all(SOL["13e47133"][i] in (sub["13e47133"][i]["attempt_1"], sub["13e47133"][i]["attempt_2"]) for i in range(2)))
    C.check("800d221b_0 right", SOL["800d221b"][0] in (sub["800d221b"][0]["attempt_1"], sub["800d221b"][0]["attempt_2"]))
    C.check("3a25b0d8_1 right and NVARC's attempt_1 kept; _0 untouched",
            SOL["3a25b0d8"][1] in (sub["3a25b0d8"][1]["attempt_1"], sub["3a25b0d8"][1]["attempt_2"])
            and NV["3a25b0d8"][1]["attempt_1"] in (sub["3a25b0d8"][1]["attempt_1"], sub["3a25b0d8"][1]["attempt_2"])
            and sub["3a25b0d8"][0] == NV["3a25b0d8"][0])
    C.check("136b0064_0 direct swept and merged (attempt_2)", direct["136b0064_0"]["mode"] == "swept"
            and sub["136b0064"][0]["attempt_2"] == SOL["136b0064"][0], direct["136b0064_0"])
    C.check("harness final line counts 4 swept", re.search(r"harness final: .* 4 swept;", out) is not None,
            [l for l in out.splitlines() if "harness final" in l])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
