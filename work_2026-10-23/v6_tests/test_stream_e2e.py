"""v6 A1 end to end (CPU only): the real qwen_phase.main() (--no-server) against a real aiohttp SSE server that
plays scripted traces token by token, like vLLM's /v1/completions stream (3 tokens per chunk, as MTP k=2 can).
Checks: continuous usage is requested only with --abort-at; a no-progress trace is cut at --abort-at (the client
closes the connection, the server sees the disconnect long before the cap); a progress trace, a trace that already
closed </think>, and natural finishes are not cut; votes>=1 aborts keep NVARC's attempts (no stage 2), blank aborts
get one forced commit with --sweep-answer-cap; the local-tokenizer fallback fires when the server sends no
per-chunk usage; --no-abort-commit-blank; the final log line; and with A1 off v6 sends byte-identical requests
to v5 and writes the same submission. Run: python v6_tests/test_stream_e2e.py"""
import asyncio, bz2, contextlib, importlib.util, io, json, os, pickle, socket, sys, tempfile, threading, time

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
TOKDIR = ROOT + "/work_2026-10-23/qwen38_tokenizer"
TASKS = ROOT + "/kaggle/combined/arc-agi_evaluation2_challenges.json"
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
qp = load(ROOT + "/work_2026-10-07/hybrid/qwen_phase.py", "qp6")
v5 = load(ROOT + "/work_2026-10-23/v5_snapshot/qwen_phase.py", "qp5")
from aiohttp import web  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(TOKDIR)
tasks = json.load(open(TASKS))
ABORT_AT, CAP, PER_CHUNK = 400, 1200, 3
PROSE = "Let me look at the pattern again and think about what changes between the examples. "
ANSWER = "[[3, 3], [3, 3]]"

# ------------------------------------------------------------------ choose keys and their scripted behaviour
VOTES = {}
shortest = sorted(((len(qp.build_text(tasks[t], i)), f"{t}_{i}") for t in tasks for i in range(len(tasks[t]["test"]))))
for (_, k), v in zip(shortest[:3], (1, 1, 2)):
    VOTES[k] = v
queue = qp.route(tasks, VOTES, 3, tok)[:7]
BEHAV = dict(zip([q[0] for q in queue], ["progress", "noprogress", "closed_long", "noprogress", "natural_early",
                                          "noprogress_nousage", "progress_nousage"]))
print("routed:", [(k, VOTES.get(k, 0), BEHAV[k]) for k, _, _ in queue])

def test_input(key):
    t, i = key.rsplit("_", 1)
    return qp.jgrid(tasks[t]["test"][int(i)]["input"])
BY_INPUT = {test_input(k): k for k in BEHAV}
assert len(BY_INPUT) == len(BEHAV), "test inputs must identify the keys"

def new_row_line(key):
    t, i = key.rsplit("_", 1)
    exp, _ = qp.expected_shape(tasks[t], int(i))
    W, prow = (exp[1] if exp else 5), qp.prompt_rows(tasks[t])
    for s in range(100):
        row = tuple((s + 7 * j) % 10 for j in range(W))
        if row not in prow and len(set(row)) > 1:
            return "Row 0: " + json.dumps(list(row)) + "\n"
    raise RuntimeError("no new row")

def prose(n_tokens):
    out = ""
    while len(tok(out, add_special_tokens=False)["input_ids"]) < n_tokens:
        out += PROSE
    return out

def script(key):
    b = BEHAV[key].replace("_nousage", "")
    if b == "progress":
        return prose(200) + "\n" + new_row_line(key) + prose(600) + "\n</think>\n\n" + ANSWER, "stop"
    if b == "noprogress":
        return prose(5000), "stop"
    if b == "closed_long":
        return prose(80) + "\n</think>\n\n" + prose(700) + "\n" + ANSWER, "stop"
    if b == "natural_early":
        return prose(120) + "\n</think>\n\n" + ANSWER, "stop"
    raise KeyError(b)

PIECES = {}
for k in BEHAV:
    text, fin = script(k)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    pieces = [tok.decode(ids[a:a + PER_CHUNK]) for a in range(0, len(ids), PER_CHUNK)]
    assert "".join(pieces) == text
    PIECES[k] = (pieces, [min(len(ids), a + PER_CHUNK) for a in range(0, len(ids), PER_CHUNK)], fin)

# ------------------------------------------------------------------ the fake vLLM server (real HTTP + SSE)
LOG = []  # one dict per request

async def completions(request):
    body = await request.json()
    p = body["prompt"]
    key = BY_INPUT[p.split("--Test Input--\n", 1)[1].split("\n--End of Test Input--", 1)[0]]
    stage2 = qp.FORCE_COMMIT in p or p.count("</think>") > 0
    ent = {"key": key, "stage2": stage2, "max_tokens": body["max_tokens"], "body": body, "sent": 0,
           "disconnected": False, "completed": False, "prompt_tail": p[-200:]}
    LOG.append(ent)
    cont = bool((body.get("stream_options") or {}).get("continuous_usage_stats")) and "nousage" not in BEHAV[key]
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    if stage2:
        pieces, counts, fin = [ANSWER], [8], "stop"
    else:
        pieces, counts, fin = PIECES[key]
    try:
        for j, (piece, n) in enumerate(zip(pieces, counts)):
            last = j == len(pieces) - 1 or n >= body["max_tokens"]
            if n > body["max_tokens"]:
                break
            ch = {"text": piece, "finish_reason": (fin if j == len(pieces) - 1 else "length") if last else None}
            ev = {"choices": [ch]}
            if cont:
                ev["usage"] = {"prompt_tokens": 100, "completion_tokens": n, "total_tokens": 100 + n}
            await resp.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            ent["sent"] = n
            await asyncio.sleep(0.002)
            if last:
                break
        await resp.write(b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": ent["sent"],
                                                                          "total_tokens": 100 + ent["sent"]}}).encode() + b"\n\n")
        await resp.write(b"data: [DONE]\n\n")
        ent["completed"] = True
    except (ConnectionError, asyncio.CancelledError, RuntimeError) as e:
        ent["disconnected"] = True
        ent["exc"] = type(e).__name__
        return resp
    return resp

def serve(port, ready):
    async def run():
        app = web.Application()
        app.router.add_post("/v1/completions", completions)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        ready.set()
        while True:
            await asyncio.sleep(3600)
    asyncio.run(run())

with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); PORT = s.getsockname()[1]
ready = threading.Event()
threading.Thread(target=serve, args=(PORT, ready), daemon=True).start()
ready.wait(10)

# ------------------------------------------------------------------ one client run
def run(mod, extra, td):
    LOG.clear()
    sub = os.path.join(td, "submission.json")
    json.dump({t: [{"attempt_1": [[0]], "attempt_2": [[0]]} for _ in tasks[t]["test"]] for t in tasks}, open(sub, "w"))
    dumps = os.path.join(td, "dumps"); os.makedirs(dumps, exist_ok=True)
    for k, v in VOTES.items():
        with bz2.BZ2File(os.path.join(dumps, k + ".pkl.bz2"), "w") as f:
            pickle.dump([{"solution": [[5]]}] * v, f)
    open(os.path.join(td, "server.log"), "w").close()
    sys.argv = ["qwen_phase.py", "--end-time", str(time.time() + 3 * 3600), "--submission", sub, "--tasks", TASKS,
                "--dumps", dumps, "--model-dir", TOKDIR, "--no-server", "--url", f"http://127.0.0.1:{PORT}",
                "--records", os.path.join(td, "rec.jsonl"), "--server-log", os.path.join(td, "server.log"),
                "--max-outputs", "7", "--min-start", "0", "--concurrency", "8", "--think-cap", str(CAP)] + extra
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    recs = {r["key"]: r for r in map(json.loads, open(os.path.join(td, "rec.jsonl")))}
    return buf.getvalue(), recs, json.load(open(sub)), [dict(e) for e in LOG]

FAIL = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
    if not ok:
        FAIL.append(name)
def att(sub, k):
    t, i = k.rsplit("_", 1)
    return sub[t][int(i)]
K = {b: k for k, b in BEHAV.items() if b != "noprogress"}
NP_V1 = [k for k, b in BEHAV.items() if b == "noprogress" and VOTES.get(k, 0) == 1][0]
NP_B = [k for k, b in BEHAV.items() if b == "noprogress" and VOTES.get(k, 0) == 0][0]
s1 = lambda L, k: [e for e in L if e["key"] == k and not e["stage2"]]
s2 = lambda L, k: [e for e in L if e["key"] == k and e["stage2"]]

with tempfile.TemporaryDirectory() as td:
    # ---- A: A1 on
    out, R, sub, L = run(qp, ["--abort-at", str(ABORT_AT)], td)
    check("A: 7 records, no error fields", len(R) == 7 and not any("error" in r for r in R.values()),
          str({k: r.get("error") for k, r in R.items() if "error" in r}))
    check("A: every stage-1 body asks for continuous usage; no stage-2 body does",
          all(e["body"]["stream_options"] == {"include_usage": True, "continuous_usage_stats": True} for e in L if not e["stage2"])
          and all(e["body"]["stream_options"] == {"include_usage": True} for e in L if e["stage2"]))
    e = s1(L, NP_V1)[0]
    check("A: votes-1 no-progress trace aborted at abort_at", R[NP_V1]["mode"] == "aborted" and R[NP_V1]["finish"] == qp.A1_ABORT == "a1_abort"
          and ABORT_AT <= R[NP_V1]["stage1"] < ABORT_AT + PER_CHUNK, f"stage1 {R[NP_V1]['stage1']}")
    check("A: server saw the disconnect long before the cap", e["disconnected"] and not e["completed"] and e["sent"] < CAP,
          f"sent {e['sent']} of cap {CAP}, {e.get('exc')}")
    check("A: votes-1 abort makes no stage-2 request and keeps NVARC's attempts",
          not s2(L, NP_V1) and att(sub, NP_V1) == {"attempt_1": [[0]], "attempt_2": [[0]]} and R[NP_V1]["parsed"] is False)
    e = s1(L, NP_B)[0]
    check("A: blank no-progress trace aborted + disconnected", R[NP_B]["mode"] == "aborted" and e["disconnected"]
          and e["sent"] < CAP, f"sent {e['sent']}")
    st2 = s2(L, NP_B)
    check("A: blank abort -> one forced commit with --sweep-answer-cap 3072",
          len(st2) == 1 and st2[0]["max_tokens"] == 3072 and st2[0]["prompt_tail"].endswith(qp.FORCE_COMMIT),
          f"{[x['max_tokens'] for x in st2]}")
    check("A: blank abort answer -> attempt_1", att(sub, NP_B)["attempt_1"] == [[3, 3], [3, 3]] and R[NP_B]["parsed"])
    for b in ("progress", "closed_long", "natural_early", "progress_nousage"):
        k = K[b]
        check(f"A: {b} not aborted, natural, answer merged", R[k]["mode"] == "natural" and not s2(L, k)
              and s1(L, k)[0]["completed"] and [[3, 3], [3, 3]] in att(sub, k).values(), f"mode {R[k]['mode']}")
    k = K["noprogress_nousage"]
    check("A: no per-chunk usage -> local tokenizer count -> aborted", R[k]["mode"] == "aborted"
          and s1(L, k)[0]["disconnected"] and ABORT_AT <= R[k]["stage1"] < CAP,
          f"stage1 (local count) {R[k]['stage1']}, sent {s1(L, k)[0]['sent']}")
    fl = [l for l in out.splitlines() if "final merge" in l]
    check("A: final log line reports 'aborted 3'", fl and "aborted 3;" in fl[0], fl[0] if fl else out[-300:])

    # ---- C: A1 on, --no-abort-commit-blank
    out, R, sub, L = run(qp, ["--abort-at", str(ABORT_AT), "--no-abort-commit-blank"], td)
    check("C: blank abort without commit keeps attempt_1", R[NP_B]["mode"] == "aborted" and not s2(L, NP_B)
          and att(sub, NP_B)["attempt_1"] == [[0]] and R[NP_B]["parsed"] is False)

    # ---- B: A1 off (the rerun configuration) vs the v5 snapshot
    out6, R6, sub6, L6 = run(qp, [], td)
    out5, R5, sub5, L5 = run(v5, [], td)
    check("B: A1 off -> no continuous usage requested", all(e["body"]["stream_options"] == {"include_usage": True} for e in L6))
    check("B: A1 off -> no aborts, final log 'aborted 0'", not any(r["mode"] == "aborted" for r in R6.values())
          and "aborted 0;" in [l for l in out6.splitlines() if "final merge" in l][0])
    check("B: no-progress traces run to the cap and are force-committed (v5 behaviour)",
          R6[NP_V1]["mode"] == "forced" and R6[NP_B]["mode"] == "forced" and s1(L6, NP_V1)[0]["sent"] == CAP)
    key_body = lambda L: sorted((e["key"], e["stage2"], json.dumps(e["body"], sort_keys=True)) for e in L)
    check("B: v6 (A1 off) request bodies byte-identical to v5", key_body(L6) == key_body(L5), f"{len(L6)} vs {len(L5)} requests")
    check("B: v6 (A1 off) submission identical to v5", sub6 == sub5)
    strip = lambda R: {k: {f: v for f, v in r.items() if f not in ("seconds",)} for k, r in R.items()}
    check("B: v6 (A1 off) records identical to v5 (except timing)", strip(R6) == strip(R5))
print("RESULT", "ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
