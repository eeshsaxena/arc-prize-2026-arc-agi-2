"""v7.3 logging (FORGE_PLAN WP-C): commit TTFT, usage.prompt_tokens_details.cached_tokens, /proc/uptime at the start, in
<records>_timing.jsonl, and the v8_commit_readout.py lines that print them (T1-T3, R1). CPU only, network only on
127.0.0.1.
  * read_uptime: a /proc/uptime-style file -> its first number; missing, empty or garbage -> None, silently;
  * Runner.commit on a scripted SSE server, v8 against the version-7 snapshot: the same (text, tokens) and the same
    request bodies; v8 notes TTFT >= the server's delay before the first chunk (and <= the commit's seconds), the
    cached tokens only when the server reports them (0 included; absent / null -> no field), no TTFT when no chunk
    came, the client prompt count, forced / continued; an HTTP error raises as in v7 and notes nothing;
  * main() against the fake server (forced and continued commits + the commit probe, then a deadline sweep): one timing
    line per commit, matching the records (key, kind, forced, stage-2 tokens) and the server's prompt count; the start
    line has no uptime here (no /proc/uptime on this machine) and has it when read_uptime returns a value;
  * readout: the main() timing file -> T1 counts; a synthetic file -> T1 median / max and kinds, T2, T3; no file ->
    INFO only; a 'route order r1' line -> R1 PASS, with route() exceptions -> R1 FAIL; --harness off (a v7.x commit):
    version 7's own commit reads PASS (criterion 3 back, H0 instead of H1-H13), a chain record or harness line -> H0 FAIL.
Run: python v8_tests/test_v73_logging.py
"""
import asyncio, contextlib, io, json, os, re, shutil, socket, statistics, sys, tempfile, threading, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402
import v8_commit_readout as RO  # noqa: E402

qp7 = C.load(C.QP_V7, "qp7_lg")
qp8 = C.load(C.QP_V8, "qp8_lg")
ch, sol, nv, rf = C.eval2()
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.TOKDIR)

# ---- read_uptime
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "uptime")
    open(p, "w").write("12345.67 98765.43\n")
    e, g = os.path.join(td, "empty"), os.path.join(td, "garbage")
    open(e, "w").close()
    open(g, "w").write("up 3 days\n")
    C.check("read_uptime: first number of a /proc/uptime-style file", qp8.read_uptime(p) == 12345.67)
    C.check("read_uptime: missing / empty / garbage -> None, nothing raised or printed",
            [qp8.read_uptime(x) for x in (os.path.join(td, "nope"), e, g)] == [None, None, None])
    C.check("read_uptime: /proc/uptime on this machine", qp8.read_uptime() is None or qp8.read_uptime() > 0,
            qp8.read_uptime())


# ---- Runner.commit on a scripted SSE server
class Mini:
    """POST /v1/completions: pops one item {delay, chunks, usage_extra, status} per request, records the body."""

    def __init__(self):
        self.items, self.bodies = [], []
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        ready = threading.Event()
        threading.Thread(target=self._serve, args=(ready,), daemon=True).start()
        ready.wait(20)

    def _serve(self, ready):
        from aiohttp import web

        async def comp(request):
            body = await request.json()
            self.bodies.append(body)
            it = self.items.pop(0)
            if it.get("status"):
                return web.json_response({"object": "error", "message": "scripted"}, status=it["status"])
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await asyncio.sleep(it.get("delay", 0))
            ch_ = it.get("chunks", [])
            for j, c in enumerate(ch_):
                ev = {"choices": [{"index": 0, "text": c, "finish_reason": "stop" if j == len(ch_) - 1 else None}]}
                await resp.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                await asyncio.sleep(0.02)
            usage = dict({"prompt_tokens": 100, "completion_tokens": len(ch_), "total_tokens": 100 + len(ch_)},
                         **it.get("usage_extra", {}))
            await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            return resp

        async def run():
            app = web.Application()
            app.router.add_post("/v1/completions", comp)
            r = web.AppRunner(app)
            await r.setup()
            await web.TCPSite(r, "127.0.0.1", self.port).start()
            ready.set()
            while True:
                await asyncio.sleep(3600)
        asyncio.run(run())


mini = Mini()
PROMPT = "<|im_start|>user\nSolve it.<|im_end|>\n<|im_start|>assistant\n<think>\n"
TRACE = "Let me look at the grid. The rows repeat." * 20
CASES = [  # (name, trace, item)
    ("delay+cached", TRACE, {"delay": 0.3, "chunks": ["[[1, 2],", " [3, 4]]"], "usage_extra": {"prompt_tokens_details":
                                                                                             {"cached_tokens": 777}}}),
    ("no details", TRACE, {"chunks": ["[[5]]"]}),
    ("details null", TRACE, {"chunks": ["[[6]]"], "usage_extra": {"prompt_tokens_details": None}}),
    ("cached 0", TRACE, {"chunks": ["[[7]]"], "usage_extra": {"prompt_tokens_details": {"cached_tokens": 0}}}),
    ("continued", TRACE + "\n</think>\n\nSo", {"chunks": [" the answer: [[8]]"]}),
    ("no chunk", TRACE, {"chunks": []}),
]


async def commits(mod, labels):
    import aiohttp
    args = types.SimpleNamespace(max_model_len=81920, answer_cap=6144, seq_rate_prior=15.0, url=mini.url, abort_at=0)
    out = []
    async with aiohttp.ClientSession() as s:
        run = mod.Runner(args, tok, ch, {}, s)
        for (name, trace, item), lab in zip(CASES, labels):
            mini.items.append(item)
            st = {"text": trace, "tokens": 0}
            out.append(await (run.commit(PROMPT, st, 512, *lab) if lab else run.commit(PROMPT, st, 512)))
        mini.items.append({"status": 500})
        try:
            await run.commit(PROMPT, {"text": TRACE, "tokens": 0}, 512)
            out.append("no raise")
        except RuntimeError as e:
            out.append("raised " + str(e)[:20])
    return out, getattr(run, "timing", None)


mini.bodies = []
o7, _ = asyncio.run(commits(qp7, [None] * len(CASES)))
b7, mini.bodies = mini.bodies, []
o8, T = asyncio.run(commits(qp8, [None] * len(CASES)))
b8, mini.bodies = mini.bodies, []
C.check("commit(): v8 returns v7's (text, tokens) on every case, and raises on HTTP 500 like v7", o7 == o8
        and o8[-1].startswith("raised HTTP 500"), [a == b for a, b in zip(o7, o8)])
C.check("commit(): request bodies byte-identical to v7's", [json.dumps(b, sort_keys=True) for b in b7] ==
        [json.dumps(b, sort_keys=True) for b in b8] and len(b8) == len(CASES) + 1)
by = dict(zip([c[0] for c in CASES], T))
C.check(f"commit(): one timing entry per streamed commit ({len(CASES)}), none for the HTTP error", len(T) == len(CASES), T)
e = by["delay+cached"]
C.check("TTFT >= the server's 0.3 s delay before the first chunk and <= the commit's seconds; cached 777",
        0.3 <= e["ttft"] <= e["seconds"] and e["cached_tokens"] == 777 and e["forced"] is True, e)
C.check("no prompt_tokens_details / null -> no cached_tokens field; TTFT still noted",
        all("cached_tokens" not in by[k] and by[k]["ttft"] >= 0 for k in ("no details", "details null")))
C.check("cached_tokens 0 (reported, no hit) is kept", by["cached 0"].get("cached_tokens") == 0)
C.check("continued commit: forced False; the others forced True",
        by["continued"]["forced"] is False and all(by[k]["forced"] for k in by if k != "continued"))
C.check("no streamed chunk -> no ttft field", "ttft" not in by["no chunk"] and by["no chunk"]["tokens"] == 0, by["no chunk"])
n_in = len(tok(PROMPT + TRACE + qp8.FORCE_COMMIT)["input_ids"])
C.check("prompt_tokens = the client's count of prompt + trace + FORCE_COMMIT; default labels key None / via stage2",
        by["no details"]["prompt_tokens"] == n_in and all(x["key"] is None and x["via"] == "stage2" for x in T),
        (by["no details"]["prompt_tokens"], n_in))
_, T2 = asyncio.run(commits(qp8, [("k_0", "sweep")] * len(CASES)))
C.check("commit(key, via) labels the entry", all(x["key"] == "k_0" and x["via"] == "sweep" for x in T2))

# ---- main() end to end against the fake server
srv = C.FakeServer(ch)
PROSE = "Let me compare the examples once more and look at what moves where. "


def prose(n):
    out = ""
    while C.ntok(out) < n:
        out += PROSE
    return out


BEHAV = {}


def script(server, ent):
    if ent["kind"] != "direct":
        return None
    b = BEHAV.get(ent["id"], "natural")
    if ent["stage"] == "commit":
        return {"text": "[[5, 5], [5, 5]]", "finish": "stop"}
    if b == "length":
        return {"length": True}
    if b == "closed_long":
        return {"text": prose(60) + "\n</think>\n\n" + prose(3000) + "\n[[7, 7]]", "finish": "stop"}
    if b == "stall":
        return {"stall": prose(90)}
    return {"text": prose(120) + "\n</think>\n\nThe answer:\n[[1, 2], [3, 4]]", "finish": "stop"}


srv.script = script
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
votes = {k: rf[k]["top_votes"] for k in keys_all if rf[k]["top_votes"] > 0}
first = [k for k, _, _ in qp8.route(ch, votes, 3, tok)[:12]]


def one(argv, d):
    os.makedirs(d)
    shutil.copy(C.NVARC, os.path.join(d, "submission.json"))
    C.write_dumps(os.path.join(d, "dumps"), keys_all, nv, rf)
    srv.reset()
    out = C.run_main(qp8, ["--submission", os.path.join(d, "submission.json"), "--tasks", C.CH, "--dumps",
                           os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--no-server", "--url", srv.url,
                           "--records", os.path.join(d, "rec.jsonl"), "--server-log", os.path.join(d, "server.log"),
                           "--min-start", "0"] + argv)
    recs = [json.loads(l) for l in open(os.path.join(d, "rec.jsonl"))]
    T = [json.loads(l) for l in open(os.path.join(d, "rec_timing.jsonl"))]
    return out, recs, T, list(srv.log)


def matches(recs, T, L, probe):
    com = [t for t in T if t["type"] == "commit"]
    want = sorted((r["key"], {"swept": "sweep", "aborted": "abort"}.get(r["mode"], "stage2"),
                   r["mode"] in ("forced", "swept"), r["stage2"]) for r in recs if "stage2" in r)
    got = sorted((t["key"], t["via"], t["forced"], t["tokens"]) for t in com if t["via"] != "probe")
    srv_n = sorted(e["prompt_tokens"] for e in L if e["kind"] == "direct" and e["stage"] == "commit")
    return (got == want and len([t for t in com if t["via"] == "probe"]) == probe
            and all(0 <= t["ttft"] <= t["seconds"] and "cached_tokens" not in t for t in com)
            and sorted(t["prompt_tokens"] for t in com) == srv_n), (got, want)


with tempfile.TemporaryDirectory() as td:
    for k, b in zip(first, ["natural", "length", "closed_long", "natural", "length", "natural", "length", "natural",
                            "closed_long", "natural", "length", "natural"]):
        BEHAV[k] = b
    out, recs, T, L = one(["--end-time", str(time.time() + 3 * 3600), "--max-outputs", "12", "--admit-margin", "300",
                           "--probe", "--sweep-margin", "480", "--think-cap", "1500"], os.path.join(td, "B"))
    TB = T
    ok, det = matches(recs, T, L, 1)
    C.check("main() commit flags: one timing line per commit (forced / continued / probe), matching the records "
            "and the server's prompt counts; TTFT in [0, seconds]; no cached_tokens (not reported)", ok, det)
    C.check("main(): modes exercised (forced, continued) and the probe line", {r.get("mode") for r in recs} >=
            {"forced", "continued"} and "PROBE_STAGE2 OK" in out, sorted({r.get("mode") for r in recs}))
    C.check("main(): start line first, t0_epoch = qwen_phase's T0, no uptime_s without /proc/uptime",
            T[0]["type"] == "start" and T[0]["t0_epoch"] == round(qp8.T0, 3) and ("uptime_s" in T[0]) == (qp8.read_uptime()
                                                                                                         is not None), T[0])
    C.check("main(): the log has no timing / uptime line (records and log stay version 7's)",
            not any(w in out for w in ("ttft", "TTFT", "uptime", "cached")))
    for k in first[:3]:
        BEHAV[k] = "stall"
    real_up = qp8.read_uptime
    qp8.read_uptime = lambda path="/proc/uptime": 4321.5
    try:
        out, recs, T, L = one(["--end-time", str(time.time() + 40), "--max-outputs", "8", "--sweep-margin", "25",
                               "--admit-margin", "0"], os.path.join(td, "S"))
    finally:
        qp8.read_uptime = real_up
    ok, det = matches(recs, T, L, 0)
    C.check("main() deadline sweep: the 3 swept commits noted with via 'sweep', the rest as before", ok and
            sum(1 for t in T if t.get("via") == "sweep") == 3, det)
    C.check("main(): read_uptime's value lands in the start line (uptime_s, uptime_epoch >= t0_epoch)",
            T[0].get("uptime_s") == 4321.5 and T[0]["uptime_epoch"] >= T[0]["t0_epoch"], T[0])

# ---- readout
V7C = C.ROOT + "/work_2026-10-23/v4b_v7_commit"
LOG = "arc-agi2-hybrid-v4b.log"


def readout(d, raw=False, extra=()):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        V = RO.main([d] + list(extra))
    return V if raw else ({n.split(" ")[0]: (s, x) for s, n, x in V}, buf.getvalue())


def commit_dir(td, name, timing=None, route_line=None):
    d = os.path.join(td, name)
    shutil.copytree(V7C, d)
    if timing is not None:
        with open(os.path.join(d, "qwen_records_timing.jsonl"), "w") as f:
            for t in timing:
                f.write(json.dumps(t) + "\n")
    if route_line:
        L = json.load(open(os.path.join(d, LOG), encoding="utf-8"))
        i = next(j for j, e in enumerate(L) if "routing:" in e["data"])
        L.insert(i + 1, dict(L[i], data=L[i]["data"].split("[qwen +")[0] + "[qwen +0.1m] " + route_line + "\r\n"))
        json.dump(L, open(os.path.join(d, LOG), "w", encoding="utf-8"))
    return d


with tempfile.TemporaryDirectory() as td:
    v, out = readout(commit_dir(td, "none"))
    C.check("readout, no timing file: T1-T3 and R1 present, all INFO", all(v[k][0] == "INFO" for k in ("T1", "T2", "T3", "R1"))
            and "no qwen_records*_timing.jsonl" in v["T1"][1] and "routing: 24 of 172" in v["R1"][1], {k: v[k] for k in ("T1", "R1")})
    full = readout(commit_dir(td, "none2"), raw=True)
    real_tv = RO.timing_verdicts
    RO.timing_verdicts = lambda *a: []
    try:
        old = readout(commit_dir(td, "none3"), raw=True)
    finally:
        RO.timing_verdicts = real_tv
    C.check("readout: the earlier verdicts are unchanged, the 4 new lines only follow them",
            full[:len(old)] == [x for x in old] and [n.split(" ")[0] for _, n, _ in full[len(old):]] == ["T1", "T2", "T3", "R1"])
    nB = sum(1 for t in TB if t["type"] == "commit")
    v, _ = readout(commit_dir(td, "fromrun", TB))
    C.check(f"readout of the main() timing file: T1 counts its {nB} commits, all with a TTFT; T2 not reported",
            v["T1"][0] == "INFO" and v["T1"][1].startswith(f"{nB} commits, {nB} with a TTFT") and "probe 1" in v["T1"][1]
            and "not reported" in v["T2"][1], v["T1"][1])
    syn = [{"type": "start", "t0_epoch": 1.0, "uptime_s": 25200.0, "uptime_epoch": 1.2}] + [
        {"type": "commit", "key": f"k{i}_0", "via": via, "forced": True, "prompt_tokens": 60000, "t": 1.0, "seconds": 30.0,
         "tokens": 400, "ttft": tt, **({"cached_tokens": c} if c is not None else {})}
        for i, (via, tt, c) in enumerate([("stage2", 4.0, 54000), ("stage2", 12.0, None), ("stage2", 8.0, 0),
                                          ("sweep", 20.0, 59000), ("probe", 2.0, None)])]
    syn.append({"type": "commit", "key": "kx_0", "via": "stage2", "forced": False, "prompt_tokens": 1, "t": 1.0,
                "seconds": 1.0, "tokens": 0})  # no TTFT (no chunk)
    v, _ = readout(commit_dir(td, "syn", syn + ["not a dict"]))
    t1, t2, t3 = v["T1"][1], v["T2"][1], v["T3"][1]
    C.check("T1: 6 commits, 5 with a TTFT, median 8.00 s, max 20.00 s, by kind, 1 unreadable line",
            t1.startswith("6 commits, 5 with a TTFT: median 8.00 s, max 20.00 s") and "stage2 3 (median 8.00 s, max 12.00 s)"
            in t1 and "sweep 1 (median 20.00 s" in t1 and "probe 1" in t1 and "1 unreadable lines" in t1, t1)
    C.check("T2: reported on 3/6, 2 with hits, median 54000, max 59000, median share 0.900",
            t2.startswith("reported on 3/6 commits, 2 with hits; median 54000, max 59000 tokens") and "0.900" in t2, t2)
    C.check("T3: 25200 s = 7.00 h", t3.startswith("25200 s = 7.00 h"), t3)
    v, _ = readout(commit_dir(td, "noup", [{"type": "start", "t0_epoch": 1.0}] + syn[1:]))
    C.check("T3 without uptime_s: 'not recorded'", v["T3"][0] == "INFO" and v["T3"][1].startswith("not recorded"), v["T3"])
    rl = "route order r1: 130 routed outputs, 0 route() exceptions (v7 key kept); first ['a_0']"
    v, _ = readout(commit_dir(td, "r1ok", syn, rl))
    C.check("R1: 'route order r1' with 0 exceptions -> PASS, both routing lines shown", v["R1"][0] == "PASS"
            and "130 routed outputs" in v["R1"][1] and v["R1"][1].count("routing: 24 of 172") == 2, v["R1"])
    v, _ = readout(commit_dir(td, "r1bad", syn, rl.replace("0 route()", "3 route()")))
    C.check("R1: route() exceptions -> FAIL", v["R1"][0] == "FAIL", v["R1"])
    # --harness off (a v7.x commit such as v7.3): version 7's own healthy commit must read PASS
    dflt = readout(commit_dir(td, "r1dflt", syn, rl), raw=True, extra=["--mode", "R"])  # auto would read off here
    off = readout(commit_dir(td, "r1off", syn, rl), raw=True, extra=["--harness", "off"])
    names = [n.split(" ")[0] for _, n, _ in off]
    C.check("--harness off on version 7's commit (+ r1 line, timing): 0 FAIL, while --mode R FAILs "
            ">= 5 harness checks", not [x for x in off if x[0] == "FAIL"]
            and sum(1 for s, n, _ in dflt if s == "FAIL" and n.startswith("H")) >= 5,
            [x[:2] for x in off if x[0] == "FAIL"])
    C.check("--harness off: version 7's criterion 3 back, H0 PASS, no H1-H13 / '3 (v8)', T1-T3 and R1 last",
            any(s == "PASS" and n.startswith("3 24/24") for s, n, _ in off) and ("PASS", "H0") in [(s, n.split(" ")[0])
                                                                                                for s, n, _ in off]
            and not any(re.match(r"H\d*[1-9]", n) for n in names) and "3" in names and names.count("3") == 1
            and names[-4:] == ["T1", "T2", "T3", "R1"] and [x for x in off if x[1].split(" ")[0] in ("T1", "R1")] ==
            [x for x in dflt if x[1].split(" ")[0] in ("T1", "R1")], names)
    d = commit_dir(td, "offchain", syn)
    with open(os.path.join(d, "qwen_records.jsonl"), "a") as f:
        f.write(json.dumps({"type": "chain", "task": "x", "keys": ["x_0"], "iterations": 1}) + "\n")
    v, _ = readout(d, extra=["--harness", "off"])
    C.check("--harness off: a chain record -> H0 FAIL", v["H0"][0] == "FAIL", v["H0"])
    v, _ = readout(commit_dir(td, "offline", syn, "harness R: 4 code tasks (6 routed outputs) + 18 direct outputs"),
                   extra=["--harness", "off"])
    C.check("--harness off: a 'harness R:' log line -> H0 FAIL", v["H0"][0] == "FAIL", v["H0"])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
