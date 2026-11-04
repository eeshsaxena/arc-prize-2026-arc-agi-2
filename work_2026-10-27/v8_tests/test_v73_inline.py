"""(l) v7.3 inline commit (TB: qwen_phase.py --inline-commit, forge/outside-in/tb_integration.md) and its engine-death
watchdog. CPU only, network only on 127.0.0.1, the real Qwen3.8 tokenizer, real eval2 data; nothing pushed or submitted.
  1 install_tb_patch / restore_tb_patch on a fake site-packages holding vLLM v0.27.1's real holder file: refuses a
    patched source with the wrong sha and a venv file that is not v0.27.1's (venv untouched), installs + keeps .orig +
    clears the stale .pyc, is idempotent, restores; the constants are the files' shas.
  2 classify_tb on synthetic id streams (natural / continued / forced exact / every fallback shape / no ids; a phrase
    forced >= 20 tokens early, whose '</think>' comes before p0, is a fallback, never natural / continued) and the
    3-record guard (tb_check).
  3 main() against v8_common.FakeServer emulating a TB server (--no-server, fake site-packages):
    T0 flag off == version 7 (request bodies, records, submission, log lines, the main loop's 30 s wait tick);
    T1 TB on: stage-1 bodies = version 7's + thinking_token_budget = the record's cap, return_token_ids, max_tokens =
       cap + 20 + answer_cap; PROBE_TB OK; natural / forced (exact, no stage-2 request) / continued (no stage-2
       request); the guard passes; the final inline-commit line;
    T2 guard: forced record 1 misplaced -> its two-stage fallback (prompt + the trace cut at p0 + FORCE_COMMIT), TB off,
       later requests carry no budget;
    T3 a no_end record ('length', no phrase) after the guard passed: fallback for that record only, TB stays on;
    T4 HTTP 400 on a budgeted request: TB off, that key redone as version 7;
    T5 late caps: the budget is the time-limited cap;
    T6 deadline sweep of TB traces stalled while thinking (FORCE_COMMIT), inside the phrase (cut back to p0) and inside
       the answer (continued, no FORCE_COMMIT);
    T7 PROBE_TB FAIL -> version 7 for every request (bodies == version 7's);
    T8 sha-check refusal end to end -> version 7 exactly (bodies, records, submission; log + the OFF line);
    T9 a server without token_ids: PROBE_TB FAIL, the concurrent budgeted record classified on re-tokenized ids;
    T10 the guard flips while budgeted requests are in flight: they finish exact, every later request has no budget;
    T11 the engine dies during the deadline sweep (watchdog off there): error / unparsed records, NVARC kept, no restart;
    T7b the probe's phrase forced 40 tokens early: PROBE_TB FAIL (not SKIP), then version 7;
    T12 the A3 merge rule on TB records (--route-votes 4): on NVARC's 3-vote outputs only natural answers replace
        attempt_2 (forced exact, continued and an early-forced phrase keep NVARC's attempts);
    T13 every budgeted request refused with HTTP 400, the probe included (the V2-runner shape): version 7's run.
  4 watchdog fault injection (section 11) with REAL mock subprocesses (mock_vllm_tb.py) started by the real
    start_server (Popen redirected), so proc.poll(), resets and restarts are real; WD_TICK 1 s:
    F1 death halfway, F2 hang (/health 503), F3 vLLM's error event, F4 second death after the restart, F5 death inside
    the last RESTART_S, F6 one stream reset on a healthy server, F7 flag off (no /health after start-up, bodies ==
    version 7's), F8 flag off + engine death (version 7's handling: records and log lines == the version-7 module's),
    F9 the TB server refused at start (plain restart after a GPU-memory wait, then version 7 exactly), F10 the restart
    itself fails (given up at once), F11 the deadline (admit_until) arrives while the restarted server is still starting.
  5 builder identity (scratch builds): INLINE_COMMIT unset / 0 / '' + version 7's qwen_phase.py = the version-7
    notebook byte for byte; ROUTE_ORDER=r1 + ROWS8=1 carry no TB trace; INLINE_COMMIT=1 adds only the holder cell (it
    writes the patched sha) and the two flags.
Run: python v8_tests/test_v73_inline.py
"""
import asyncio, contextlib, hashlib, io, json, os, shutil, socket, subprocess, sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

qp7 = C.load(C.QP_V7, "qp7_tb")
qp = C.load(C.QP_V8, "qp8_tb")
ch, sol, nv, rf = C.eval2()
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.TOKDIR)
OI = C.ROOT + "/work_2026-10-27/forge/outside-in"
PATCHED = OI + "/thinking_budget_state_patched.py"
UPSTREAM = OI + "/vllm_src/vllm_v1_sample_thinking_budget_state.py"
MOCK_TB = os.path.dirname(os.path.abspath(__file__)) + "/mock_vllm_tb.py"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
TB_IDS = tok(qp.TB_PHRASE, add_special_tokens=False)["input_ids"]
NTB = len(TB_IDS)
CLOSE = tok.convert_tokens_to_ids("</think>")
qp.WD_TICK, qp.WD_HEALTH_S, qp.RESTART_POLL = 1, 2, 0.5


def fake_sp(d, holder=UPSTREAM):
    sp = os.path.join(d, "site-packages")
    s = os.path.join(sp, "vllm", "v1", "sample")
    os.makedirs(os.path.join(s, "__pycache__"))
    shutil.copy(holder, os.path.join(s, "thinking_budget_state.py"))
    open(os.path.join(s, "__pycache__", "thinking_budget_state.cpython-312.pyc"), "wb").write(b"stale")
    open(os.path.join(s, "__pycache__", "sampler.cpython-312.pyc"), "wb").write(b"keep")
    return sp


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a)
    return r, buf.getvalue()


# ================================================================ 1 install / restore
C.check("constants: TB_PATCHED_SHA = the patched file, TB_UPSTREAM_SHA = v0.27.1's holder, TB_PHRASE = FORCE_COMMIT "
        "minus its blank line (20 ids ending in '</think>')",
        qp.TB_PATCHED_SHA == sha(PATCHED) and qp.TB_UPSTREAM_SHA == sha(UPSTREAM) and NTB == 20 and TB_IDS[-1] == CLOSE
        and qp.TB_PHRASE + "\n\n" == qp.FORCE_COMMIT, (NTB, TB_IDS[-1]))
with tempfile.TemporaryDirectory() as td:
    sp = fake_sp(os.path.join(td, "a"))
    H = qp._tb_holder(sp)
    pyc = os.path.join(os.path.dirname(H), "__pycache__")
    bad = os.path.join(td, "trunc.py")
    open(bad, "wb").write(open(PATCHED, "rb").read()[:-200])
    ok, out = quiet(qp.install_tb_patch, sp, bad)
    C.check("install refuses a patched source with the wrong sha (a truncated cell): venv file untouched, no .orig",
            ok is False and sha(H) == qp.TB_UPSTREAM_SHA and not os.path.exists(H + ".orig")
            and "is not the patched holder" in out, out.strip()[-160:])
    sp2 = os.path.join(td, "b")
    mod = os.path.join(td, "mod.py")
    open(mod, "wb").write(open(UPSTREAM, "rb").read() + b"\n# another vLLM\n")
    sp2 = fake_sp(sp2, mod)
    ok, out = quiet(qp.install_tb_patch, sp2, PATCHED)
    C.check("install refuses a venv holder that is not v0.27.1's: file untouched, no .orig",
            ok is False and sha(qp._tb_holder(sp2)) == sha(mod) and not os.path.exists(qp._tb_holder(sp2) + ".orig")
            and "not vLLM v0.27.1's" in out, out.strip()[-160:])
    ok, out = quiet(qp.install_tb_patch, sp, PATCHED)
    C.check("install over v0.27.1's file: patched sha in place, .orig = v0.27.1, the holder's stale .pyc removed, other "
            ".pyc kept", ok is True and sha(H) == qp.TB_PATCHED_SHA and sha(H + ".orig") == qp.TB_UPSTREAM_SHA
            and sorted(os.listdir(pyc)) == ["sampler.cpython-312.pyc"], sorted(os.listdir(pyc)))
    ok2, _ = quiet(qp.install_tb_patch, sp, PATCHED)
    C.check("install is idempotent (patched + .orig in place -> True, nothing changed)", ok2 is True
            and sha(H) == qp.TB_PATCHED_SHA)
    r1, r2 = qp.restore_tb_patch(sp), qp.restore_tb_patch(sp)
    C.check("restore round-trips to v0.27.1's file (twice: the second is a no-op)", r1 and r2 and sha(H) == qp.TB_UPSTREAM_SHA)
    os.remove(H + ".orig")
    shutil.copy(PATCHED, H)
    ok, out = quiet(qp.install_tb_patch, sp, PATCHED)
    C.check("patched file without its .orig (unknown origin): refused, restore cannot vouch for it", ok is False
            and qp.restore_tb_patch(sp) is False, out.strip()[-120:])
    C.check("vllm_site_packages raises on this laptop (no vLLM): main() turns that into 'OFF', see T8",
            not __import__("importlib.util").util.find_spec("vllm"))


# ================================================================ 2 classify_tb + guard (no server)
def runner(**kw):
    a = types.SimpleNamespace(**dict(dict(inline_commit=True, max_model_len=81920, answer_cap=100, seq_rate_prior=15.0,
                                          tb_guard=3, url="http://127.0.0.1:9", abort_at=0), **kw))
    run = qp.Runner(a, tok, ch, {}, None)
    run.calls = []

    async def fake_commit(prompt, st, budget, key=None, via="stage2"):
        run.calls.append((st["text"], via))
        return st["text"] + "<c>[[9]]", 7
    run.commit = fake_commit
    return run


TH = tok(" ok" * 3000, add_special_tokens=False)["input_ids"]
ANS = tok("\n\nThe answer:\n[[6, 6], [6, 6]]", add_special_tokens=False)["input_ids"]
CAP, P0 = 1000, 999


def classify(ids, fin, no_ids=False, run=None):
    run = run or runner()
    st = {"text": tok.decode(ids), "tokens": len(ids), "p0": P0}
    if not no_ids:
        st["ids"] = list(ids)
    rec = {}
    text, out = quiet(lambda: asyncio.run(run.classify_tb("k_0", "P", CAP, st, rec, fin)))
    return rec, st, run, text


cases = [
    ("natural: '</think>' before p0, everything within cap, stop", TH[:300] + [CLOSE] + ANS, "stop",
     dict(mode="natural"), 0),
    ("natural close at p0 - 1 is still natural", TH[:P0 - 1] + [CLOSE], "stop", dict(mode="natural"), 0),
    ("stopped while thinking before p0 (no '</think>'): natural, as version 7", TH[:500], "stop", dict(mode="natural"), 0),
    ("natural close, answer past cap, stop: continued, final (stage1 cap, stage2 the rest), no commit",
     TH[:300] + [CLOSE] + TH[:800], "stop", dict(mode="continued", stage1=CAP, stage2=1101 - CAP), 0),
    ("natural close, answer cut by max_tokens: continued, final, no commit", TH[:300] + [CLOSE] + TH[:900], "length",
     dict(mode="continued", stage1=CAP, stage2=1201 - CAP), 0),
    ("phrase exactly at p0: forced, tb_exact, stage1 p0 + 20, stage2 the answer, no commit", TH[:P0] + TB_IDS + ANS,
     "stop", dict(mode="forced", tb_exact=True, tb_p0=P0, stage1=P0 + NTB, stage2=len(ANS)), 0),
    ("phrase at p0, answer cut (length): forced, final", TH[:P0] + TB_IDS + TH[:50], "length",
     dict(mode="forced", tb_exact=True, stage2=50), 0),
    ("phrase at p0 + 1: fallback (two-stage commit on the trace cut at p0)", TH[:P0 + 1] + TB_IDS + ANS, "stop",
     dict(mode="forced", tb_exact=False, tb_fallback=True, stage2=7), 1),
    ("phrase at p0 - 1: fallback", TH[:P0 - 1] + TB_IDS + ANS, "stop", dict(mode="forced", tb_fallback=True), 1),
    ("no '</think>' at all, finish length (no_end): fallback", TH[:CAP + NTB + 100], "length",
     dict(mode="forced", tb_fallback=True, tb_first=None), 1),
    ("no '</think>', stopped between p0 and cap: fallback (the server should have forced)", TH[:CAP], "stop",
     dict(mode="forced", tb_fallback=True), 1),
    ("phrase without its '</think>' (truncated phrase): fallback", TH[:P0] + TB_IDS[:-1] + ANS, "stop",
     dict(mode="forced", tb_fallback=True), 1),
    ("request cut by max_tokens inside the phrase (finish length, no '</think>'): fallback from the trace cut at p0",
     TH[:P0] + TB_IDS[:10], "length", dict(mode="forced", tb_fallback=True, tb_first=None), 1),
    ("phrase restarted after a preemption (stock holder: 7 phrase ids, then the whole phrase): fallback cut at p0",
     TH[:P0] + TB_IDS[:7] + TB_IDS + ANS, "stop", dict(mode="forced", tb_fallback=True, tb_first=P0 + 7 + NTB - 1), 1),
]
for name, ids, fin, want, n_commit in cases:
    rec, st, run, text = classify(ids, fin)
    got = {k: rec.get(k, "-") for k in want}
    cut_ok = all(c[0] == tok.decode(ids[:P0]) and c[1] == "tb_fallback" for c in run.calls)
    C.check("classify: " + name, got == want and len(run.calls) == n_commit and cut_ok
            and (n_commit == 0 or text.endswith("<c>[[9]]")), (got, len(run.calls)))
rec, st, run, _ = classify(TH[:P0] + TB_IDS + ANS, "stop", no_ids=True)
C.check("classify: no token_ids from the server -> re-tokenized text, exact here", rec.get("tb_ids") == "retokenized"
        and rec.get("mode") == "forced" and rec.get("tb_exact") is True, rec)
# failure lens: the server's phrase forced >= 20 tokens EARLY ends before p0, so its '</think>' looks like the model's own
# close; it must fall back (never 'natural' / 'continued': the guard and the A3 rule would never see it), cut where the
# phrase starts, and count as a guard miss
for name, ids, fin in (("phrase forced 40 early, all within cap (looked 'natural')", TH[:P0 - 40] + TB_IDS + ANS, "stop"),
                       ("phrase forced 25 early, answer past cap (looked 'continued')", TH[:P0 - 25] + TB_IDS + TH[:300],
                        "stop"),
                       ("phrase forced 25 early, cut by max_tokens", TH[:P0 - 25] + TB_IDS + TH[:900], "length")):
    k = ids.index(TB_IDS[0], P0 - 45)
    rec, st, run, text = classify(ids, fin)
    C.check("classify: " + name + ": fallback from the thinking before the phrase, guard miss",
            rec.get("mode") == "forced" and rec.get("tb_fallback") is True and rec.get("tb_first") == k + NTB - 1
            and run.calls == [(tok.decode(ids[:k]), "tb_fallback")] and run.tb["fallback"] == 1 and run.tb["on"] is False
            and text.endswith("<c>[[9]]"), (rec, run.calls[:1] and len(run.calls[0][0]), run.tb))
rec, st, run, _ = classify(TH[:300] + tok("\n\nI am sure now.\n", add_special_tokens=False)["input_ids"] + [CLOSE] + ANS,
                           "stop")
C.check("classify: a natural close after other words is still natural (only the exact phrase counts as forced)",
        rec.get("mode") == "natural" and not run.calls and run.tb["forced"] == 0, rec)


def guard(seq, g=3):
    run = runner(tb_guard=g)
    out = quiet(lambda: [run.tb_check(x) for x in seq])[1]
    return run.tb, out


tb, out = guard([True, True, True, False, False])
C.check("guard: 3 exact -> 'guard passed', later misses only fall back (TB stays on)",
        tb == {"on": True, "forced": 5, "exact": 3, "fallback": 2} and "guard passed (3/3" in out and "OFF" not in out, (tb, out))
tb, out = guard([True, False, True])
C.check("guard: a miss among the first 3 -> TB off for every new request, no 'passed'",
        tb["on"] is False and "forced record 2 has no phrase at the budget" in out and "passed" not in out, out)
tb, out = guard([False])
C.check("guard: the very first forced record missing -> off", tb["on"] is False and tb["fallback"] == 1)

# ================================================================ 3 main() against the in-process TB FakeServer
srv = C.FakeServer(ch)
PROSE = "Let me compare the examples once more and look at what moves where. "
_pc = {}


def prose(n):
    if n not in _pc:
        out = ""
        while C.ntok(out) < n:
            out += PROSE
        _pc[n] = out
    return _pc[n]


BEHAV, PROBE = {}, {}


def is_probe(ent):
    b = ent["body"]
    return b.get("thinking_token_budget") == qp.TB_PROBE_BUDGET and ent["max_tokens"] == qp.TB_PROBE_BUDGET + NTB + 256


def script(server, ent):
    if ent["kind"] != "direct":
        return None
    if is_probe(ent):
        return dict({"length": True}, **PROBE)
    b = BEHAV.get(ent["id"], "natural")
    if ent["stage"] == "commit":
        if BEHAV.get("_die_on_commit"):  # T11: the engine dies at the first commit request (the deadline sweep's)
            server.dead = "exit"
        return {"text": "[[5, 5], [5, 5]]", "finish": "stop"}
    bud = ent["body"].get("thinking_token_budget") or 0
    return {"natural": {"text": prose(120) + "\n</think>\n\nThe answer:\n[[1, 2], [3, 4]]", "finish": "stop"},
            "length": {"length": True}, "shift1": {"length": True, "tb_shift": 1},
            "length_slow": {"length": True, "chunk_delay": 0.1},
            "drop": {"length": True, "tb_drop": True},
            "closed_long": {"text": prose(60) + "\n</think>\n\n" + prose(3000) + "\n[[7, 7]]", "finish": "stop"},
            "stall": {"stall": prose(90)}, "early": {"length": True, "tb_shift": -40},
            "stall_phrase": {"stall": prose(900), "tb_cut": bud - 1 + 5},
            "stall_answer": {"stall": prose(900), "tb_cut": bud - 1 + NTB + 4}}[b]


srv.script = script
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
votes = {k: rf[k]["top_votes"] for k in keys_all if rf[k]["top_votes"] > 0}
routed = qp.route(ch, votes, 3, tok)
Q12 = [k for k, _, _ in routed[:12]]
PROBE_KEY = min(routed[:12], key=lambda q: q[2])[0]
print("first routed:", Q12, "probe key:", PROBE_KEY)


def one(mod, argv, td, tag, holder=UPSTREAM, behav=None, knobs=None, probe=None):
    d = os.path.join(td, tag)
    os.makedirs(d)
    shutil.copy(C.NVARC, os.path.join(d, "submission.json"))
    C.write_dumps(os.path.join(d, "dumps"), keys_all, nv, rf)
    sp = fake_sp(d, holder)
    qp.vllm_site_packages = lambda: sp
    srv.reset()
    for k, v in (knobs or {}).items():
        setattr(srv, k, v)
    BEHAV.clear()
    BEHAV.update(behav or {})
    PROBE.clear()
    PROBE.update(probe or {})
    out = C.run_main(mod, ["--submission", os.path.join(d, "submission.json"), "--tasks", C.CH, "--dumps",
                           os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--no-server", "--url", srv.url,
                           "--records", os.path.join(d, "rec.jsonl"), "--server-log", os.path.join(d, "server.log"),
                           "--min-start", "0"] + [str(x) for x in argv])
    p = os.path.join(d, "rec.jsonl")
    recs = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    return out, recs, json.load(open(os.path.join(d, "submission.json"))), list(srv.log), sp


def end(s):
    return ["--end-time", time.time() + s]


TBA = ["--inline-commit", "--tb-patch", PATCHED]
rk = lambda recs: {r["key"]: r for r in recs}  # noqa: E731
st1 = lambda L, probe=False: [e for e in L if e["kind"] == "direct" and e["stage"] == "think" and is_probe(e) == probe]  # noqa: E731
com = lambda L: [e for e in L if e["kind"] == "direct" and e["stage"] == "commit"]  # noqa: E731
strip_rec = lambda recs: sorted(json.dumps({k: v for k, v in r.items() if k != "seconds"}, sort_keys=True) for r in recs)  # noqa: E731
bodies = lambda L: sorted((e["id"], e["stage"], json.dumps(e["body"], sort_keys=True)) for e in L if not is_probe(e))  # noqa: E731


def logset(out, drop=()):
    import re
    total = sum(int(m) for m in re.findall(r"(\d+) attempts changed", out))
    return sorted([re.sub(r"\d+ attempts changed", "<n> attempts changed", l) for l in C.norm_log(out)
                   if not l.startswith("merged ") and not any(x in l for x in drop)] + [f"total attempts changed {total}"])


class AioProbe:
    """Stand-in for a qwen_phase module's `asyncio` (identity lens, T0): records every asyncio.wait timeout and
    asyncio.sleep delay of a run (the main loop's tick), delegates everything else to asyncio."""
    def __init__(self):
        self.waits, self.sleeps = [], []

    def __getattr__(self, name):
        return getattr(asyncio, name)

    def wait(self, fs, *a, **k):
        self.waits.append(k.get("timeout"))
        return asyncio.wait(fs, *a, **k)

    def sleep(self, d, *a, **k):
        self.sleeps.append(d)
        return asyncio.sleep(d, *a, **k)


@contextlib.contextmanager
def aio_probe(mod):
    p, real = AioProbe(), mod.asyncio
    mod.asyncio = p
    try:
        yield p
    finally:
        mod.asyncio = real


BASE = ["--max-outputs", 12, "--think-cap", 1500]
MIX = dict(zip(Q12, ["natural", "length", "closed_long", "natural", "length", "natural", "length", "natural",
                     "closed_long", "natural", "length", "natural"]))
with tempfile.TemporaryDirectory() as td:
    # T0: flag off == version 7
    with aio_probe(qp7) as p7:
        r7 = one(qp7, end(3 * 3600) + BASE, td, "T0v7", behav=MIX)
    with aio_probe(qp) as p8:
        r8 = one(qp, end(3 * 3600) + BASE, td, "T0v8", behav=MIX)
    C.check("T0 flag off: request bodies, records, submission and log lines == version 7",
            bodies(r7[3]) == bodies(r8[3]) and strip_rec(r7[1]) == strip_rec(r8[1]) and r7[2] == r8[2]
            and logset(r7[0]) == logset(r8[0]) and not any("thinking_token_budget" in e["body"] for e in r8[3])
            and "inline commit" not in r8[0] and not srv.health_log, (len(r7[3]), len(r8[3])))
    C.check("T0 flag off: the main loop ticks as version 7's (every asyncio.wait timeout 30 s, no watchdog sleep)",
            set(p7.waits) == set(p8.waits) == {30} and p7.sleeps == p8.sleeps == [],
            (sorted(set(p7.waits)), sorted(set(p8.waits)), p7.sleeps[:3], p8.sleeps[:3]))

    # T1: TB on. WD_TICK 0.05 s for this run only: the whole T1 client loop can finish inside the 1 s tick (10-28: ~1 s
    # on Python 3.12), and then no /health check falls in it, so the watchdog check below failed on timing alone
    wd_tick, qp.WD_TICK = qp.WD_TICK, 0.05
    try:
        o, R, S, L, sp = one(qp, end(3 * 3600) + BASE + TBA, td, "T1", behav=MIX)
    finally:
        qp.WD_TICK = wd_tick
    R1 = rk(R)
    v7b = {e["id"]: e["body"] for e in st1(r7[3])}
    tbb = {e["id"]: e["body"] for e in st1(L)}
    okb = all(b["thinking_token_budget"] == R1[k]["cap"] and b["return_token_ids"] is True
              and b["max_tokens"] == R1[k]["cap"] + NTB + 6144
              and {x: y for x, y in b.items() if x not in ("thinking_token_budget", "return_token_ids", "max_tokens")}
              == {x: y for x, y in v7b[k].items() if x != "max_tokens"} and v7b[k]["max_tokens"] == R1[k]["cap"]
              for k, b in tbb.items())
    C.check("T1: 'inline commit: ON'; every stage-1 body = version 7's + thinking_token_budget (= the record's cap), "
            "return_token_ids, max_tokens = cap + 20 + answer_cap", "inline commit: ON" in o and okb
            and sorted(tbb) == sorted(Q12), sorted(tbb)[:3])
    pr = st1(L, probe=True)
    C.check("T1: PROBE_TB OK on the shortest routed prompt (budget 512, max_tokens 512 + 20 + 256)",
            len(pr) == 1 and pr[0]["id"] == PROBE_KEY and "PROBE_TB OK" in o, [l for l in o.splitlines() if "PROBE_TB" in l])
    want = {"natural": "natural", "length": "forced", "closed_long": "continued"}
    C.check("T1: modes natural / forced (exact, at p0 = cap - 1) / continued; no stage-2 request at all",
            all(R1[k]["mode"] == want[b] for k, b in MIX.items()) and not com(L)
            and all(R1[k].get("tb_exact") is True and R1[k]["tb_p0"] == R1[k]["cap"] - 1 for k, b in MIX.items()
                    if b == "length") and all(R1[k]["tb"] is True for k in Q12),
            {k: R1[k]["mode"] for k in Q12})
    C.check("T1: forced records: stage1 = p0 + 20, stage2 = the answer's tokens > 0; continued: stage1 = cap",
            all(R1[k]["stage1"] == R1[k]["tb_p0"] + NTB and R1[k]["stage2"] > 0 for k, b in MIX.items() if b == "length")
            and all(R1[k]["stage1"] == R1[k]["cap"] and R1[k]["stage2"] > 0 for k, b in MIX.items() if b == "closed_long"))
    C.check("T1: the forced answers (the in-stream answer [[6, 6], [6, 6]]) and the continued ones ([[7, 7]]) parsed",
            all(R1[k]["parsed"] for k in Q12))
    C.check("T1: guard passed, final line 'forced 4, exact 4, fallbacks 0, guard on; watchdog: 0 lost streams, 0 restarts'",
            "guard passed (3/3 forced records exact)" in o and "inline commit: forced 4, exact 4, fallbacks 0, guard on; "
            "watchdog: 0 lost streams, 0 restarts" in o, [l for l in o.splitlines() if "inline commit" in l])
    C.check("T1: the watchdog polled /health (TB on), the holder was installed into the fake venv",
            len(srv.health_log) >= 1 and sha(qp._tb_holder(sp)) == qp.TB_PATCHED_SHA, len(srv.health_log))

    # T2: guard (concurrency 1: the probe, then the queue in order); forced record 1 misplaced
    q = [k for k in Q12 if k != PROBE_KEY]
    beh = {q[0]: "natural", q[1]: "shift1", q[2]: "length", q[3]: "length"}
    o, R, S, L, _ = one(qp, end(3 * 3600) + ["--max-outputs", 12, "--think-cap", 1500, "--concurrency", 1] + TBA, td,
                        "T2", behav=beh)
    R2 = rk(R)
    c = [e for e in com(L) if e["id"] == q[1]]
    s1 = {e["id"]: e for e in st1(L)}
    P = s1[q[1]]["prompt"]
    cut = tok.decode(s1[q[1]]["sent_ids"][:R2[q[1]]["tb_p0"]])
    C.check("T2: misplaced phrase on forced record 1 -> its fallback commit = prompt + the trace cut at p0 + FORCE_COMMIT",
            len(c) == 1 and c[0]["prompt"] == P + cut + qp.FORCE_COMMIT and R2[q[1]].get("tb_fallback") is True
            and R2[q[1]]["mode"] == "forced" and R2[q[1]]["stage2"] > 0, R2[q[1]])
    C.check("T2: TB off after it ('forced record 1 has no phrase'), every later stage-1 request without a budget",
            "forced record 1 has no phrase at the budget" in o and all("thinking_token_budget" not in s1[k]["body"]
                                                                        for k in q[2:]) and R2[q[2]]["tb"] is False
            and R2[q[2]]["mode"] == "forced" and "stage2" in R2[q[2]] and "guard on" not in o,
            [l for l in o.splitlines() if "inline commit" in l])

    # T3: a no_end record after the guard passed: fallback for that record only
    beh = {q[0]: "length", q[1]: "length", q[2]: "length", q[3]: "drop", q[4]: "length"}
    o, R, S, L, _ = one(qp, end(3 * 3600) + ["--max-outputs", 12, "--think-cap", 1500, "--concurrency", 1] + TBA, td,
                        "T3", behav=beh)
    R3 = rk(R)
    s1 = {e["id"]: e for e in st1(L)}
    c = [e for e in com(L) if e["id"] == q[3]]
    C.check("T3: no_end (no phrase, finish length) after the guard: two-stage fallback from the trace cut at p0, TB stays "
            "on (the next request still budgeted, exact)", len(c) == 1 and c[0]["prompt"].endswith(qp.FORCE_COMMIT)
            and R3[q[3]].get("tb_fallback") and R3[q[3]]["tb_first"] is None
            and "thinking_token_budget" in s1[q[4]]["body"] and R3[q[4]].get("tb_exact") is True
            and "inline commit: forced 5, exact 4, fallbacks 1, guard on" in o,
            [l for l in o.splitlines() if "inline commit" in l])

    # T4: HTTP 400 on a budgeted request
    beh = {q[0]: "length", q[1]: "length", q[2]: "length"}
    o, R, S, L, _ = one(qp, end(3 * 3600) + ["--max-outputs", 12, "--think-cap", 1500, "--concurrency", 1] + TBA, td,
                        "T4", behav=beh, knobs={"tb_reject_keys": {q[1]: 400}})
    R4 = rk(R)
    e1 = [e for e in L if e["id"] == q[1] and e["stage"] == "think"]
    C.check("T4: HTTP 400 on a budgeted request -> TB off, the key redone at once as version 7 (no budget), its record "
            "complete; later requests without a budget",
            [e["status"] for e in e1] == [400, 200] and "thinking_token_budget" not in e1[1]["body"]
            and e1[1]["max_tokens"] == R4[q[1]]["cap"] and R4[q[1]]["tb"] is False and "HTTP 400" in R4[q[1]]["tb_http"]
            and R4[q[1]]["mode"] == "forced" and R4[q[1]]["parsed"] and "error" not in R4[q[1]]
            and "inline commit OFF for every new request (HTTP 400 on a budgeted request" in o
            and all("thinking_token_budget" not in e["body"] for e in st1(L) if e["id"] not in (PROBE_KEY, q[0], q[1])),
            ([(e["status"], e["max_tokens"]) for e in e1], R4[q[1]], [l for l in o.splitlines() if "inline" in l],
             [e["id"] for e in st1(L) if "thinking_token_budget" in e["body"]]))

    # T5: late caps become per-request budgets
    beh = {k: "length" for k in Q12}
    o, R, S, L, _ = one(qp, end(300) + ["--max-outputs", 6, "--think-cap", 61440, "--sweep-margin", 60,
                                         "--admit-margin", 0] + TBA, td, "T5", behav=beh)
    R5 = rk(R)
    s1 = st1(L)
    C.check("T5: late admissions: budget = the record's time-limited cap (< --think-cap), max_tokens = cap + 20 + 6144, "
            "phrase at cap - 1", len(s1) == 6 and all(e["body"]["thinking_token_budget"] == R5[e["id"]]["cap"] < 61440
                                                       and 1500 < R5[e["id"]]["cap"] < 2400
                                                       and e["max_tokens"] == R5[e["id"]]["cap"] + NTB + 6144
                                                       and R5[e["id"]]["tb_p0"] == R5[e["id"]]["cap"] - 1
                                                       and R5[e["id"]]["tb_exact"] for e in s1),
            [(R5[e["id"]]["cap"], e["body"]["thinking_token_budget"]) for e in s1])

    # T6: deadline sweep of TB traces (sweep_at 15 s in: cap 512)
    stl = [k for k in Q12 if k != PROBE_KEY][:3]
    beh = dict(zip(stl, ["stall", "stall_phrase", "stall_answer"]))
    o, R, S, L, _ = one(qp, end(40) + ["--max-outputs", 8, "--sweep-margin", 25, "--admit-margin", 0] + TBA, td, "T6",
                        behav=beh)
    R6 = rk(R)
    s1 = {e["id"]: e for e in st1(L)}
    cm = {e["id"]: e["prompt"] for e in com(L)}
    a, b_, c_ = stl
    pa, pb, pc = s1[a]["prompt"], s1[b_]["prompt"], s1[c_]["prompt"]
    C.check("T6: 3 TB traces swept: thinking -> prompt + trace + FORCE_COMMIT; inside the phrase -> cut back to p0 + "
            "FORCE_COMMIT; inside the answer -> continued (prompt + phrase + partial answer, no FORCE_COMMIT)",
            all(R6[k]["mode"] == "swept" for k in stl)
            and cm.get(a) == pa + s1[a]["sent"] + qp.FORCE_COMMIT
            and cm.get(b_) == pb + tok.decode(s1[b_]["sent_ids"][:R6[b_]["cap"] - 1]) + qp.FORCE_COMMIT
            and cm.get(c_) == pc + s1[c_]["sent"] and s1[c_]["sent"].endswith(tok.decode(s1[c_]["sent_ids"][-4:]))
            and "</think>" in s1[c_]["sent"] and not cm[c_].endswith(qp.FORCE_COMMIT),
            {k: (R6[k].get("mode"), repr(cm.get(k, "")[-60:])) for k in stl})

    # T7: PROBE_TB FAIL -> version 7 for every request
    beh = {k: MIX[k] for k in Q12}
    o, R, S, L, _ = one(qp, end(3 * 3600) + BASE + ["--concurrency", 1] + TBA, td, "T7", behav=beh, probe={"tb_shift": 1})
    r7c = one(qp7, end(3 * 3600) + BASE + ["--concurrency", 1], td, "T7v7", behav=beh)
    C.check("T7: PROBE_TB FAIL (phrase misplaced) -> TB off before any routed request: bodies == version 7's, records "
            "== version 7's + tb False", "PROBE_TB FAIL" in o and bodies(L) == bodies(r7c[3]) and strip_rec(
                [{k: v for k, v in r.items() if k != "tb"} for r in R]) == strip_rec(r7c[1])
            and all(r["tb"] is False for r in R) and S == r7c[2], [l for l in o.splitlines() if "PROBE_TB" in l])

    # T8: sha-check refusal end to end
    mod = os.path.join(td, "mod.py")
    open(mod, "wb").write(open(UPSTREAM, "rb").read() + b"\n# another vLLM\n")
    o, R, S, L, sp = one(qp, end(3 * 3600) + BASE + TBA, td, "T8", holder=mod, behav=MIX)
    C.check("T8: venv holder not v0.27.1's -> 'inline commit: OFF (patched holder not installed...)', then version 7 "
            "exactly (bodies, records, submission, log lines), no /health polling, venv file untouched",
            "inline commit: OFF (patched holder not installed; version 7 commit)" in o
            and bodies(L) == bodies(r7[3]) and strip_rec(R) == strip_rec(r7[1]) and S == r7[2]
            and logset(o, drop=("inline commit",)) == logset(r7[0]) and not srv.health_log
            and sha(qp._tb_holder(sp)) == sha(mod), [l for l in o.splitlines() if "inline" in l])
    o2 = one(qp, end(3 * 3600) + BASE + TBA, td, "T8b", behav=MIX)[0]
    C.check("T8b: (control) the same run with v0.27.1's holder is ON", "inline commit: ON" in o2)

    # T9: no token_ids from the server
    beh = {k: "length" for k in Q12}
    o, R, S, L, _ = one(qp, end(3 * 3600) + BASE + ["--concurrency", 2] + TBA, td, "T9", behav=beh,
                        knobs={"tb_no_ids": True})
    R9 = [r for r in R if r.get("tb")]
    C.check("T9: no token_ids -> PROBE_TB FAIL, TB off; the budgeted record in flight meanwhile classified on "
            "re-tokenized ids", "PROBE_TB FAIL" in o and len(R9) >= 1 and all(r.get("tb_ids") == "retokenized"
                                                                              and r["mode"] == "forced" for r in R9)
            and all("thinking_token_budget" not in e["body"] for e in st1(L) if e["id"] not in {r["key"] for r in R9}),
            [(r["key"], r.get("mode"), r.get("tb_exact")) for r in R9])

    # T10: the guard flips while two budgeted requests are still in flight (concurrency 4 = the probe + 3): the misplaced
    # record falls back, the two in flight keep their budget and are classified by position (exact, no stage 2), every
    # stage-1 request sent after the flip carries no budget (a slow probe holds its slot, so the next admission waits for
    # the misplaced record's task: no admission can race the flip)
    beh = {k: "natural" for k in Q12[:8]}
    beh.update({Q12[0]: "shift1", Q12[1]: "length_slow", Q12[2]: "length_slow"})
    o, R, S, L, _ = one(qp, end(3 * 3600) + ["--max-outputs", 8, "--think-cap", 1500, "--concurrency", 4] + TBA, td,
                        "T10", behav=beh, probe={"chunk_delay": 0.2})
    R10 = rk(R)
    t_off = min((e["t"] for e in com(L) if e["id"] == Q12[0]), default=None)
    s1 = {e["id"]: e for e in st1(L)}
    after = [e for e in st1(L) if t_off is not None and e["t"] > t_off]
    C.check("T10: guard flip with budgeted requests in flight: the misplaced one falls back, the two in flight finish "
            "forced exact (no stage 2), every later stage-1 request without a budget; 'forced 3, exact 2, fallbacks 1, "
            "guard off'", t_off is not None and R10[Q12[0]].get("tb_fallback") is True
            and all(R10[k]["tb"] is True and R10[k].get("tb_exact") is True and R10[k]["mode"] == "forced"
                    and s1[k]["t"] < t_off and R10[k]["seconds"] > t_off - s1[k]["t"]
                    and not any(e["id"] == k for e in com(L)) for k in Q12[1:3])
            and after and all("thinking_token_budget" not in e["body"] and R10[e["id"]]["tb"] is False for e in after)
            and "inline commit: forced 3, exact 2, fallbacks 1, guard off" in o and sorted(R10) == sorted(Q12[:8]),
            ({k: (R10.get(k, {}).get("mode"), R10.get(k, {}).get("tb_exact")) for k in Q12[:3]}, len(after),
             [l for l in o.splitlines() if "inline commit" in l]))

    # T11: the engine dies during the deadline sweep (its first commit). The watchdog is off there, as in version 7: the
    # sweep's commits become error records (or unparsed), NVARC's attempts stay, no restart, main() ends normally
    stl = [k for k in Q12 if k != PROBE_KEY][:3]
    beh = dict(zip(stl, ["stall", "stall_phrase", "stall_answer"]), _die_on_commit=True)
    o, R, S, L, _ = one(qp, end(40) + ["--max-outputs", 8, "--sweep-margin", 25, "--admit-margin", 0] + TBA, td, "T11",
                        behav=beh)
    R11 = rk(R)
    nvs = json.load(open(C.NVARC))
    kept = all(S[k.rsplit("_", 1)[0]][int(k.rsplit("_", 1)[1])] == nvs[k.rsplit("_", 1)[0]][int(k.rsplit("_", 1)[1])]
               for k in keys_all if not R11.get(k, {}).get("parsed"))
    C.check("T11: engine death during the sweep: 'sweep: force-committing 3', the 3 swept keys end as error / unparsed "
            "records (never natural), no ENGINE_DEATH / restart, final merge, NVARC kept where unanswered, no exception",
            "sweep: force-committing 3 in-flight traces" in o and srv.dead == "exit" and "ENGINE" not in o
            and all(k in R11 and (R11[k].get("error", "").startswith("sweep ") or not R11[k].get("parsed"))
                    and R11[k].get("mode") != "natural" for k in stl)
            and "final merge:" in o and "FAILED" not in o and o.splitlines()[-1].endswith("done") and kept,
            ({k: (R11.get(k, {}).get("mode"), R11.get(k, {}).get("error", "")[:60]) for k in stl},
             [l for l in o.splitlines() if "sweep" in l or "ENGINE" in l]))

    # T7b: the server forces the probe's phrase 40 tokens early (it ends before p0, like a natural close): PROBE_TB FAIL
    # (not SKIP), TB off before any routed request, then version 7 exactly (T7's version-7 run, same arguments)
    o, R, S, L, _ = one(qp, end(3 * 3600) + BASE + ["--concurrency", 1] + TBA, td, "T7b",
                        behav={k: MIX[k] for k in Q12}, probe={"tb_shift": -40})
    C.check("T7b: probe phrase forced 40 tokens early -> 'PROBE_TB FAIL' (no SKIP), then bodies / records / submission "
            "== version 7's", "PROBE_TB FAIL" in o and "PROBE_TB SKIP" not in o and bodies(L) == bodies(r7c[3])
            and strip_rec([{k: v for k, v in r.items() if k != "tb"} for r in R]) == strip_rec(r7c[1]) and S == r7c[2],
            [l for l in o.splitlines() if "PROBE_TB" in l])

    # T12: the A3 merge rule sees TB records (--route-votes 4 routes NVARC's 3-vote outputs; their attempt_2 may be
    # replaced only by a 'natural' Qwen answer). On the 3-vote keys: natural, forced exact, continued, and a phrase forced
    # 40 tokens early (its '</think>' before p0 looks like a natural close): only the natural ones change attempt_2
    v3 = [k for k in keys_all if rf[k]["top_votes"] == 3]
    t12 = os.path.join(td, "t12_tasks.json")
    json.dump({t: ch[t] for t in sorted({k.rsplit("_", 1)[0] for k in v3})}, open(t12, "w"))
    b12 = dict(zip(v3, ["natural", "length", "closed_long", "early"] * 3))
    o, R, S, L, _ = one(qp, end(3 * 3600) + ["--think-cap", 1500, "--route-votes", 4, "--tasks", t12] + TBA, td, "T12",
                        behav=b12)
    R12 = rk(R)
    nvs = json.load(open(C.NVARC))
    at = lambda sub, k: sub[k.rsplit("_", 1)[0]][int(k.rsplit("_", 1)[1])]  # noqa: E731
    s1 = {e["id"]: e for e in st1(L)}
    early = [k for k in v3 if b12[k] == "early"]
    cm = {e["id"]: e["prompt"] for e in com(L)}
    early_ok = all(R12[k]["mode"] == "forced" and R12[k].get("tb_fallback") is True and k in cm
                   and cm[k] == s1[k]["prompt"] + tok.decode(s1[k]["sent_ids"][:R12[k]["tb_p0"] - 40]) + qp.FORCE_COMMIT
                   for k in early)
    a3_ok = all((at(S, k)["attempt_2"] == [[1, 2], [3, 4]]) if R12[k]["mode"] == "natural" else
                (at(S, k) == at(nvs, k)) for k in v3)
    C.check("T12 A3 + TB: on NVARC's 3-vote outputs only 'natural' Qwen answers replace attempt_2; forced exact, "
            "continued and the early-forced phrase (a fallback, two-stage commit from the thinking before the phrase) "
            "keep NVARC's attempts", len(v3) == 11 and set(R12) >= set(v3) and a3_ok and early_ok
            and {R12[k]["mode"] for k in v3} == {"natural", "forced", "continued"}
            and all(R12[k]["mode"] == {"natural": "natural", "length": "forced", "closed_long": "continued",
                                       "early": "forced"}[b12[k]] for k in v3),
            ({k: (b12[k], R12.get(k, {}).get("mode"), at(S, k) == at(nvs, k)) for k in v3}, early_ok))

    # T13: a server that refuses EVERY budgeted request (the V2-runner shape, HTTP 400), the probe included: PROBE_TB FAIL,
    # TB off, each budgeted request in flight redone at once as version 7's stage 1; the run is version 7's (T0's
    # version-7 run: same arguments and behaviours)
    o, R, S, L, _ = one(qp, end(3 * 3600) + BASE + TBA, td, "T13", behav=MIX,
                        knobs={"tb_reject_keys": {k: 400 for k in keys_all}})
    ok200 = [e for e in L if e["status"] == 200]
    C.check("T13 every budgeted request refused (HTTP 400): PROBE_TB FAIL, TB off, every key redone as version 7 (no "
            "error record); accepted bodies, records (minus tb / tb_http) and submission == version 7's",
            "PROBE_TB FAIL" in o and "inline commit OFF for every new request" in o
            and not any("thinking_token_budget" in e["body"] for e in ok200)
            and bodies(ok200) == bodies(r7[3]) and not any("error" in r for r in R)
            and all(r["tb"] is False for r in R) and sum(1 for r in R if "tb_http" in r) == len(Q12)
            and strip_rec([{k: v for k, v in r.items() if k not in ("tb", "tb_http")} for r in R]) == strip_rec(r7[1])
            and S == r7[2], ([l for l in o.splitlines() if "PROBE_TB" in l or "inline" in l][:4], len(ok200)))


# ================================================================ 4 watchdog fault injection (real subprocesses)
LOGT = []
_real_log = qp.log


def tlog(*a):
    LOGT.append((time.time(), " ".join(str(x) for x in a)))
    _real_log(*a)


qp.log = tlog


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def fault_run(td, tag, mocks, mod=None, restart_s=5, tb=True, n_out=12, extra=()):
    """main() WITHOUT --no-server: the real start_server builds the vLLM command and Popen runs mock_vllm_tb.py instead
    (knobs mocks[i] for the i-th start); nvidia-smi answers 0 MiB; stop_server kills the mock. extra: more qwen_phase
    arguments (argparse keeps the last of a repeated flag)."""
    mod = mod or qp
    d = os.path.join(td, tag)
    os.makedirs(d)
    shutil.copy(C.NVARC, os.path.join(d, "submission.json"))
    C.write_dumps(os.path.join(d, "dumps"), keys_all, nv, rf)
    sp = fake_sp(d)
    qp.vllm_site_packages = lambda: sp
    port = free_port()
    starts, procs = [], []
    real_popen, real_run, real_stop = subprocess.Popen, subprocess.run, mod.stop_server

    def fake_popen(cmd, *a, **k):
        if isinstance(cmd, list) and len(cmd) > 2 and cmd[1] == "serve":
            i = len(starts)
            kn = mocks[i] if i < len(mocks) else {}
            lg = os.path.join(d, f"mock{i}.jsonl")
            starts.append({"cmd": list(cmd), "env": dict(k.get("env") or {}), "holder": sha(qp._tb_holder(sp)),
                           "t": time.time(), "log": lg})
            mc = [sys.executable, MOCK_TB, "--port", str(port), "--log", lg]
            for kk, v in kn.items():
                mc += [f"--{kk.replace('_', '-')}", str(v)]
            p = real_popen(mc, stdout=k.get("stdout"), stderr=k.get("stderr"),
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            procs.append(p)
            return p
        return real_popen(cmd, *a, **k)

    def fake_run(cmd, *a, **k):
        if cmd and cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="0\n0\n0\n0\n", stderr="")
        return real_run(cmd, *a, **k)

    def fake_stop(proc):
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(10)
    subprocess.Popen, subprocess.run, mod.stop_server = fake_popen, fake_run, fake_stop
    qp.RESTART_S = restart_s
    LOGT.clear()
    argv = ["--end-time", time.time() + 600, "--submission", os.path.join(d, "submission.json"), "--tasks", C.CH,
            "--dumps", os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--url", f"http://127.0.0.1:{port}",
            "--port", port, "--records", os.path.join(d, "rec.jsonl"), "--server-log", os.path.join(d, "server.log"),
            "--max-outputs", n_out, "--think-cap", 512, "--answer-cap", 32, "--concurrency", 4, "--sweep-margin", 60,
            "--admit-margin", 30, "--min-start", 0] + (TBA if tb else []) + list(extra)
    t0 = time.time()
    try:
        out = C.run_main(mod, argv)
    finally:
        subprocess.Popen, subprocess.run, mod.stop_server = real_popen, real_run, real_stop
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait(10)
    recs = jl(os.path.join(d, "rec.jsonl"))
    return {"out": out, "recs": recs, "R": rk(recs), "sub": json.load(open(os.path.join(d, "submission.json"))),
            "starts": starts, "mlogs": [jl(s["log"]) for s in starts], "t": time.time() - t0, "d": d,
            "logt": list(LOGT)}


Q12_SET = set(Q12)


def entries(ml):
    """mock log -> request entries with their 'done' flags"""
    ents = {e["i"]: dict(e, done=False) for e in ml if "i" in e and "kind" in e}
    for e in ml:
        if "done" in e and e["done"] in ents:
            ents[e["done"]]["done"] = True
    return list(ents.values())


def submission_ok(sub, R):
    """valid everywhere; NVARC's attempts kept wherever Qwen gave no answer"""
    nvs = json.load(open(C.NVARC))
    valid = all(qp.valid_grid(x.get("attempt_1")) and qp.valid_grid(x.get("attempt_2")) for o in sub.values() for x in o)
    same_shape = {t: len(o) for t, o in sub.items()} == {t: len(o) for t, o in nvs.items()}
    kept = all(sub[k.rsplit("_", 1)[0]][int(k.rsplit("_", 1)[1])] == nvs[k.rsplit("_", 1)[0]][int(k.rsplit("_", 1)[1])]
               for k in keys_all if not (k in R and R[k].get("parsed")))
    return valid and same_shape and kept


def common_restart_checks(tag, F, fault):
    out, R, starts, m0, m1 = F["out"], F["R"], F["starts"], F["mlogs"][0], F["mlogs"][1] if len(F["mlogs"]) > 1 else []
    C.check(f"{tag}: start_server ran twice: TB command then version 7's (no --reasoning-config, no V2-runner env); "
            "holder patched before the 1st start, v0.27.1's before the 2nd",
            len(starts) == 2 and "--reasoning-config" in starts[0]["cmd"] and "--reasoning-config" not in starts[1]["cmd"]
            and starts[0]["env"].get("VLLM_USE_V2_MODEL_RUNNER") == "0" and "VLLM_USE_V2_MODEL_RUNNER" not in starts[1]["env"]
            and starts[0]["holder"] == qp.TB_PATCHED_SHA and starts[1]["holder"] == qp.TB_UPSTREAM_SHA,
            [(len(s["cmd"]), s["holder"][:8]) for s in starts])
    e0 = [e for e in entries(m0) if e["kind"] == "direct" and e["stage"] == "think"
          and e["body"]["max_tokens"] != qp.TB_PROBE_BUDGET + NTB + 256]
    lost = sorted({e["id"] for e in e0 if not e["done"]})
    req = sorted(k for k, r in R.items() if r.get("requeued"))
    e1 = entries(m1)
    okq = all(R[k]["mode"] in ("forced", "continued") and R[k]["stage2"] > 0 for k in req)
    C.check(f"{tag}: every key in flight at the {fault} has exactly one record: requeued ones mode forced/continued with "
            "stage2 > 0, the rest solved fresh on the plain server", bool(lost) and set(lost) <= set(R)
            and okq and all(k in req or any(e["id"] == k and e["stage"] == "think" for e in e1) for k in lost),
            {"lost": lost, "requeued": req})
    kept_ok = []
    for k in req:
        P = next(e["body"]["prompt"] for e in e0 if e["id"] == k)
        full = next(e["tb_text"] for e in e0 if e["id"] == k)
        c2 = [e["body"]["prompt"] for e in e1 if e["id"] == k and e["stage"] == "commit"]
        x = c2[0][len(P):] if c2 and c2[0].startswith(P) else None
        if x is not None and x.endswith(qp.FORCE_COMMIT):
            x = x[:-len(qp.FORCE_COMMIT)]
        kept_ok.append(len(c2) == 1 and x is not None and len(x) >= 200 and full.startswith(x))
    C.check(f"{tag}: each requeued key's stage-2 prompt on the plain server = prompt + its kept stage-1 text "
            "(+ FORCE_COMMIT): the text was kept", bool(req) and all(kept_ok), kept_ok)
    C.check(f"{tag}: the plain server got no thinking_token_budget at all", e1 and
            not any("thinking_token_budget" in e["body"] for e in e1), len(e1))
    C.check(f"{tag}: record keys == the queue, no duplicates; submission.json valid, NVARC's attempts kept where Qwen "
            "has no answer; no exception escaped main()", sorted(r["key"] for r in F["recs"]) == sorted(Q12_SET)
            and submission_ok(F["sub"], R) and "FAILED" not in out and "done" in out.splitlines()[-1],
            sorted(r["key"] for r in F["recs"]))
    C.check(f"{tag}: 'ENGINE_RESTART ok ... inline commit OFF; requeued N' and the final line counts 1 restart",
            "ENGINE_RESTART ok in" in out and "inline commit OFF; requeued" in out and "1 restarts" in out,
            [l for l in out.splitlines() if "ENGINE" in l or "watchdog" in l][:4])


def death_lag(F, kind):
    t_f = next((e["t"] for e in F["mlogs"][0] if e.get("fault") == kind), None)
    t_d = next((t for t, l in F["logt"] if l.startswith("ENGINE_DEATH")), None)
    return None if t_f is None or t_d is None else t_d - t_f


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    # F7 first: a clean flag-off pair, also the chunk count of a clean TB run for the 'halfway' point
    Fv7 = fault_run(td, "F7v7", [{}], mod=qp7, tb=False)
    Fv8 = fault_run(td, "F7v8", [{}], tb=False)
    b7 = sorted(json.dumps(e["body"], sort_keys=True) for e in entries(Fv7["mlogs"][0]))
    b8 = sorted(json.dumps(e["body"], sort_keys=True) for e in entries(Fv8["mlogs"][0]))
    t_first = min(e["t"] for e in entries(Fv8["mlogs"][0]))
    late_h = [e for e in Fv8["mlogs"][0] if "health" in e and e["health"] > t_first]
    cmd7, cmd8 = ([("P" if i and c[i - 1] == "--port" else x) for i, x in enumerate(c)]
                  for c in (Fv7["starts"][0]["cmd"], Fv8["starts"][0]["cmd"]))
    C.check("F7 flag off (real mock subprocess): bodies == version 7's, the same vLLM command, no /health request after "
            "start-up, no watchdog / inline line", b7 == b8 and len(b8) > 12 and cmd7 == cmd8
            and Fv7["starts"][0]["env"] == Fv8["starts"][0]["env"] and not late_h and "inline commit" not in Fv8["out"] and "ENGINE" not in Fv8["out"]
            and sorted(r["key"] for r in Fv8["recs"]) == sorted(Q12_SET),
            (len(b7), len(b8), len(late_h), b7 == b8, [(x, y) for x, y in zip(cmd7, cmd8) if x != y]))
    Fc = fault_run(td, "Fclean", [{}])
    clean = [e for e in entries(Fc["mlogs"][0]) if e["kind"] == "direct"]
    C.check("clean TB run on the mock: PROBE_TB OK, 12 forced exact records, no stage 2, no ENGINE line",
            "PROBE_TB OK" in Fc["out"] and sum(1 for r in Fc["recs"] if r.get("tb_exact")) == 12
            and not any(e["stage"] == "commit" for e in clean) and "ENGINE" not in Fc["out"],
            [l for l in Fc["out"].splitlines() if "PROBE_TB" in l or "inline commit:" in l])
    half = 220  # ~455 SSE chunks in the clean run (12 x ~35 + the probe)

    # F1 death halfway
    F1 = fault_run(td, "F1", [{"die_after_chunks": half}, {}])
    lag = death_lag(F1, "exit")
    # bound: one tick + one /health timeout (a refused connect on Windows loopback alone takes ~2 s of SYN retries)
    C.check("F1 death halfway: ENGINE_DEATH within one tick + one /health timeout (rc set: the process exited)",
            lag is not None
            and lag <= qp.WD_TICK + qp.WD_HEALTH_S
            and any("ENGINE_DEATH: rc 1" in l for _, l in F1["logt"]),
            (lag, [l for _, l in F1["logt"] if "ENGINE" in l or "watchdog" in l][:3]))
    common_restart_checks("F1", F1, "death")

    # F2 hang: alive, /health 503, streams stall -> 2 failed checks
    F2 = fault_run(td, "F2", [{"hang_after_chunks": half}, {}])
    lag = death_lag(F2, "hang")
    C.check("F2 hang: detected after 2 failed /health checks (ENGINE_DEATH rc None, 1-4 ticks after the hang)",
            lag is not None and 0.9 <= lag <= 4.5 and any("ENGINE_DEATH: rc None" in l for _, l in F2["logt"]), lag)
    common_restart_checks("F2", F2, "hang")

    # F3 vLLM's error event on every open stream, then death
    F3 = fault_run(td, "F3", [{"error_after_chunks": half}, {}])
    ev = sorted({e2["id"] for e2 in entries(F3["mlogs"][0]) for x in F3["mlogs"][0]
                 if x.get("error_event") == e2["i"] and e2["kind"] == "direct"})
    C.check("F3 error event: the streams that got it are requeued / re-solved, none is booked from a truncated trace "
            "(no record 'natural', none without stage2 unless exact)", bool(ev) and all(
                F3["R"][k]["mode"] in ("forced", "continued") and not F3["R"][k].get("tb_exact") for k in ev)
            and not any(r["mode"] == "natural" for r in F3["recs"]), {k: F3["R"][k].get("mode") for k in ev})
    common_restart_checks("F3", F3, "error event")

    # F4 second death after the restart
    F4 = fault_run(td, "F4", [{"die_after_chunks": half}, {"die_after_chunks": 12}])
    C.check("F4 second death: no third start_server, 'ENGINE_RESTART skipped/failed (second death)', the final merge and "
            "records written, submission valid (NVARC kept where unanswered), no exception escaped",
            len(F4["starts"]) == 2 and "ENGINE_RESTART skipped/failed (second death)" in F4["out"]
            and "final merge:" in F4["out"] and submission_ok(F4["sub"], F4["R"]) and "FAILED" not in F4["out"]
            and F4["out"].count("ENGINE_DEATH") == 2 and len(F4["recs"]) >= 1,
            [l for l in F4["out"].splitlines() if "ENGINE" in l])

    # F5 death inside the last RESTART_S before admit_until
    F5 = fault_run(td, "F5", [{"die_after_chunks": half}], restart_s=10 ** 6)
    C.check("F5 death inside the last RESTART_S: no restart, 'ENGINE_RESTART skipped (less than ...)', in-flight keys get "
            "error records, records + submission written (NVARC kept where unanswered)",
            len(F5["starts"]) == 1 and "ENGINE_RESTART skipped/failed (less than" in F5["out"]
            and any("engine lost, no restart" in r.get("error", "") for r in F5["recs"])
            and submission_ok(F5["sub"], F5["R"]) and "final merge:" in F5["out"] and "FAILED" not in F5["out"],
            [l for l in F5["out"].splitlines() if "ENGINE" in l])

    # F6 one stream reset, the server healthy
    F6 = fault_run(td, "F6", [{"reset_after_chunks": 150}])
    rs = [e for e in entries(F6["mlogs"][0]) for x in F6["mlogs"][0] if x.get("fault") == "reset" and x.get("i") == e["i"]]
    k6 = rs[0]["id"] if rs else None
    r6 = F6["R"].get(k6) or {}
    n_think = sum(1 for e in entries(F6["mlogs"][0]) if e["id"] == k6 and e["stage"] == "think"
                  and e["body"]["max_tokens"] != qp.TB_PROBE_BUDGET + NTB + 256)
    C.check("F6 one stream reset on a healthy server: no ENGINE_DEATH / restart, the watchdog commits it (requeued, "
            "engine_error, forced / continued) or re-admits it (a 2nd stage 1) on the next tick; every key one record",
            k6 is not None and len(F6["starts"]) == 1 and "ENGINE_DEATH" not in F6["out"]
            and "watchdog: 1 streams lost on a live server" in F6["out"]
            and sorted(r["key"] for r in F6["recs"]) == sorted(Q12_SET)
            and ((r6.get("requeued") and r6.get("engine_error") and r6.get("mode") in ("forced", "continued"))
                 or (not r6.get("requeued") and n_think == 2)),
            (k6, r6, n_think, [l for l in F6["out"].splitlines() if "watchdog" in l]))

    # F8 flag off + engine death (identity lens): the watchdog stays out of version 7's run even when the engine dies.
    # Concurrency 1 fixes the death point (chunk 40: some outputs answered, the rest lost), so the outcome must be the
    # version-7 module's record for record (seconds aside; an error compared as present, its text names ports)
    def f8_sig(F):
        return sorted(json.dumps(dict({k: v for k, v in r.items() if k not in ("seconds", "error")}, error="error" in r),
                                 sort_keys=True) for r in F["recs"])
    G7 = fault_run(td, "F8v7", [{"die_after_chunks": 40}], mod=qp7, tb=False, extra=["--concurrency", 1])
    G8 = fault_run(td, "F8v8", [{"die_after_chunks": 40}], tb=False, extra=["--concurrency", 1])
    t_first = min(e["t"] for e in entries(G8["mlogs"][0]))
    late_h = [e for e in G8["mlogs"][0] if "health" in e and e["health"] > t_first]
    died = all(any(e.get("fault") == "exit" for e in F["mlogs"][0]) for F in (G7, G8))
    C.check("F8 flag off + engine death: version 7's handling (one start, no /health after start-up, no ENGINE / "
            "watchdog / inline line, no requeue / engine_error / tb field); records and log lines == version 7's under "
            "the same fault; some answered, the rest error records; main() ends normally, submission valid",
            died and len(G7["starts"]) == len(G8["starts"]) == 1 and not late_h
            and not any(x in G8["out"] for x in ("ENGINE", "watchdog", "inline commit"))
            and not any(k in r for r in G8["recs"] for k in ("engine_error", "requeued", "tb", "tb_exact"))
            and f8_sig(G7) == f8_sig(G8) and logset(G7["out"]) == logset(G8["out"])
            and sorted(r["key"] for r in G8["recs"]) == sorted(Q12_SET)
            and any(r.get("parsed") for r in G8["recs"]) and any("error" in r for r in G8["recs"])
            and submission_ok(G8["sub"], G8["R"]) and "FAILED" not in G8["out"] and "done" in G8["out"].splitlines()[-1],
            (died, len(G7["starts"]), len(G8["starts"]), len(late_h), f8_sig(G7) == f8_sig(G8),
             logset(G7["out"]) == logset(G8["out"]), [(r["key"], r.get("mode"), "error" in r) for r in G8["recs"]]))

    # F9 the TB server never comes up (refuses --reasoning-config: the mock exits at start): main() restores the stock
    # holder, waits for the GPUs to be free, restarts as version 7; the run is version 7's (bodies == F7's version-7
    # run, no probe, no watchdog /health, no inline line)
    F9 = fault_run(td, "F9", [{"exit_at_start": 1}, {}])
    s9 = F9["starts"]
    b9 = sorted(json.dumps(e["body"], sort_keys=True) for e in entries(F9["mlogs"][1])) if len(s9) == 2 else []
    t9 = min((e["t"] for e in entries(F9["mlogs"][1])), default=None) if len(s9) == 2 else None
    late9 = [e for e in (F9["mlogs"][1] if len(s9) == 2 else []) if "health" in e and t9 and e["health"] > t9]
    C.check("F9 TB server refused at start: 'did not come up; restarting as version 7', a GPU-memory wait, the 2nd start "
            "is version 7's command over v0.27.1's holder; then version 7 exactly (bodies == version 7's, no PROBE_TB, "
            "no /health after start-up, no inline / ENGINE line, no tb fields), every key one record",
            len(s9) == 2 and "--reasoning-config" in s9[0]["cmd"] and s9[0]["holder"] == qp.TB_PATCHED_SHA
            and "--reasoning-config" not in s9[1]["cmd"] and "VLLM_USE_V2_MODEL_RUNNER" not in s9[1]["env"]
            and s9[1]["holder"] == qp.TB_UPSTREAM_SHA
            and "server with the inline commit did not come up; restarting as version 7" in F9["out"]
            and "GPU memory used before the plain restart" in F9["out"] and b9 == b7 and not late9
            and not any(x in F9["out"] for x in ("PROBE_TB", "ENGINE", "inline commit: forced"))
            and not any(k in r for r in F9["recs"] for k in ("tb", "tb_exact", "requeued"))
            and sorted(r["key"] for r in F9["recs"]) == sorted(Q12_SET) and submission_ok(F9["sub"], F9["R"])
            and "FAILED" not in F9["out"],
            (len(s9), b9 == b7, len(late9), [l for l in F9["out"].splitlines() if "inline" in l or "GPU" in l]))

    # F10 the restart itself fails (the plain server exits at start, e.g. its memory check): given up at once (not at
    # admit_until), in-flight keys get error records, the phase ends normally
    F10 = fault_run(td, "F10", [{"die_after_chunks": half}, {"exit_at_start": 1}])
    t_d = next((t for t, l in F10["logt"] if l.startswith("ENGINE_DEATH")), None)
    t_s = next((t for t, l in F10["logt"] if l.startswith("ENGINE_RESTART skipped/failed")), None)
    C.check("F10 restart fails: two starts (the 2nd version 7's), 'ENGINE_RESTART skipped/failed (the plain server did "
            "not come up ...)' within seconds of the death, in-flight keys 'engine lost' error records, one record per "
            "key at most, final merge, submission valid (NVARC kept where unanswered), no exception escaped",
            len(F10["starts"]) == 2 and "--reasoning-config" not in F10["starts"][1]["cmd"]
            and t_d is not None and t_s is not None and t_s - t_d < 30 and "the plain server did not come up" in F10["out"]
            and any("engine lost, no restart" in r.get("error", "") for r in F10["recs"])
            and len({r["key"] for r in F10["recs"]}) == len(F10["recs"]) and "final merge:" in F10["out"]
            and submission_ok(F10["sub"], F10["R"]) and "FAILED" not in F10["out"]
            and F10["out"].splitlines()[-1].endswith("done"),
            (None if t_d is None or t_s is None else round(t_s - t_d, 1), [l for l in F10["out"].splitlines() if "ENGINE" in l]))

    # F11 the deadline arrives during the restart: the restarted server is still starting at admit_until (start delay
    # 600 s), so recover() gives up AT admit_until (never past it), the in-flight keys get error records, no sweep (no
    # server), the phase ends long before end_time
    E11 = 150
    t11 = time.time()
    F11 = fault_run(td, "F11", [{"die_after_chunks": half}, {"start_delay": 600}], restart_s=2,
                    extra=["--end-time", t11 + E11])
    adm = t11 + E11 - 60 - 30  # fault_run: --sweep-margin 60, --admit-margin 30
    t_d = next((t for t, l in F11["logt"] if l.startswith("ENGINE_DEATH")), None)
    t_s = next((t for t, l in F11["logt"] if l.startswith("ENGINE_RESTART skipped/failed")), None)
    C.check("F11 deadline during the restart: the restart is tried (death well before admit_until - RESTART_S), the "
            "slow server is given up at admit_until (+ one /health timeout + one poll), in-flight keys error records, "
            "no third start, no sweep, final merge, submission valid, no exception escaped, done before end_time",
            len(F11["starts"]) == 2 and t_d is not None and t_d < adm - 10 and t_s is not None
            and adm - 1 <= t_s <= adm + qp.WD_HEALTH_S + qp.RESTART_POLL + 3
            and "the plain server did not come up" in F11["out"] and "sweep:" not in F11["out"]
            and any("engine lost, no restart" in r.get("error", "") for r in F11["recs"])
            and len({r["key"] for r in F11["recs"]}) == len(F11["recs"]) and "final merge:" in F11["out"]
            and submission_ok(F11["sub"], F11["R"]) and "FAILED" not in F11["out"]
            and F11["out"].splitlines()[-1].endswith("done") and time.time() < t11 + E11,
            (None if t_d is None else round(t_d - adm, 1), None if t_s is None else round(t_s - adm, 1),
             [l for l in F11["out"].splitlines() if "ENGINE" in l]))


# ================================================================ 5 builder identity (scratch builds of build_hybrid.py)
NB7 = C.V7 + "/hybrid_nb_b_v7/arc-agi2-hybrid-v4.ipynb"
csrc = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
TBX = " --inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py"
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    shutil.copytree(C.ROOT + "/work_2026-10-07/v3_push", os.path.join(td, "w", "v3_push"))
    hd = os.path.join(td, "w", "hybrid")
    os.makedirs(hd)
    shutil.copy(C.HY + "/build_hybrid.py", hd)

    def nbuild(qpf, **env_extra):
        shutil.copy(qpf, os.path.join(hd, "qwen_phase.py"))
        env = {k: v for k, v in os.environ.items()
               if k not in ("HARNESS", "ROWS8", "ROUTE_ORDER", "PREFIX_CACHE", "FP8CFG", "INLINE_COMMIT", "TB_SRC")}
        env.update(T_SWITCH_MIN="420", MAX_BATCHED="0", HARNESS_SRC=C.HARNESS_SRC, **env_extra)
        p = os.path.join(hd, "hybrid_nb", "arc-agi2-hybrid-v4.ipynb")
        if os.path.exists(p):
            os.remove(p)
        r = subprocess.run([sys.executable, os.path.join(hd, "build_hybrid.py")], env=env, capture_output=True, text=True)
        return open(p, "rb").read() if r.returncode == 0 and os.path.exists(p) else None

    nb7 = open(NB7, "rb").read()
    v7b = [nbuild(C.QP_V7, **e) for e in ({}, {"INLINE_COMMIT": "0"}, {"INLINE_COMMIT": ""})]
    C.check("B1 builder: INLINE_COMMIT unset / 0 / '' + version 7's qwen_phase.py -> the version-7 notebook byte for byte",
            all(b == nb7 for b in v7b), [b == nb7 for b in v7b])
    d = nbuild(C.QP_V8, ROUTE_ORDER="r1", ROWS8="1")
    d0 = nbuild(C.QP_V8, ROUTE_ORDER="r1", ROWS8="1", INLINE_COMMIT="0")
    C.check("B2 builder: ROUTE_ORDER=r1 + ROWS8=1 with INLINE_COMMIT unset == with INLINE_COMMIT=0, no TB trace (11 "
            "cells, no holder cell, no --inline-commit / --tb-patch in the run cell)", d is not None and d == d0
            and len(json.loads(d)["cells"]) == 11 and not any("_TB = " in csrc(c) for c in json.loads(d)["cells"])
            and not any(x in csrc(json.loads(d)["cells"][-1]) for x in ("--inline-commit", "--tb-patch")))
    i = nbuild(C.QP_V8, ROUTE_ORDER="r1", ROWS8="1", INLINE_COMMIT="1", TB_SRC=PATCHED)
    cd, ci = json.loads(d)["cells"], (json.loads(i)["cells"] if i else [])
    tbw = os.path.join(td, "tb_written.py")
    try:
        exec(compile(csrc(ci[-2]).replace("/kaggle/working/thinking_budget_state_patched.py", tbw.replace("\\", "/")),
                     "tbcell", "exec"), {})
        tb_sha = sha(tbw)
    except Exception as e:
        tb_sha = repr(e)[:120]
    C.check("B3 builder: INLINE_COMMIT=1 changes only its own spots: one holder cell right before the run cell (it writes "
            f"the patched holder, sha TB_PATCHED_SHA), both qwen_extra strings + '{TBX.strip()}', every other cell and "
            "the notebook metadata unchanged",
            i is not None and len(ci) == len(cd) + 1 and ci[:-2] == cd[:-1] and tb_sha == qp.TB_PATCHED_SHA
            and csrc(ci[-1]).count(TBX) == 2 and csrc(ci[-1]).replace(TBX, "") == csrc(cd[-1])
            and {k: v for k, v in ci[-1].items() if k != "source"} == {k: v for k, v in cd[-1].items() if k != "source"}
            and {k: v for k, v in json.loads(i).items() if k != "cells"} == {k: v for k, v in json.loads(d).items()
                                                                           if k != "cells"},
            (len(ci), len(cd), tb_sha[:16]))

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
