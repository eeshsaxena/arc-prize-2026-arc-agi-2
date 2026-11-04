"""(a) v8 with --harness off (the default) is v7: the real qwen_phase.main() of the v8 source and of the submitted
version-7 snapshot (work_2026-10-27/v7_snapshot/qwen_phase.py) run against the same fake OpenAI-compatible SSE server
on real eval2 data (rehearsal files, NVARC submission, dumps rebuilt from route_feats votes) with the real Qwen3.8
tokenizer. Byte-identical request bodies (every stage-1 request, forced / continued commits, the commit-mode probe,
A1 aborts, the deadline sweep), records (timing fields aside), submission.json and log lines.

Configs: A rerun (defaults, small think cap), B commit smoke flags (--probe --sweep-margin --abort-at --max-outputs),
C deadline sweep with traces deterministically in flight at sweep_at (they send a fixed text, then hang), D the v8
default (no --harness flag) == --harness off. Run: python v8_tests/test_v8_off_identical.py
"""
import json, os, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

qp7 = C.load(C.QP_V7, "qp7_off")
qp8 = C.load(C.QP_V8, "qp8_off")
ch, sol, nv, rf = C.eval2()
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
    if b == "natural":
        return {"text": prose(120) + "\n</think>\n\nThe answer:\n[[1, 2], [3, 4]]", "finish": "stop"}
    if b == "length":
        return {"length": True}
    if b == "closed_long":
        return {"text": prose(60) + "\n</think>\n\n" + prose(3000) + "\n[[7, 7]]", "finish": "stop"}
    if b == "stall":
        return {"stall": prose(90)}
    return None


srv.script = script
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]


def one(mod, argv, td, tag):
    d = os.path.join(td, tag)
    os.makedirs(d)
    shutil.copy(C.NVARC, os.path.join(d, "submission.json"))
    C.write_dumps(os.path.join(d, "dumps"), keys_all, nv, rf)
    srv.reset()
    out = C.run_main(mod, ["--submission", os.path.join(d, "submission.json"), "--tasks", C.CH,
                           "--dumps", os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--no-server",
                           "--url", srv.url, "--records", os.path.join(d, "rec.jsonl"),
                           "--server-log", os.path.join(d, "server.log")] + argv)
    recs = [json.loads(l) for l in open(os.path.join(d, "rec.jsonl"))] if os.path.exists(os.path.join(d, "rec.jsonl")) else []
    return out, recs, json.load(open(os.path.join(d, "submission.json"))), list(srv.log)


def bodies(L):
    return sorted((e["kind"], e["id"], e["stage"], json.dumps(e["body"], sort_keys=True)) for e in L)


def strip(recs):
    return sorted((json.dumps({k: v for k, v in r.items() if k != "seconds"}, sort_keys=True) for r in recs))


def logset(out):
    """Periodic 'merged' lines fire at timing-dependent moments (every 10 answers / 5 min), which also moves the
    final line's 'N attempts changed' (counted against the file of the last merge): mask it there and compare the
    total over all merge lines instead."""
    import re
    total = sum(int(m) for m in re.findall(r"(\d+) attempts changed", out))
    return sorted([re.sub(r"\d+ attempts changed", "<n> attempts changed", l) for l in C.norm_log(out)
                   if not l.startswith("merged ")] + [f"total attempts changed {total}"])


def compare(tag, r7, r8):
    o7, R7, S7, L7 = r7
    o8, R8, S8, L8 = r8
    C.check(f"{tag}: same number of requests ({len(L7)})", len(L7) == len(L8), f"v7 {len(L7)} v8 {len(L8)}")
    C.check(f"{tag}: request bodies byte-identical", bodies(L7) == bodies(L8))
    C.check(f"{tag}: records identical (seconds aside)", strip(R7) == strip(R8), f"{len(R7)} vs {len(R8)}")
    C.check(f"{tag}: submission.json identical", S7 == S8)
    C.check(f"{tag}: log lines identical (clock, durations and periodic 'merged' lines aside)", logset(o7) == logset(o8),
            [l for l in set(logset(o7)) ^ set(logset(o8))][:6])
    C.check(f"{tag}: v8 log mentions no harness", not any("harness" in l or "[chain]" in l for l in o8.splitlines()))


with tempfile.TemporaryDirectory() as td:
    # routing order of the full eval2 run, to pick behaviours for the first outputs
    import transformers  # noqa: F401  (warm import outside the timed runs)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.TOKDIR)
    votes = {k: rf[k]["top_votes"] for k in keys_all if rf[k]["top_votes"] > 0}
    routed = qp7.route(ch, votes, 3, tok)
    first = [k for k, _, _ in routed[:12]]
    for k, b in zip(first, ["natural", "length", "closed_long", "natural", "length", "natural", "length", "natural",
                            "closed_long", "natural", "length", "natural"]):
        BEHAV[k] = b
    print("first routed:", [(k, BEHAV[k]) for k in first])
    end = lambda s: ["--end-time", str(time.time() + s)]  # noqa: E731

    # A: rerun defaults (A1 off), small think cap so the 'length' traces stay short
    argA = ["--max-outputs", "12", "--think-cap", "1500", "--min-start", "0"]
    rA7 = one(qp7, end(3 * 3600) + argA, td, "A7")
    rA8 = one(qp8, end(3 * 3600) + argA, td, "A8")
    compare("A rerun", rA7, rA8)
    C.check("A: the run exercised natural, forced and continued commits",
            {r.get("mode") for r in rA8[1]} >= {"natural", "forced", "continued"}, {r.get("mode") for r in rA8[1]})

    # B: commit smoke flags (probe + A1 + sweep margin), as built into cell 10 (min-start lowered for the test)
    argB = ["--max-outputs", "12", "--min-start", "0", "--admit-margin", "300", "--probe", "--sweep-margin", "480",
            "--abort-at", "400", "--think-cap", "1500"]
    rB7 = one(qp7, end(3 * 3600) + argB, td, "B7")
    rB8 = one(qp8, end(3 * 3600) + argB, td, "B8")
    compare("B commit", rB7, rB8)
    C.check("B: probe line and A1 aborts present", "PROBE_STAGE2" in rB8[0] and any(r.get("mode") == "aborted" for r in rB8[1]),
            sorted({r.get("mode") for r in rB8[1]}))

    # C: deadline sweep: 3 traces hang after a fixed text; sweep_at 15 s in (remaining < 60 s -> cap 512, fixed)
    stall = first[:3]
    for k in stall:
        BEHAV[k] = "stall"
    argC = ["--max-outputs", "8", "--min-start", "0", "--sweep-margin", "25", "--admit-margin", "0"]
    rC7 = one(qp7, end(40) + argC, td, "C7")
    rC8 = one(qp8, end(40) + argC, td, "C8")
    compare("C sweep", rC7, rC8)
    C.check("C: the 3 hanging traces were swept (force-committed from their text)",
            sum(1 for r in rC8[1] if r.get("mode") == "swept") == 3, [r.get("mode") for r in rC8[1]])

    # D: no --harness flag == --harness off (v8 against itself)
    for k in stall:
        BEHAV[k] = "natural"
    rD1 = one(qp8, end(3 * 3600) + argA, td, "D1")
    rD2 = one(qp8, end(3 * 3600) + argA + ["--harness", "off"], td, "D2")
    compare("D default vs --harness off", rD1, rD2)

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
