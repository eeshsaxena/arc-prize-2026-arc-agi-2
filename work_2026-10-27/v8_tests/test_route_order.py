"""v7.3 --route-order (FORGE_PLAN section 2 row 5; forge/routing-order/route_patch.py), CPU only, on the real eval2
routing inputs (rehearsal challenges, route_feats top votes through NVARC dumps read by qwen_phase.nvarc_votes, the real
Qwen3.8 tokenizer as main() loads it). Two vote sets: ALL (every eval2 output with its route_feats votes, as the other
v8 tests) and T420 (route_patch's: tasks NVARC has not reached at T_SWITCH 420 get 0 votes, as in a hidden run).
  * order v7 (default and explicit) == version 7's route() (v7 snapshot), element for element;
  * order r1 == route_patch.route(order='r1') on both vote sets, and on T420 the moved outputs sit where
    route_patch_output.txt says (big 1-vote candidates 12/15/16 -> 49/50/51, long single-test blanks 119-125 -> 55-59);
  * the routed SET ((key, votes, prompt tokens) triples) is the same for both orders;
  * fallback: expected_shape raising for some tasks -> those outputs keep their v7 key (== route_patch with the same
    failures, counted in stats); raising for every task -> r1 == v7;
  * main() against the fake server (--concurrency 1, so requests arrive in queue order): stage-1 requests follow the r1
    queue with --route-order r1 and the v7 queue by default; the 'route order r1' line reports 0 exceptions (none by
    default); with expected_shape broken the r1 run still completes, in v7 order, and reports every exception;
    --route-order r2 is refused by argparse.
Run: python v8_tests/test_route_order.py
"""
import contextlib, io, json, os, re, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

RO = C.ROOT + "/work_2026-10-27/forge/routing-order"
qp7 = C.load(C.QP_V7, "qp7_ro")
qp8 = C.load(C.QP_V8, "qp8_ro")
RP = C.load(RO + "/route_patch.py", "route_patch_ro")
ch, sol, nv, rf = C.eval2()
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.TOKDIR)

# ---- vote sets, read back the way main() reads them (dumps -> nvarc_votes)
td0 = tempfile.mkdtemp()
try:
    C.write_dumps(os.path.join(td0, "all"), keys_all, nv, rf)
    os.environ["BM4_QUIET"] = "1"
    sys.path.insert(0, C.ROOT + "/work_2026-10-23/research2/budget_math/")
    import bm4_designs as D  # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        _, reached = D.nv_part(dict(D.BASE, S=420, cap=61440, rv=3, sweep_margin=12))
    C.write_dumps(os.path.join(td0, "t420"), [k for k in keys_all if reached[k]], nv, rf)
    VOTES = {"ALL": qp8.nvarc_votes(os.path.join(td0, "all")), "T420": qp8.nvarc_votes(os.path.join(td0, "t420"))}
finally:
    shutil.rmtree(td0, ignore_errors=True)
rp_votes = {k: (r.get("top_votes") or 0) for k, r in rf.items() if reached[k] and (r.get("top_votes") or 0) > 0}
C.check("T420 votes through dumps + nvarc_votes == route_patch's votes", VOTES["T420"] == rp_votes,
        f"{len(VOTES['T420'])} vs {len(rp_votes)}")

Q = {}
for name, votes in VOTES.items():
    q7 = qp7.route(ch, votes, 3, tok)
    q8d = qp8.route(ch, votes, 3, tok)
    q8v = qp8.route(ch, votes, 3, tok, "v7")
    st = {}
    q8r = qp8.route(ch, votes, 3, tok, "r1", st)
    ref = RP.route(ch, votes, 3, tok, "r1", qp8.build_text, qp8.expected_shape)
    ref7 = RP.route(ch, votes, 3, tok, "v7", qp8.build_text, qp8.expected_shape)
    Q[name] = (q7, q8r)
    C.check(f"{name}: default order == version 7's route() element for element ({len(q7)} outputs)", q8d == q7)
    C.check(f"{name}: explicit 'v7' == version 7's route(); route_patch's v7 key agrees", q8v == q7 and ref7 == q7)
    C.check(f"{name}: r1 == route_patch.route(order='r1') element for element", q8r == ref,
            next((i for i, (a, b) in enumerate(zip(q8r, ref)) if a != b), "lengths " + str((len(q8r), len(ref)))))
    C.check(f"{name}: r1 has 0 route() exceptions", st.get("errors", 0) == 0, st)
    C.check(f"{name}: routed set unchanged ((key, votes, tokens) triples, no duplicates)",
            sorted(q8r) == sorted(q7) and len({k for k, _, _ in q8r}) == len(q8r))
    C.check(f"{name}: r1 really reorders", q8r != q7, sum(1 for a, b in zip(q8r, q7) if a != b))
    # r1 key structure on the real queue: tiers kept (all candidates before all blanks), big candidates after small ones
    cand = [x for x in q8r if x[1] > 0]
    C.check(f"{name}: r1 keeps every candidate (1-2 votes) ahead of every no-candidate output",
            q8r[:len(cand)] == cand and all(x[1] == 0 for x in q8r[len(cand):]))

    def cells(k):
        t, i = k.rsplit("_", 1)
        e, _ = qp8.expected_shape(ch[t], int(i))
        return e[0] * e[1] if e else 0
    big = [i for i, x in enumerate(cand) if cells(x[0]) >= qp8.R1_BIG_CELLS]
    C.check(f"{name}: inside the candidate tier the {len(big)} big outputs (>= 600 cells) come last",
            big == list(range(len(cand) - len(big), len(cand))), big)
    blank = q8r[len(cand):]
    single = lambda k: len(ch[k.rsplit("_", 1)[0]]["test"]) == 1  # noqa: E731
    n1 = sum(1 for x in blank if single(x[0]))
    C.check(f"{name}: no-candidate tier: {n1} single-test outputs before the multi-test ones, long (>= 13,950) first",
            all(single(x[0]) for x in blank[:n1]) and not any(single(x[0]) for x in blank[n1:])
            and [x[2] >= qp8.R1_LONG_MIN for x in blank[:n1]] == sorted([x[2] >= qp8.R1_LONG_MIN for x in blank[:n1]],
                                                                         reverse=True))

# ---- the positions route_patch_output.txt documents (T420 votes)
q7, q8r = Q["T420"]
p7 = {k: i for i, (k, _, _) in enumerate(q7)}
p1 = {k: i for i, (k, _, _) in enumerate(q8r)}
doc = re.findall(r"(\w+_\d+)\s+v7 pos\s+(\d+)\s+r1 pos\s+(\d+)", open(RO + "/route_patch_output.txt").read())
got = [(k, p7.get(k), p1.get(k)) for k, _, _ in doc]
C.check(f"T420: queue of {len(q7)} outputs and the {len(doc)} documented moves match route_patch_output.txt",
        len(q7) == 126 and len(doc) == 12 and all((a, b) == (int(x), int(y)) for (k, x, y), (_, a, b) in zip(doc, got)), got)

# ---- fallback: expected_shape raising -> that output keeps its v7 key, the set never changes
real_es = qp8.expected_shape
bad_t = {t for t in ch if t[0] in "0123"}


def es_some(task, ti):
    if next(t for t, x in ch.items() if x is task) in bad_t:
        raise ValueError("injected")
    return real_es(task, ti)


def es_all(task, ti):
    raise ZeroDivisionError("injected")


for name, votes in VOTES.items():
    q7 = Q[name][0]
    try:
        qp8.expected_shape = es_some
        st = {}
        qf = qp8.route(ch, votes, 3, tok, "r1", st)
        ref = RP.route(ch, votes, 3, tok, "r1", qp8.build_text, es_some)
        qp8.expected_shape = es_all
        st2 = {}
        qa = qp8.route(ch, votes, 3, tok, "r1", st2)
    finally:
        qp8.expected_shape = real_es
    n_bad = sum(1 for k, _, _ in q7 if k.rsplit("_", 1)[0] in bad_t)
    C.check(f"{name} fallback: {n_bad} outputs of {len(bad_t)} tasks raise -> same queue as route_patch with the same "
            f"failures, all {n_bad} counted", qf == ref and st.get("errors") == n_bad and n_bad > 0, st)
    C.check(f"{name} fallback: the failing outputs keep their v7 order at the head, the rest is r1's",
            [x for x in qf[:n_bad]] == [x for x in q7 if x[0].rsplit("_", 1)[0] in bad_t]
            and qf[n_bad:] == [x for x in Q[name][1] if x[0].rsplit("_", 1)[0] not in bad_t])
    C.check(f"{name} fallback: routed set unchanged", sorted(qf) == sorted(q7) and sorted(qa) == sorted(q7))
    C.check(f"{name} fallback: every key raising -> r1 == v7 exactly, {len(q7)} exceptions counted",
            qa == q7 and st2.get("errors") == len(q7), st2)

# ---- main() end to end against the fake server
srv = C.FakeServer(ch)


def one(argv, td, tag):
    d = os.path.join(td, tag)
    os.makedirs(d)
    shutil.copy(C.NVARC, os.path.join(d, "submission.json"))
    C.write_dumps(os.path.join(d, "dumps"), keys_all, nv, rf)
    srv.reset()
    out = C.run_main(qp8, ["--end-time", str(time.time() + 3 * 3600), "--submission", os.path.join(d, "submission.json"),
                           "--tasks", C.CH, "--dumps", os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--no-server",
                           "--url", srv.url, "--records", os.path.join(d, "rec.jsonl"), "--server-log",
                           os.path.join(d, "server.log"), "--min-start", "0", "--concurrency", "1",
                           "--max-outputs", str(N)] + argv)
    order = [e["id"] for e in sorted(srv.log, key=lambda e: e["t"]) if e["kind"] == "direct" and e["stage"] == "think"]
    return out, order


N = 18
q7a, q8a = Q["ALL"]
with tempfile.TemporaryDirectory() as td:
    out, order = one([], td, "v7")
    C.check(f"main() default: the first {N} stage-1 requests follow the v7 queue", order == [k for k, _, _ in q7a[:N]], order)
    C.check("main() default: no 'route order' line", "route order" not in out)
    out, order = one(["--route-order", "r1"], td, "r1")
    C.check(f"main() --route-order r1: the first {N} stage-1 requests follow the r1 queue, not v7's",
            order == [k for k, _, _ in q8a[:N]] and order != [k for k, _, _ in q7a[:N]], order)
    m = re.search(r"route order r1: (\d+) routed outputs, (\d+) route\(\) exceptions", out)
    C.check("main() r1: 'route order r1' line with the full routed count and 0 exceptions",
            m is not None and int(m.group(1)) == len(q7a) and m.group(2) == "0", m.group(0) if m else out[-600:])
    C.check("main() r1: the run completes (final merge, done)", "final merge:" in out and out.rstrip().endswith("done"))
    try:
        qp8.expected_shape = es_all
        out, order = one(["--route-order", "r1"], td, "r1bad")
    finally:
        qp8.expected_shape = real_es
    m = re.search(r"route order r1: (\d+) routed outputs, (\d+) route\(\) exceptions", out)
    C.check("main() r1 with expected_shape broken: completes in v7 order, every exception counted",
            order == [k for k, _, _ in q7a[:N]] and m is not None and int(m.group(2)) == len(q7a) and "final merge:" in out,
            m.group(0) if m else out[-600:])
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            one(["--route-order", "r2"], td, "r2")
        refused = False
    except SystemExit as e:
        refused = e.code == 2
    C.check("--route-order r2 is refused (r2 is dead, FORGE_PLAN section 8)", refused and "invalid choice" in err.getvalue(),
            err.getvalue()[-200:])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
