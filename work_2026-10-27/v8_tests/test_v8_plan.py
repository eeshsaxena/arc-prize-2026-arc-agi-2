"""v8 routing plan, input validation, merge_v8, and the exact commit flag set end to end (CPU only).
  * harness_plan on all 120 eval2 tasks with the real NVARC votes (route_feats): the rerun plan (every routed task with
    an expected output >= 600 cells -> one chain, no output both direct and code, tiers as v7) and the commit plan
    (--max-outputs 24 --min-code-tasks 4: >= 4 chains, chain outputs + direct outputs == 24, direct = v7's order);
  * harness_setup refuses caps below the harness minimum (2048) and falls back to v7 when nothing is code-routed;
  * merge_v8: NVARC's in-memory copy is never mutated, v7's rule for direct answers, code attempts set whole, atomic;
  * main() with the commit cell's exact qwen_extra (probe, A1 abort at 6144, sweep margin 480, harness R, 4 code
    tasks, caps 2048,2048,8192, code 2048) on all eval2 tasks against the fake server: probe OK, A1 aborts, >= 4 chains
    with 3 iterations each (it3 under a binding time cap or its configured 8192), 24 outputs covered.
Run: python v8_tests/test_v8_plan.py
"""
import collections, copy, json, os, sys, tempfile, time, types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ARC_SANDBOX_TOTAL_S"] = "4"
import v8_common as C  # noqa: E402

qp8 = C.load(C.QP_V8, "qp8_plan")
import arc_code_harness as H  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(C.TOKDIR)
ch, sol, nv, rf = C.eval2()
votes = {k: r["top_votes"] for k, r in rf.items() if r["top_votes"] > 0}
routed = qp8.route(ch, votes, 3, tok)


def A(**kw):
    d = dict(max_outputs=10 ** 9, min_code_tasks=0, code_min_cells=600)
    d.update(kw)
    return types.SimpleNamespace(**d)


chains, direct = qp8.harness_plan(A(), H, ch, routed)
ck = [k for _, keys, _ in chains for k in keys]
C.check("rerun plan: every routed output is in exactly one of chains / direct", sorted(ck + [k for k, _, _ in direct])
        == sorted(k for k, _, _ in routed) and not set(ck) & {k for k, _, _ in direct})
C.check("rerun plan: a chain covers exactly its task's routed outputs; code route == arc_code_harness.route_mode",
        all(set(keys) == {k for k, _, _ in routed if k.startswith(t + "_")} and
            H.route_mode(ch[t], [int(k.rsplit("_", 1)[1]) for k in keys]) == "code" for t, keys, _ in chains))
C.check("rerun plan: no direct output belongs to a code-routed task",
        all(H.route_mode(ch[k.rsplit("_", 1)[0]], [int(q[0].rsplit("_", 1)[1]) for q in routed if q[0].startswith(k.rsplit("_", 1)[0] + "_")]) == "direct"
            for k, _, _ in direct))
C.check("rerun plan: direct queue keeps v7's order; chain tiers = best tier of their outputs",
        [q for q in routed if q in direct] == direct and all(tier == min(qp8.tier_of(votes.get(k, 0)) for k in keys)
                                                              for _, keys, tier in chains))
n_large = sum(1 for k, _, _ in routed if H.expected_cells(ch[k.rsplit("_", 1)[0]], int(k.rsplit("_", 1)[1])) >= 600)
print(f"INFO eval2 rerun plan: {len(routed)} routed outputs -> {len(chains)} chains ({len(ck)} outputs, {n_large} of them "
      f">= 600 cells) + {len(direct)} direct outputs; chain tiers {dict(collections.Counter(t for _, _, t in chains))}")
cc, cd = qp8.harness_plan(A(max_outputs=24, min_code_tasks=4), H, ch, routed)
nco = sum(len(k) for _, k, _ in cc)
C.check("commit plan: >= 4 chains, chain outputs + direct outputs == 24", len(cc) >= 4 and nco + len(cd) == 24,
        (len(cc), nco, len(cd)))
code_order = [t for t, _, _ in chains]
first24 = {k.rsplit("_", 1)[0] for k, _, _ in routed[:24]}
exp = [t for t in code_order if t in first24]
for t in code_order:
    if len(exp) >= 4:
        break
    if t not in exp:
        exp.append(t)
C.check("commit plan: chains = the code tasks among the first 24 outputs, then the next code tasks in v7 order up to 4",
        [t for t, _, _ in cc] == [t for t in code_order if t in exp], ([t for t, _, _ in cc], exp))
C.check("commit plan: direct = the first non-code outputs in v7 order", cd == direct[:len(cd)])
cc2, cd2 = qp8.harness_plan(A(max_outputs=24), H, ch, routed)
C.check("commit plan without --min-code-tasks: chains only for code tasks inside the first 24 outputs, 24 outputs total",
        {t for t, _, _ in cc2} == {t for t in code_order if t in first24}
        and sum(len(k) for _, k, _ in cc2) + len(cd2) == 24, (len(cc2), len(cd2)))

# ---- harness_setup validation
buf_args = types.SimpleNamespace(code_caps="1024,2048", code_answer_cap=6144, code_min_cells=600, max_outputs=10 ** 9,
                                 min_code_tasks=0, code_budget=110000, concurrency=24, model_dir=C.TOKDIR, effort="xhigh")
import io, contextlib  # noqa: E401,E402
out = io.StringIO()
with contextlib.redirect_stdout(out):
    hp = qp8.harness_setup(buf_args, ch, routed, tok)
C.check("--code-caps below 2048 -> harness unavailable (v7 path)", hp is None and "harness R unavailable" in out.getvalue(),
        out.getvalue().strip()[-200:])
small = {t: ch[t] for t in ("136b0064", "28a6681f")}
out = io.StringIO()
with contextlib.redirect_stdout(out):
    hp = qp8.harness_setup(types.SimpleNamespace(**dict(vars(buf_args), code_caps="32768")), small,
                           [q for q in routed if q[0].split("_")[0] in small], tok)
C.check("no code-routed task -> v7 path", hp is None and "no routed task is code-routed" in out.getvalue())

# ---- merge_v8
with tempfile.TemporaryDirectory() as td:
    base = {"a": [{"attempt_1": [[1]], "attempt_2": [[2]]}], "b": [{"attempt_1": [[0]], "attempt_2": [[0]]}],
            "c": [{"attempt_1": [[7]], "attempt_2": [[8]]}, {"attempt_1": [[7]], "attempt_2": [[8]]}]}
    keep = copy.deepcopy(base)
    p = os.path.join(td, "submission.json")
    json.dump({"garbage": True}, open(p, "w"))
    n = qp8.merge_v8(p, base, {"a_0": [[5]], "b_0": [[6]]}, {"a_0": 1}, {"a_0": "forced"},
                     {"c_1": [[[3]], [[7]]]})
    got = json.load(open(p))
    C.check("merge_v8: rebuilt from NVARC's copy (garbage on disk ignored), v7 rule + code pair, NVARC copy untouched",
            got == {"a": [{"attempt_1": [[1]], "attempt_2": [[5]]}], "b": [{"attempt_1": [[6]], "attempt_2": [[0]]}],
                    "c": [{"attempt_1": [[7]], "attempt_2": [[8]]}, {"attempt_1": [[3]], "attempt_2": [[7]]}]}
            and base == keep and n == 4 and not os.path.exists(p + ".qtmp"), (got, n))

# ---- the commit cell's exact flags through main() on all eval2 tasks
srv = C.FakeServer(ch)
PROSE = "Hmm, let me look at the example grids again and compare the shapes. " * 4


def script(server, ent):
    if ent["kind"] == "direct":
        return {"length": True} if ent["stage"] == "think" else {"text": "[[1, 1], [1, 1]]"}
    if ent["kind"] == "chain":
        if ent["stage"] == "think":
            return {"length": True}
        return {"text": "def transform(grid):\n    return [row[::-1] for row in grid]\n```"}
    return None


srv.script = script
with tempfile.TemporaryDirectory() as td:
    import shutil
    shutil.copy(C.NVARC, td + "/submission.json")
    C.write_dumps(td + "/dumps", list(rf), nv, rf)
    extra = ("--max-outputs 24 --min-start 600 --admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 --harness R "
             "--min-code-tasks 4 --code-caps 2048,2048,8192 --code-answer-cap 2048").split()
    extra[extra.index("--min-start") + 1] = "0"
    t0 = time.time()
    out = C.run_main(qp8, ["--end-time", time.time() + 40 * 60, "--submission", td + "/submission.json", "--tasks", C.CH,
                           "--dumps", td + "/dumps", "--model-dir", C.TOKDIR, "--no-server", "--url", srv.url,
                           "--records", td + "/rec.jsonl", "--server-log", td + "/server.log"] + extra)
    print("\n".join("   | " + l for l in out.splitlines() if "[chain]" not in l)[-3000:])
    R = [json.loads(l) for l in open(td + "/rec.jsonl")]
    chains_r = [r for r in R if r.get("type") == "chain"]
    direct_r = [r for r in R if r.get("type") != "chain"]
    C.check(f"commit flags: run done in {time.time() - t0:.0f} s, PROBE_STAGE2 OK, no phase error",
            "PROBE_STAGE2 OK" in out and "harness phase" not in out and "FAILED" not in out)
    C.check("commit flags: >= 4 chains, chain outputs + direct records == 24",
            len(chains_r) >= 4 and sum(len(c["keys"]) for c in chains_r) + len(direct_r) == 24,
            (len(chains_r), sum(len(c["keys"]) for c in chains_r), len(direct_r)))
    C.check("commit flags: A1 aborts on the no-progress direct traces (abort-at 6144)",
            any(r.get("mode") == "aborted" for r in direct_r), collections.Counter(r.get("mode") for r in direct_r))
    its = [[(i["cap_cfg"], i.get("cap_eff"), i.get("mode")) for i in c["iters"]] for c in chains_r]
    C.check("commit flags: every chain ran 3 iterations (or verified first): 2048 / 2048 / <= 8192, each a forced commit "
            "evaluated in the sandbox",
            all((len(x) == 3 or c["verified"]) and x[0][:2] == (2048, 2048) and all(i[:2] == (2048, 2048) for i in x[1:2])
                and all(i[0] == 8192 and i[1] <= 8192 for i in x[2:]) and all(m == "forced" for _, _, m in x)
                for x, c in zip(its, chains_r))
            and all(i.get("sandbox") == "ok" for c in chains_r for i in c["iters"]), its[:2])
    stage1 = [e["max_tokens"] for e in srv.log if e["kind"] == "chain" and e["stage"] == "think"]
    C.check("commit flags: chain stage-1 requests ask cap + 2048 (code answer cap), forced commits 2048",
            min(stage1) == 4096 and all(e["max_tokens"] <= 2048 for e in srv.log if e["kind"] == "chain" and e["stage"] == "force"),
            sorted(set(stage1))[:5])

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
