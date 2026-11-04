"""(n) v7.4 T: build_hybrid.py QWEN_TEMP (X1-T, GOLD2_PLAN 5.2.1), the sampling temperature patched into the EMBEDDED
qwen_phase.py at build time (the file on disk keeps version 7's 0.6). CPU only, network only on 127.0.0.1, the real
Qwen3.8 tokenizer, real eval2 data; nothing pushed or submitted.
  1 builder (scratch builds of build_hybrid.py in a temp dir; hybrid_nb/ and the prebuilt dirs are not touched):
    B1 QWEN_TEMP unset / '' + version 7's qwen_phase.py == the version-7 notebook byte for byte;
    B2 QWEN_TEMP unset / '' with the four Saturday recipes == the prebuilt v73/v74/v73notb/v74notb notebooks byte for
       byte (make_saturday_builds.py's flags);
    B3 QWEN_TEMP=1.0 with each recipe (and HARNESS=R): cell by cell only the qwen_phase.py cell differs, by the
       temperature value on the request-body line plus ONE inserted log line after 'model ...'; notebook metadata,
       every other cell field and kernel-metadata.json equal; the patched source compiles;
    B4 '1', '1.00', ' 1.0 ' build the same notebook as '1.0'; 0.6 adds only the log line; 0 and 2 (the bounds) build;
    B5 bad values are refused (exit != 0, the QWEN_TEMP message, no notebook);
    B6 a qwen_phase.py with a second temperature, a second request site, no 0.6 literal or a moved 'model ...' line is
       refused with QWEN_TEMP set (and still builds with it unset).
  2 runtime: the patched qwen_phase.py (the qwen_phase cell of the QWEN_TEMP=1.0 v7.3 scratch build) and the file on disk
    (T 0.6), main() against v8_common.FakeServer (--no-server), the same script for both:
    R1 TB off (version 7 loop): every stage-1 and two-stage commit request carries temperature 1.0, top_p 0.95, top_k 20;
       vs T 0.6: the bodies differ only in temperature, records and submission equal, log lines equal apart from the one
       QWEN_TEMP line (right after 'model ...');
    R2 TB on (--inline-commit, fake venv, concurrency 1): PROBE_TB, the budgeted stage-1 requests (an exact in-stream
       commit), a fallback commit, then version 7 requests after the guard turned TB off: all at 1.0; the same equalities
       vs T 0.6.
  3 qwen_phase.py on disk unchanged (sha 2c8e552c...).
Run: python v8_tests/test_qwen_temp.py
"""
import difflib, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

QP_SHA = "2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5"
W27 = C.ROOT + "/work_2026-10-27"
NB_NAME = "arc-agi2-hybrid-v4.ipynb"
NB7 = C.V7 + "/hybrid_nb_b_v7/" + NB_NAME
PATCHED = W27 + "/forge/outside-in/thinking_budget_state_patched.py"
UPSTREAM = W27 + "/forge/outside-in/vllm_src/vllm_v1_sample_thinking_budget_state.py"
WF_QP = "%%writefile qwen_phase.py\n"
CLEAR = ("HARNESS", "HARNESS_SRC", "A_MIN_CELLS", "ROWS8", "ROUTE_ORDER", "PREFIX_CACHE", "FP8CFG", "INLINE_COMMIT",
         "TB_SRC", "QWEN_TEMP")
RECIPES = [("v73_build", {"ROUTE_ORDER": "r1", "INLINE_COMMIT": "1"}),
           ("v74_build", {"ROUTE_ORDER": "r1", "INLINE_COMMIT": "1", "ROWS8": "1"}),
           ("v73notb_build", {"ROUTE_ORDER": "r1"}),
           ("v74notb_build", {"ROUTE_ORDER": "r1", "ROWS8": "1"})]
BODY_RE = re.compile(r'"temperature": ([0-9.]+), "top_p": 0\.95,$')
MODEL_LOG = '    log(f"model {model_dir}; tasks {tasks_path}'
csrc = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
qp_disk0 = open(C.QP_V8, "rb").read()
C.check("qwen_phase.py on disk is the rehearsed file (sha 2c8e552c)", sha(qp_disk0) == QP_SHA, sha(qp_disk0)[:16])


def tlog(t):
    return f'    log("QWEN_TEMP: temperature {t} on every request (version 7: 0.6; top_p 0.95, top_k 20 unchanged)")'


def temp_diff(a, b, t):
    """b == a with the request body's temperature 0.6 -> t and one QWEN_TEMP log line right after 'model ...'
    (t == '0.6': the log line only). -> (ok, the non-equal opcodes)"""
    A, B = a.split("\n"), b.split("\n")
    ops = [o for o in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes() if o[0] != "equal"]
    ins = [o for o in ops if o[0] == "insert" and o[4] - o[3] == 1 and B[o[3]] == tlog(t)
           and A[o[1] - 1].startswith(MODEL_LOG)]
    rep = [o for o in ops if o[0] == "replace" and o[2] - o[1] == 1 and o[4] - o[3] == 1
           and BODY_RE.search(A[o[1]]) and BODY_RE.search(A[o[1]]).group(1) == "0.6"
           and B[o[3]] == A[o[1]].replace('"temperature": 0.6,', f'"temperature": {t},')]
    want = 1 if t == "0.6" else 2
    return len(ops) == want and len(ins) == 1 and len(rep) == want - 1, [(o[0], o[1], o[2], o[3], o[4]) for o in ops]


# ================================================================ 1 builder (scratch builds)
td_b = tempfile.mkdtemp()
shutil.copytree(C.ROOT + "/work_2026-10-07/v3_push", os.path.join(td_b, "w", "v3_push"))
hd = os.path.join(td_b, "w", "hybrid")
os.makedirs(hd)
shutil.copy(C.HY + "/build_hybrid.py", hd)


def nbuild(qpf=C.QP_V8, qp_text=None, **env_extra):
    """scratch build -> (notebook bytes or None, kernel-metadata bytes or None, stdout + stderr)"""
    if qp_text is not None:
        with open(os.path.join(hd, "qwen_phase.py"), "w", encoding="utf-8", newline="") as f:
            f.write(qp_text)
    else:
        shutil.copy(qpf, os.path.join(hd, "qwen_phase.py"))
    env = {k: v for k, v in os.environ.items() if k not in CLEAR}
    env.update(T_SWITCH_MIN="420", MAX_BATCHED="0", HARNESS_SRC=C.HARNESS_SRC, TB_SRC=PATCHED, **env_extra)
    p, m = (os.path.join(hd, "hybrid_nb", n) for n in (NB_NAME, "kernel-metadata.json"))
    for x in (p, m):
        if os.path.exists(x):
            os.remove(x)
    r = subprocess.run([sys.executable, os.path.join(hd, "build_hybrid.py")], env=env, capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.exists(p)
    return (open(p, "rb").read() if ok else None), (open(m, "rb").read() if ok else None), r.stdout + r.stderr


def qcell(nbb):
    """(index, embedded qwen_phase.py text) of a notebook"""
    cells = json.loads(nbb)["cells"]
    i = [k for k, c in enumerate(cells) if csrc(c).startswith(WF_QP)]
    return (i[0], csrc(cells[i[0]])[len(WF_QP):]) if len(i) == 1 else (None, "")


def only_temp(nb0, nb1, t):
    """nb1 == nb0 cell by cell apart from the qwen_phase cell, whose text is temp_diff(.., t); metadata equal"""
    j0, j1 = json.loads(nb0), json.loads(nb1)
    c0, c1 = j0["cells"], j1["cells"]
    qi, q0 = qcell(nb0)
    _, q1 = qcell(nb1)
    ok, ops = temp_diff(q0, q1, t)
    same = len(c0) == len(c1) and [i for i in range(len(c0)) if c0[i] != c1[i]] == [qi]
    rest = {k: v for k, v in c0[qi].items() if k != "source"} == {k: v for k, v in c1[qi].items() if k != "source"}
    meta = {k: v for k, v in j0.items() if k != "cells"} == {k: v for k, v in j1.items() if k != "cells"}
    return ok and same and rest and meta, (qi, ops, same, rest, meta)


nb7 = open(NB7, "rb").read()
b1 = [nbuild(C.QP_V7, **e)[0] for e in ({}, {"QWEN_TEMP": ""}, {"QWEN_TEMP": "  "})]
C.check("B1 QWEN_TEMP unset / '' / blanks + version 7's qwen_phase.py -> the version-7 notebook byte for byte",
        all(b == nb7 for b in b1), [b == nb7 for b in b1])

base, t10 = {}, {}
for name, flags in RECIPES:
    pre = open(f"{W27}/{name}/{NB_NAME}", "rb").read()
    u, um, _ = nbuild(**flags)
    e, _, _ = nbuild(QWEN_TEMP="", **flags)
    base[name] = (u, um)
    C.check(f"B2 {name}: QWEN_TEMP unset and '' == the prebuilt {name} notebook byte for byte (sha {sha(pre)[:8]})",
            u == pre and e == pre, (sha(u or b"")[:8], sha(e or b"")[:8]))
    t, tm, out = nbuild(QWEN_TEMP="1.0", **flags)
    t10[name] = t
    ok, det = only_temp(u, t, "1.0") if t else (False, out[-300:])
    qi, qt = qcell(t) if t else (None, "")
    try:
        compile(qt, "qwen_phase_t.py", "exec")
        comp = True
    except SyntaxError as x:
        comp = repr(x)
    C.check(f"B3 {name}: QWEN_TEMP=1.0 differs only in the qwen_phase cell, by the body's temperature 0.6 -> 1.0 and "
            "one QWEN_TEMP log line; metadata, kernel-metadata.json and every other cell equal; it compiles; the build "
            "line names QWEN_TEMP 1.0", ok and tm == um and comp is True and "QWEN_TEMP 1.0" in out
            and qt.count('"temperature": 1.0, "top_p": 0.95,') == 1 and '"temperature": 0.6' not in qt, det)

u, _, _ = nbuild(HARNESS="R")
t, _, _ = nbuild(HARNESS="R", QWEN_TEMP="1.0")
ok, det = only_temp(u, t, "1.0") if u and t else (False, None)
C.check("B3 HARNESS=R: QWEN_TEMP=1.0 still patches only the qwen_phase cell (it moves to cell 10 behind the harness cell)",
        ok and qcell(t)[0] == 10, det)

n = base["v73_build"][0]
alt = {v: nbuild(QWEN_TEMP=v, ROUTE_ORDER="r1", INLINE_COMMIT="1")[0] for v in ("1", "1.00", " 1.0 ")}
C.check("B4 QWEN_TEMP '1', '1.00', ' 1.0 ' == '1.0' byte for byte (the value is written as repr(float))",
        all(b == t10["v73_build"] for b in alt.values()), {k: b == t10["v73_build"] for k, b in alt.items()})
s6 = nbuild(QWEN_TEMP="0.6", ROUTE_ORDER="r1", INLINE_COMMIT="1")[0]
ok, det = only_temp(n, s6, "0.6") if s6 else (False, None)
C.check("B4 QWEN_TEMP=0.6: the request body as version 7, only the QWEN_TEMP log line added", ok, det)
bounds = {v: nbuild(QWEN_TEMP=v, ROUTE_ORDER="r1")[0] for v in ("0", "2", ".5")}
C.check("B4 bounds and forms: '0' -> 0.0, '2' -> 2.0, '.5' -> 0.5, each only the temperature + log line",
        all(b is not None and only_temp(base["v73notb_build"][0], b, w)[0]
            for b, w in zip(bounds.values(), ("0.0", "2.0", "0.5"))), {k: b is not None for k, b in bounds.items()})

BAD = ("abc", "-0.1", "-1", "2.5", "2.0001", "nan", "inf", "1e0", "1,0", "+1", "0x1", "1_0", "1.0.0", "1.0 x", "true")
bad = {v: nbuild(QWEN_TEMP=v, ROUTE_ORDER="r1") for v in BAD}
C.check(f"B5 bad values refused (no notebook, the QWEN_TEMP message): {BAD}",
        all(b[0] is None and "QWEN_TEMP must be a float in [0.0, 2.0]" in b[2] for b in bad.values()),
        {k: (b[0] is None, b[2].strip().splitlines()[-1][:80] if b[2].strip() else "") for k, b in bad.items()})

qtxt = qp_disk0.decode("utf-8")
mut = {"a second temperature": qtxt + "\n# temperature for the X1-T notes\n",
       "a second request site": qtxt + "\n_post = lambda s, u: s.post(u)\n",
       "no 0.6 literal": qtxt.replace('"temperature": 0.6,', '"temperature": 0.7,', 1),
       "the 'model ...' log line moved": qtxt.replace('    log(f"model {model_dir}; tasks', '    log(f"model: {model_dir}; tasks', 1)}
C.check("B6 the mutated sources differ from the file", all(m != qtxt for m in mut.values()))
res = {k: nbuild(qp_text=m, QWEN_TEMP="1.0", ROUTE_ORDER="r1") for k, m in mut.items()}
C.check("B6 QWEN_TEMP=1.0 refuses a qwen_phase.py with " + ", ".join(mut) + " (no notebook, an AssertionError)",
        all(r[0] is None and "AssertionError" in r[2] for r in res.values()),
        {k: r[2].strip().splitlines()[-1][:100] for k, r in res.items()})
C.check("B6 the same sources still build with QWEN_TEMP unset (the flag off never looks at qwen_phase.py)",
        all(nbuild(qp_text=m, ROUTE_ORDER="r1")[0] is not None for m in mut.values()))
shutil.rmtree(td_b, ignore_errors=True)

# ================================================================ 2 runtime: patched vs T 0.6 against the FakeServer
td_r = tempfile.mkdtemp()
qp_t_path = os.path.join(td_r, "qwen_phase_t10.py")
with open(qp_t_path, "w", encoding="utf-8", newline="") as f:
    f.write(qcell(t10["v73_build"])[1])
qpT = C.load(qp_t_path, "qp_t10")
qp6 = C.load(C.QP_V8, "qp_t06")
for m in (qpT, qp6):
    m.WD_TICK, m.WD_HEALTH_S, m.RESTART_POLL = 1, 2, 0.5
ch, sol, nv, rf = C.eval2()
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.TOKDIR)
NTB = len(tok(qp6.TB_PHRASE, add_special_tokens=False)["input_ids"])
srv = C.FakeServer(ch)
PROSE = "Let me compare the examples once more and look at what moves where. "
BEHAV = {}


def prose(n):
    out = ""
    while C.ntok(out) < n:
        out += PROSE
    return out


P120 = prose(120)


def is_probe(ent):
    b = ent["body"]
    return b.get("thinking_token_budget") == qp6.TB_PROBE_BUDGET and ent["max_tokens"] == qp6.TB_PROBE_BUDGET + NTB + 256


def script(server, ent):
    if ent["kind"] != "direct":
        return None
    if is_probe(ent):
        return {"length": True}
    if ent["stage"] == "commit":
        return {"text": "[[5, 5], [5, 5]]", "finish": "stop"}
    return {"natural": {"text": P120 + "\n</think>\n\nThe answer:\n[[1, 2], [3, 4]]", "finish": "stop"},
            "length": {"length": True}, "shift1": {"length": True, "tb_shift": 1},
            "closed_long": {"text": P120[:200] + "\n</think>\n\n" + prose(3000) + "\n[[7, 7]]", "finish": "stop"}
            }[BEHAV.get(ent["id"], "natural")]


srv.script = script
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
votes = {k: rf[k]["top_votes"] for k in keys_all if rf[k]["top_votes"] > 0}
routed = qp6.route(ch, votes, 3, tok)
Q12 = [k for k, _, _ in routed[:12]]
PROBE_KEY = min(routed[:12], key=lambda q: q[2])[0]


def fake_sp(d):
    sp = os.path.join(d, "site-packages")
    s = os.path.join(sp, "vllm", "v1", "sample")
    os.makedirs(os.path.join(s, "__pycache__"))
    shutil.copy(UPSTREAM, os.path.join(s, "thinking_budget_state.py"))
    return sp


def one(mod, argv, tag, behav):
    d = os.path.join(td_r, tag)
    os.makedirs(d)
    shutil.copy(C.NVARC, os.path.join(d, "submission.json"))
    C.write_dumps(os.path.join(d, "dumps"), keys_all, nv, rf)
    sp = fake_sp(d)
    mod.vllm_site_packages = lambda: sp
    srv.reset()
    BEHAV.clear()
    BEHAV.update(behav)
    out = C.run_main(mod, ["--submission", os.path.join(d, "submission.json"), "--tasks", C.CH, "--dumps",
                           os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--no-server", "--url", srv.url,
                           "--records", os.path.join(d, "rec.jsonl"), "--server-log", os.path.join(d, "server.log"),
                           "--min-start", "0", "--end-time", time.time() + 3 * 3600] + [str(x) for x in argv])
    p = os.path.join(d, "rec.jsonl")
    recs = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    return out, recs, json.load(open(os.path.join(d, "submission.json"))), list(srv.log)


strip_rec = lambda recs: sorted(json.dumps({k: v for k, v in r.items() if k != "seconds"}, sort_keys=True) for r in recs)  # noqa: E731
bodies = lambda L: sorted((e["id"], e["stage"], json.dumps({k: v for k, v in e["body"].items() if k != "temperature"},  # noqa: E731
                                                          sort_keys=True)) for e in L)
samp = lambda L: sorted({(e["body"].get("temperature"), e["body"].get("top_p"), e["body"].get("top_k")) for e in L})  # noqa: E731


def logset(out):
    total = sum(int(m) for m in re.findall(r"(\d+) attempts changed", out))
    return sorted([re.sub(r"\d+ attempts changed", "<n> attempts changed", l) for l in C.norm_log(out)
                   if not l.startswith("merged ") and not l.startswith("QWEN_TEMP: ")] + [f"total attempts changed {total}"])


def tline(out, t):
    """the QWEN_TEMP line appears once, right after the 'model ...' line"""
    L = C.norm_log(out)
    i = [k for k, l in enumerate(L) if l.startswith("QWEN_TEMP: ")]
    return len(i) == 1 and L[i[0]] == tlog(t).strip()[5:-2] and L[i[0] - 1].startswith("model ")


def compare(tag, rT, r6):
    oT, RT, ST, LT = rT
    o6, R6, S6, L6 = r6
    C.check(f"{tag}: every request at temperature 1.0 (top_p 0.95, top_k 20); the T 0.6 run at 0.6",
            samp(LT) == [(1.0, 0.95, 20)] and samp(L6) == [(0.6, 0.95, 20)], (samp(LT), samp(L6)))
    C.check(f"{tag}: vs T 0.6: request bodies equal apart from temperature, records and submission equal, log lines "
            "equal apart from the QWEN_TEMP line (once, right after 'model ...'; none in the T 0.6 run)",
            len(LT) == len(L6) and bodies(LT) == bodies(L6) and strip_rec(RT) == strip_rec(R6) and ST == S6
            and logset(oT) == logset(o6) and tline(oT, "1.0") and "QWEN_TEMP" not in o6, (len(LT), len(L6)))


st1 = lambda L: [e for e in L if e["kind"] == "direct" and e["stage"] == "think" and not is_probe(e)]  # noqa: E731
com = lambda L: [e for e in L if e["kind"] == "direct" and e["stage"] == "commit"]  # noqa: E731
MIX = dict(zip(Q12, ["natural", "length", "closed_long", "natural", "length", "natural", "length", "natural",
                     "closed_long", "natural", "length", "natural"]))
ARGS = ["--max-outputs", 12, "--think-cap", 1500]
rT = one(qpT, ARGS, "R1T", MIX)
r6 = one(qp6, ARGS, "R16", MIX)
LT = rT[3]
C.check("R1 TB off: 12 stage-1 requests (no budget) and 6 two-stage commit requests (4 forced, 2 continued) were sent",
        len(st1(LT)) == 12 and len(com(LT)) == 6 and not any("thinking_token_budget" in e["body"] for e in LT)
        and sum(r.get("mode") == "forced" for r in rT[1]) == 4, (len(st1(LT)), len(com(LT))))
compare("R1 TB off", rT, r6)

q = [k for k in Q12 if k != PROBE_KEY]
beh = {q[0]: "length", q[1]: "natural", q[2]: "shift1", q[3]: "length", q[4]: "closed_long"}
TBA = ["--max-outputs", 12, "--think-cap", 1500, "--concurrency", 1, "--inline-commit", "--tb-patch", PATCHED]
rT = one(qpT, TBA, "R2T", beh)
r6 = one(qp6, TBA, "R26", beh)
oT, RT, _, LT = rT
RK = {r["key"]: r for r in RT}
s1 = {e["id"]: e for e in st1(LT)}
cq = {e["id"] for e in com(LT)}
C.check("R2 TB on: PROBE_TB OK; q0 an exact in-stream commit (budgeted, no stage-2 request); q2 misplaced -> a fallback "
        "commit and TB off; q3 / q4 then version 7 (no budget) with a two-stage commit",
        "inline commit: ON" in oT and "PROBE_TB OK" in oT and sum(is_probe(e) for e in LT) == 1
        and "thinking_token_budget" in s1[q[0]]["body"] and RK[q[0]].get("tb_exact") is True and q[0] not in cq
        and "thinking_token_budget" in s1[q[2]]["body"] and RK[q[2]].get("tb_fallback") is True and q[2] in cq
        and all("thinking_token_budget" not in s1[k]["body"] for k in q[3:5]) and {q[3], q[4]} <= cq,
        ({k: RK[k].get("mode") for k in q[:5]}, sorted(cq)))
compare("R2 TB on", rT, r6)

C.check("qwen_phase.py on disk unchanged by this test (sha 2c8e552c)", open(C.QP_V8, "rb").read() == qp_disk0)
shutil.rmtree(td_r, ignore_errors=True)
print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
