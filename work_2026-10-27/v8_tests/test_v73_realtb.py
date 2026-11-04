"""Saturday's G-C readouts on REALISTIC TB commit outputs (v8_tests/fixtures/, built by make_realtb_fixtures.py from
version 7's real Kaggle commit + the 10-28 v7.3 real-engine rehearsal R1). CPU only, no network, no Kaggle call.

  * the fixtures on disk are what the builder makes from the real sources, byte for byte (--check);
  * every fixture and mutation through the exact commands saturday_go.py runs at pull (readout_cmds: v8_commit_readout.py
    --mode off --expect-route-order r1 [--inline-commit], rows8_commit_check.py for ROWS8 builds) and saturday_go's own
    verdict_of (PASS / TB_ONLY / FAIL, incl. its QWEN_TEMP line check): the pre-registered verdict, FAIL ids and named
    lines of make_realtb_fixtures.EXPECT (SATURDAY_BUILDS.md 3.4);
  * the good fixtures read 0 FAIL and 0 WARN in every readout line;
  * a mutation that only touches the server log's WARNING Traceback reads exactly the good fixture's lines;
  * the R1 rehearsal itself: 3c names exactly its 13 defect-1 records (the ones whose tb_stream event has t_p0 set and
    t_phrase null), 3b no longer counts them;
  * t_speed_check.py on the real-TB pair: v73t vs v73 at rho 1.25 -> PASS (Q 1.000, 65 matched lines); swapped, a twin
    with a QWEN_TEMP line, a T run without one -> INVALID; a T run 15 % slower -> 1.0625 FAIL.
Run: python v8_tests/test_v73_realtb.py
"""
import json, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.dirname(HERE)
sys.path[:0] = [HERE, W27, os.path.join(HERE, "fixtures")]
import v8_common as C  # noqa: E402
import saturday_go as SG  # noqa: E402
import t_speed_check as TS  # noqa: E402
import make_realtb_fixtures as MF  # noqa: E402

FX = os.path.join(HERE, "fixtures")
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")
DIRS = {"v73": os.path.join(FX, "v73_commit_realtb"), "v74": os.path.join(FX, "v74_commit_realtb"),
        "v73t": os.path.join(FX, "v73t_commit_realtb")}
DIRS.update({n: os.path.join(FX, "realtb_mut", n) for n in MF.MUTATIONS})


def lines(txt):
    """a readout's stdout -> {id: (status, detail)}"""
    out = {}
    for m in re.finditer(r"^(PASS|FAIL|WARN|INFO)\s+(\S+)([^\n]*)", txt, re.M):
        out.setdefault(m.group(2), (m.group(1), m.group(3)))
    return out


def run_readouts(kname, d):
    runs = {}
    for tool, argv in SG.readout_cmds(kname, d):
        r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", env=ENV)
        runs[tool] = r.stdout + r.stderr
    return runs


r = subprocess.run([sys.executable, os.path.join(FX, "make_realtb_fixtures.py"), "--check"], capture_output=True,
                   text=True, encoding="utf-8", env=ENV)
C.check("fixtures on disk == a fresh build from the real sources (make_realtb_fixtures.py --check)",
        r.returncode == 0 and "CHECK OK" in r.stdout, (r.stdout + r.stderr)[-400:])
prov = json.load(open(os.path.join(FX, "realtb_provenance.json"), encoding="utf-8"))
C.check("provenance: version 7's 4 commit files + 5 R1 rehearsal files, 23 fixtures", len(prov["sources"]) == 9
        and len(prov["fixtures"]) == 23 and set(prov["fixtures"]) == set(DIRS), (len(prov["sources"]), len(prov["fixtures"])))
C.check("the v7.3 fixture is real-format: R1's PROBE_TB / route order / ReasoningConfig, Kaggle's NVARC + storage lines",
        all(x in open(MF.log_path(DIRS["v73"]), encoding="utf-8").read() for x in (
            "PROBE_TB OK: key 20270e3b_0, phrase expected at 511, first '</think>' at 530, 788 ids", "route order r1: 122",
            "Pass-A-only score: 3.0", "[storage] copy finished", "commit eval: NVARC only 4 -> hybrid 5"))
        and "'reasoning_config': ReasoningConfig(reasoning_parser=''" in open(os.path.join(DIRS["v73"], "vllm_server.log"),
                                                                             encoding="utf-8").read())

table, GOOD = [], {}
for name, d in DIRS.items():
    kname, want_v, want_f, want_r8, want_l = MF.EXPECT[name]
    runs = run_readouts(kname, d)
    v, det = SG.verdict_of(kname, d, runs)
    L = lines(runs["gc"])
    fails = sorted(k for k, (s, _) in L.items() if s == "FAIL")
    warns = sorted(k for k, (s, _) in L.items() if s == "WARN")
    r8 = re.search(r"^=> (PASS|FAIL)", runs.get("rows8c", ""), re.M)
    r8 = r8.group(1) if r8 else None
    ok = v == want_v and (want_f is None or fails == sorted(want_f)) and r8 == want_r8 and all(
        L.get(k, ("?",))[0] == s for k, s in want_l.items())
    C.check(f"{name}: {want_v} (readout FAIL {want_f if want_f is not None else 'any'}, rows8 {want_r8}, "
            f"{want_l or ''})", ok, (v, fails, warns, r8, {k: L.get(k) for k in want_l}, det[:200]))
    table.append((name, kname, v, fails, warns, r8))
    if name in ("v73", "v74", "v73t"):
        GOOD[name] = L
        bad = {k: s for k, (s, _) in L.items() if s in ("FAIL", "WARN")}
        C.check(f"{name} (good): every readout line PASS or INFO, the rows8 check 0 WARN", not bad and (
            r8 is None or "0 warnings" in runs["rows8c"]), bad)

# the server log's WARNING-level deep_gemm Traceback changes nothing; the notebook copy only WARNs G1
L11 = lines(run_readouts("v73", DIRS["m11_deep_gemm_server"])["gc"])
C.check("m11: a WARNING-level deep_gemm Traceback in vllm_server.log reads exactly the good v7.3 lines",
        {k: s for k, (s, _) in L11.items()} == {k: s for k, (s, _) in GOOD["v73"].items()})
L12 = lines(run_readouts("v73", DIRS["m12_deep_gemm_notebook"])["gc"])
C.check("m12: the same Traceback in the notebook log: G1 WARN ('a Traceback alone WARNs'), nothing else changes",
        {k: s for k, (s, _) in L12.items() if k != "G1"} == {k: s for k, (s, _) in GOOD["v73"].items() if k != "G1"}
        and L12["G1"][0] == "WARN")
L01 = lines(run_readouts("v73", DIRS["m01_defect1_cand"])["gc"])
C.check("m01: 3c names the two defect-1 records (R1's faa9f03d_1 / dd6b8c4b_1: cap 6130, stage1 6145), TB0-TB7 PASS",
        "faa9f03d_1 (cap 6130, stage1 6145" in L01["3c"][1] and "dd6b8c4b_1 (cap 6130, stage1 6145" in L01["3c"][1]
        and all(L01[k][0] == "PASS" for k in ("TB0", "TB1", "TB2", "TB3", "TB4", "TB5", "TB6", "TB7")), L01.get("3c"))
R19 = run_readouts("v74", DIRS["m19_v74_rows8_fallback"]).get("rows8c", "")
C.check("m19: the rows8 check WARNs R4 on build_hybrid's 'rows8 failed ... version 7 batches for the rest' line, PASSes "
        "R1-R3", lines(R19).get("R4", ("?",))[0] == "WARN" and all(lines(R19).get(k, ("?",))[0] == "PASS"
                                                                    for k in ("R1", "R2", "R3")), R19[-400:])
L07 = lines(run_readouts("v73", DIRS["m07_tb_server_fallback"])["gc"])
C.check("m07: 2a reads the plain restart's own start (410 s; 705 s from the first start)",
        L07["2a"][0] == "PASS" and "410 s (705 s from the first start)" in L07["2a"][1], L07.get("2a"))

# the R1 rehearsal itself: 3c == exactly the records whose tb_stream event has t_p0 set and t_phrase null
_, d1 = MF.r1_facts()
r = subprocess.run([sys.executable, os.path.join(HERE, "v8_commit_readout.py"), MF.R1, "--mode", "off",
                    "--expect-route-order", "r1", "--inline-commit"], capture_output=True, text=True, encoding="utf-8",
                   env=ENV)
LR = lines(r.stdout)
named = sorted(re.findall(r"(\w{8}_\d) \(cap", LR.get("3c", ("", ""))[1]))
C.check("R1 rehearsal: 3c WARNs on its 13 defect-1 records (tb_stream t_p0 set, t_phrase null), 3b PASS (11/11 others "
        "parsed); the NVARC-less rehearsal still FAILs 1a / 1b / 8a / G1", LR.get("3c", ("?",))[0] == "WARN"
        and LR["3b"][0] == "PASS" and len(d1) == 13 and set(named) <= set(d1) and "13 defect-1 records" in LR["3b"][1]
        and {k for k, (s, _) in LR.items() if s == "FAIL"} == {"1a", "1b", "8a", "G1"}, (LR.get("3c"), LR.get("3b")))

# t_speed_check on the real-TB pair
v = TS.speed(DIRS["v73t"], DIRS["v73"], 1.25)
C.check("t_speed: v73t vs v73 (identical server logs) at rho 1.25 -> PASS, Q 1.000 over 65 matched lines",
        v["verdict"] == "PASS" and v["q"] == 1.0 and "65 matched lines" in v["measure"], v["line"])
v = TS.speed(DIRS["v73"], DIRS["v73t"], 1.25)
C.check("t_speed: swapped (twin first) -> INVALID", v["verdict"] == "INVALID" and "arguments swapped" in v["line"], v["line"])
v = TS.speed(DIRS["v73t"], DIRS["m13_qwen_temp_non_t"], 1.25)
C.check("t_speed: a twin whose log has a QWEN_TEMP line (m13) -> INVALID", v["verdict"] == "INVALID"
        and "not the T 0.6 twin" in v["line"], v["line"])
v = TS.speed(DIRS["m20_v73t_no_temp"], DIRS["v73"], 1.25)
C.check("t_speed: a T build without its QWEN_TEMP line (m20) -> INVALID", v["verdict"] == "INVALID", v["line"])
with tempfile.TemporaryDirectory() as td:
    slow = TS.scaled_copy(DIRS["v73t"], os.path.join(td, "v73t_slow"), gen=0.85, acc=0.85)
    v = TS.speed(slow, DIRS["v73"], 1.25)
    C.check("t_speed: the T run 15 % slower at matched concurrency -> 1.25 x 0.85 = 1.0625 FAIL",
            v["verdict"] == "FAIL" and abs(v["rho_adj"] - 1.0625) < 2e-3, v["line"])

print("\nVERDICT TABLE (saturday_go.verdict_of on the real readouts)")
print(f"  {'fixture':26s} {'kernel':6s} {'verdict':8s} {'rows8':5s} FAIL ids / WARN ids")
for name, kname, v, fails, warns, r8 in table:
    print(f"  {name:26s} {kname:6s} {v:8s} {r8 or '-':5s} {fails or '-'} / {warns or '-'}")
print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
