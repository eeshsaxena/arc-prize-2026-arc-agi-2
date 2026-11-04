"""saturday_go.py (the Saturday 10-31 driver) against the fake kaggle CLI v8_tests/fake_kaggle.py. CPU only, no network,
nothing pushed or submitted: every run sets SATGO_TEST=1 + SATGO_KAGGLE=<the fake>, so the real CLI is refused, and a
private state file / sat_out / push-dir tree (SATGO_W27) under a temp dir. The commit fixtures are copies of the REAL
version-7 commit output (work_2026-10-23/v4b_v7_commit) edited the way test_v73_readout_off.py edits them (r1 line, TB
lines, records, server reasoning_config), plus a ROWS8 edit (36a08778 DFS 832 -> 672 s, total 950 s, a 'rows8: 8 rows'
line) and a QWEN_TEMP line; the rows8 bench output is rows8_readout.synth(); the real readouts run on all of them.
  A  full sequence: dry-run preflight (no call, no state), push before the reset refused, preflight, push 1 fills the 2
     assumed slots (v73, v74), push 1 again pushes nothing, go pulls both (PASS) and pushes rows8 + x1t, decide WAITs for
     G-R with v7.3 as the ready fallback, go reads G-R PASS + X1TK GO -> S1 = v7.4 at T 0.6 + 'push 2 --only v74t',
     the twin's G-C, then S2 / S3 from submission listings (G-H, the twin overlay, draw numbers, picks by offline EV
     not by public score)
  B  refusals: concurrency (wave stops, recorded, no loop, the retry pushes the rest), quota, invalid-sources warning
  C  a failed commit (ERROR + G1 FAIL) and the TB-only branch: v7.4 TB_ONLY -> go --auto-wave2 pushes v7.4-noTB ->
     S1 = v7.4-noTB; a T build without its QWEN_TEMP line FAILs
  D  missing output (MISSING + the re-pull / repush action), a missing X1-T readout (READOUT_MISSING -> T 0.6, then
     pull --no-download once it exists), a preflight FAIL blocks push
  E  resume: a new process continues from the state file; a lost state file: the pushed kernels are found remotely and
     not pushed again (and they take the slots); stale and live lock files
  F  no submit path: grep / AST of saturday_go.py, run() refuses a submit argv, and no fake log holds a submit call
  G  decide rules in process: SATURDAY_BUILDS 3.3 rows 1-4, waits, the T0 + 9 h cutoff, no pre-registered S1, the twin
     overlay for every X1TK verdict and the speed rule (c) (t_speed_check.py on the pulled commit outputs: equal speed
     -> the twin, a T run 20 % slower -> T 0.6, no pulled output -> T 0.6), the EV at the speed-adjusted rho, S2 after
     an unhealthy S1 (ask Eesh), the twin push while S1 scores, S1 stays T 0.6 even when GO + its G-C + speed are all
     in, the rho read from the real x1tk_readout.py verdict line, and the 10-28 scope rules (timeline review): S3 waits
     for S2, no S4, no command on a failed listing, early arming only once the choice is final, no first T draw at S3
Run: python v8_tests/test_saturday_go.py
"""
import argparse, ast, contextlib, io, json, os, re, shutil, subprocess, sys, tempfile, time

os.environ["SATGO_EV_POLICY"] = "0"  # these tests pin the 10-28 rules; the 10-31 policy: test_policy_1031.py

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, W27)
sys.path.insert(0, os.path.join(W27, "forge", "nvarc-stage", "kaggle_bench"))
import v8_common as C  # noqa: E402
import v8_commit_readout as RO  # noqa: E402
import t_speed_check as TS  # noqa: E402
import rows8_readout as R8  # noqa: E402

GO = os.path.join(W27, "saturday_go.py")
FAKE = os.path.join(HERE, "fake_kaggle.py")
V7C = C.ROOT + "/work_2026-10-23/v4b_v7_commit"
V7LOG = "arc-agi2-hybrid-v4b.log"
RL = "route order r1: 167 routed outputs, 0 route() exceptions (v7 key kept); first ['0934a4d8_0']"
TBSUM = "inline commit: forced 8, exact 8, fallbacks 0, guard on; watchdog: 0 lost streams, 0 restarts"
CLEAN = [{"type": "start", "t0_epoch": 1.0, "uptime_s": 25200.0, "uptime_epoch": 1.2},
         {"type": "commit", "key": "d35bdbdc_0", "via": "abort", "forced": True, "prompt_tokens": 8500, "t": 9.0,
          "seconds": 20.0, "tokens": 310, "ttft": 3.0}]
BUILDS = ["v73_build", "v74_build", "v73notb_build", "v74notb_build"]
TBUILDS = {"v73t_build": ("v73_build", "arc-agi2-hybrid-v73t"), "v74t_build": ("v74_build", "arc-agi2-hybrid-v74t"),
           "v73notb_t_build": ("v73notb_build", "arc-agi2-hybrid-v73notbt"),
           "v74notb_t_build": ("v74notb_build", "arc-agi2-hybrid-v74notbt")}
HDR = "ref,fileName,date,description,status,publicScore,privateScore\n"
V7ROWS = ('57675966,submission.json,2026-10-26 18:59:30,hybrid-v4b version 7 draw 2 (34.72 config): v6,'
          'SubmissionStatus.COMPLETE,34.86,\n'
          '57592836,submission.json,2026-10-24 11:33:37,"hybrid-v4b version 7: v6 (storage insurance, 3-vote merge)",'
          'SubmissionStatus.COMPLETE,34.72,\n')
REAL_STATE = os.path.join(W27, "saturday_state.json")
real_state_before = os.path.exists(REAL_STATE)
sha = lambda p: __import__("hashlib").sha256(open(p, "rb").read()).hexdigest()  # noqa: E731


# ---------------------------------------------------------------- fixtures
def commit_fixture(dst, slug, tb=False, rows8=False, temp=None, fail=False):
    """a v7.x commit output: version 7's real commit + the r1 line + a clean timing file; tb: the TB lines, records and
    server reasoning_config of a good --inline-commit run; rows8: 36a08778 faster + a 'rows8: 8 rows' line; temp: the
    QWEN_TEMP line; fail: no qwen 'done' line (G1 FAIL)"""
    shutil.copytree(V7C, dst)
    L = json.load(open(os.path.join(dst, V7LOG), encoding="utf-8"))
    idx = lambda key: next(j for j, e in enumerate(L) if key in e["data"])  # noqa: E731
    i = idx("routing:")
    pre = L[i]["data"].split("[qwen +")[0]
    L.insert(i + 1, dict(L[i], data=pre + "[qwen +0.1m] " + RL + "\r\n"))
    if temp is not None:
        L.insert(i + 1, dict(L[i], data=pre + f"[qwen +0.0m] QWEN_TEMP: temperature {temp} on every request (version 7: "
                                              "0.6; top_p 0.95, top_k 20 unchanged)\r\n"))
    if tb:
        j = idx("final merge:")
        L[j:j] = [dict(L[i], data=pre + "[qwen +0.2m] inline commit: ON\r\n"),
                  dict(L[i], data=pre + "[qwen +7.9m] PROBE_TB OK: key faa9f03d_1, phrase expected at 511, first "
                                        "'</think>' at 511, 532 ids, finish length, 25s\r\n")]
        k = idx("final merge:")
        L.insert(k + 1, dict(L[k], data=pre + "[qwen +23.5m] " + TBSUM + "\r\n"))
        R = [json.loads(l) for l in open(os.path.join(dst, "qwen_records.jsonl"))]
        for r in R:
            r["tb"] = True
            if r.get("mode") == "forced":
                r.update(tb_exact=True, tb_p0=17000)
        with open(os.path.join(dst, "qwen_records.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in R)
        p = os.path.join(dst, "vllm_server.log")
        s = open(p, "rb").read().decode("utf-8", "ignore")
        rc = "'reasoning_config': ReasoningConfig(reasoning_parser='', reasoning_start_str='<think>', " \
             "reasoning_end_str='" + RO.TB_PHRASE.replace("\n", "\\n") + "'), "
        open(p, "wb").write(s.replace("'max_num_seqs': 24,", rc + "'max_num_seqs': 24,", 1).encode("utf-8"))
    if rows8:
        d = idx("[Rank 2] decoding ['36a08778_1.transpose.permute5980213764")
        L[d] = dict(L[d], time=1215.909138326 - 70.0)  # DFS 832.2 -> 671.8 s
        f = idx("[Rank 2] finished 36a08778 in 1142.5s")
        L[f] = dict(L[f], data=L[f]["data"].replace("1142.5s", "950.0s"))
        s = idx("[Rank 2] training stats for puzzle 36a08778")
        L.insert(s + 1, dict(L[s], data="[Rank 2] rows8: 8 rows, 2 batches merged (36a08778)\r\n"))
    if fail:
        L = [e for e in L if not re.search(r"\[qwen \+[\d.]+m\] done", e["data"])]
    with open(os.path.join(dst, "qwen_records_timing.jsonl"), "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in CLEAN)
    json.dump(L, open(os.path.join(dst, slug + ".log"), "w", encoding="utf-8"))
    os.remove(os.path.join(dst, V7LOG))
    return dst


def bench_fixture(dst, **kw):
    os.makedirs(os.path.join(dst, "rows8"))
    with open(os.path.join(dst, "rows8", "rows8_r0.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in R8.synth(**kw))
    open(os.path.join(dst, "arc-rows8-bench.log"), "w").write("[]")
    return dst


def x1t_fixture(dst, verdict):
    os.makedirs(dst)
    open(os.path.join(dst, "x1t_verdict.txt"), "w").write(verdict)
    open(os.path.join(dst, "arc-x1t-temp.log"), "w").write("[]")
    return dst


FX = {}


def make_fixtures(td):
    f = lambda n: os.path.join(td, "fx", n)  # noqa: E731
    FX.update(
        v73_pass=commit_fixture(f("v73_pass"), "arc-agi2-hybrid-v73", tb=True),
        v74_pass=commit_fixture(f("v74_pass"), "arc-agi2-hybrid-v74", tb=True, rows8=True),
        v74_tbonly=commit_fixture(f("v74_tbonly"), "arc-agi2-hybrid-v74", rows8=True),
        v74notb_pass=commit_fixture(f("v74notb_pass"), "arc-agi2-hybrid-v74notb", rows8=True),
        v73_fail=commit_fixture(f("v73_fail"), "arc-agi2-hybrid-v73", tb=True, fail=True),
        v74t_pass=commit_fixture(f("v74t_pass"), "arc-agi2-hybrid-v74t", tb=True, rows8=True, temp="1.0"),
        v74t_notemp=commit_fixture(f("v74t_notemp"), "arc-agi2-hybrid-v74t", tb=True, rows8=True),
        v74t_slow=TS.scaled_copy(commit_fixture(f("v74t_slow0"), "arc-agi2-hybrid-v74t", tb=True, rows8=True, temp="1.0"),
                                 f("v74t_slow"), gen=0.8, acc=0.8),  # speed rule (c): 1.31 x 0.80 = 1.05 < 1.10
        rows8_pass=bench_fixture(f("rows8_pass")), rows8_fail=bench_fixture(f("rows8_fail"), ratio=0.85),
        x1t_go=x1t_fixture(f("x1t_go"), "GO H 17/48, rho 1.31, lb80 1.05"),
        x1t_nogo=x1t_fixture(f("x1t_nogo"), "NO-GO H 13/48, rho 0.95"))


def make_w27(root):
    """a private push-dir tree: the four READY base builds byte for byte, four stand-in T builds (sha recorded in this
    tree's saturday_builds.json), the rows8 bench and a stand-in X1-T-K dir with a fake x1tk_readout.py"""
    recs = {}
    for b in BUILDS:
        shutil.copytree(os.path.join(W27, b), os.path.join(root, b))
        recs[b] = {"notebook_sha256": sha(os.path.join(root, b, "arc-agi2-hybrid-v4.ipynb"))}
    for t, (b, slug) in TBUILDS.items():
        os.makedirs(os.path.join(root, t))
        nb = open(os.path.join(W27, b, "arc-agi2-hybrid-v4.ipynb"), "rb").read() + b"\n"
        open(os.path.join(root, t, "arc-agi2-hybrid-v4.ipynb"), "wb").write(nb)
        m = json.load(open(os.path.join(W27, b, "kernel-metadata.json")))
        m.update(id="eeshsaxena/" + slug, title=slug)
        json.dump(m, open(os.path.join(root, t, "kernel-metadata.json"), "w"), indent=2)
        recs[t] = {"notebook_sha256": sha(os.path.join(root, t, "arc-agi2-hybrid-v4.ipynb"))}
    json.dump({"builds": recs}, open(os.path.join(root, "saturday_builds.json"), "w"))
    kb = os.path.join(root, "forge", "nvarc-stage", "kaggle_bench")
    os.makedirs(kb)
    for n in ("kernel-metadata.json", "rows8_bench.py"):
        shutil.copy(os.path.join(W27, "forge", "nvarc-stage", "kaggle_bench", n), kb)
    x = os.path.join(root, "x1t_kaggle")
    os.makedirs(x)
    m = json.load(open(os.path.join(W27, "v73_build", "kernel-metadata.json")))
    m.update(id="eeshsaxena/arc-x1t-temp", title="arc-x1t-temp", code_file="x1t.py", kernel_type="script",
             kernel_sources=["eeshsaxena/qwen38-vllm0271-py312"], model_sources=[m["model_sources"][0]])
    json.dump(m, open(os.path.join(x, "kernel-metadata.json"), "w"), indent=2)
    open(os.path.join(x, "x1t.py"), "w").write("print('x1t stand-in')\n")
    open(os.path.join(x, "x1tk_readout.py"), "w").write(
        "import os, sys\np = os.path.join(sys.argv[1], 'x1t_verdict.txt')\nprint('X1TK readout (test stand-in)')\n"
        "print('X1TK VERDICT: ' + (open(p).read().strip() if os.path.exists(p) else 'INVALID no traces'))\n")
    return root


# ---------------------------------------------------------------- a sandbox per scenario
class Box:
    def __init__(self, td, name, preflight_ok=True):
        self.d = os.path.join(td, name)
        os.makedirs(self.d)
        self.w27 = make_w27(os.path.join(self.d, "w27"))
        self.sc_path, self.log = os.path.join(self.d, "scenario.json"), os.path.join(self.d, "fake_calls.jsonl")
        self.sc = {"push": {}, "status": {"eeshsaxena/arc-agi2-hybrid-v4b": ["COMPLETE"]}, "output": {},
                   "exists": ["eeshsaxena/arc-agi2-hybrid-v4b"], "subs_csv": HDR + V7ROWS,
                   "nosession": ["eeshsaxena/arc-rows8-bench"]}  # the real 10-28 state (quota-refused push 10-27)
        self.write()
        for n, ok in (("inputs", True), ("builds", preflight_ok)):
            open(os.path.join(self.d, f"fake_{n}.py"), "w").write(
                "print('PASS stand-in check')\nprint('RESULT ALL PASS')\n" if ok else
                "import sys\nprint('FAIL v74_build: stand-in failure')\nprint('RESULT FAILED')\nsys.exit(1)\n")
        self.env = dict(os.environ, SATGO_TEST="1", SATGO_KAGGLE=FAKE, SATGO_W27=self.w27,
                        SATGO_STATE=os.path.join(self.d, "state.json"), SATGO_OUT=os.path.join(self.d, "sat_out"),
                        SATGO_INPUTS_CHECK=os.path.join(self.d, "fake_inputs.py"),
                        SATGO_BUILDS_CHECK=os.path.join(self.d, "fake_builds.py"), SATGO_NOW="2026-10-31T00:05:00Z",
                        FAKE_KAGGLE_SCENARIO=self.sc_path, FAKE_KAGGLE_LOG=self.log, PYTHONIOENCODING="utf-8")

    def write(self):
        json.dump(self.sc, open(self.sc_path, "w"))

    def status(self, **kv):
        for k, v in kv.items():
            self.sc["status"]["eeshsaxena/" + SLUG[k]] = [v]
        self.write()

    def output(self, **kv):
        for k, v in kv.items():
            self.sc["output"]["eeshsaxena/" + SLUG[k]] = v
        self.write()

    def __call__(self, *args, now=None):
        env = dict(self.env, SATGO_NOW=now or self.env["SATGO_NOW"])
        p = subprocess.run([sys.executable, GO] + list(args), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, cwd=C.ROOT, timeout=900)
        return p.returncode, p.stdout + p.stderr

    def calls(self, kind=None):
        if not os.path.exists(self.log):
            return []
        c = [json.loads(l) for l in open(self.log, encoding="utf-8")]
        return [x for x in c if kind is None or ("argv" in x and " ".join(x["argv"][:2]) == kind)]

    def state(self):
        return json.load(open(self.env["SATGO_STATE"], encoding="utf-8"))

    def k(self, name):
        return self.state()["kernels"].get(name, {})


SLUG = {"v73": "arc-agi2-hybrid-v73", "v74": "arc-agi2-hybrid-v74", "rows8": "arc-rows8-bench", "x1t": "arc-x1t-temp",
        "v73notb": "arc-agi2-hybrid-v73notb", "v74notb": "arc-agi2-hybrid-v74notb", "v74t": "arc-agi2-hybrid-v74t",
        "v73t": "arc-agi2-hybrid-v73t"}
ALL_BOXES = []


def line(out, key):
    return next((l for l in out.splitlines() if key in l), "")


with tempfile.TemporaryDirectory() as td:
    make_fixtures(td)

    # ------------------------------------------------------------ A: the full sequence
    b = Box(td, "A")
    ALL_BOXES.append(b)
    rc, out = b("preflight", "--dry-run")
    C.check("A dry-run preflight: rc 0, prints the 3 commands, no fake call, no state file, lists wave 1",
            rc == 0 and out.count("DRY-RUN would run") == 3 and not b.calls() and not os.path.exists(b.env["SATGO_STATE"])
            and "will be pushed by `push 1`" in out and "v73 (v7.3), v74 (v7.4), rows8" in out, out[-600:])
    rc, out = b("push", "1", now="2026-10-30T20:00:00Z")
    C.check("A push before the reset: NOT pushing, no fake call", "NOT pushing" in out and not b.calls(), out[-300:])
    rc, out = b("preflight")
    C.check("A preflight with the stand-in checks + fake CLI: PASS, recorded in the state, auth read COMPLETE",
            rc == 0 and "PREFLIGHT PASS" in out and b.state()["preflight"][-1]["result"] == "PASS"
            and "hybrid-v4b reads COMPLETE" in out, out[-500:])
    b.status(v73="RUNNING", v74="RUNNING")
    rc, out = b("push", "1")
    pushes = b.calls("kernels push")
    C.check("A push 1: v73 then v74 pushed (version 1), rows8 + x1t wait for a slot (assumed limit 2)",
            [json.load(open(os.path.join(c["argv"][3], "kernel-metadata.json")))["id"] for c in pushes]
            == ["eeshsaxena/arc-agi2-hybrid-v73", "eeshsaxena/arc-agi2-hybrid-v74"]
            and b.k("v73")["version"] == 1 and b.k("v74")["version"] == 1 and "rows8: waiting for a free slot" in out
            and "x1t: waiting for a free slot" in out and b.state()["t0"] is not None, out[-800:])
    rc, out = b("status")
    C.check("A status: both RUNNING, expected landing printed, NEXT says wave 1 waits",
            "RUNNING" in line(out, "  v73 ") and "~" in line(out, "  v73 ") and "wave 1 waiting for a slot" in out,
            out[-800:])
    rc, out = b("push", "1")
    C.check("A push 1 again with both running: no new push call", len(b.calls("kernels push")) == 2, out[-300:])
    b.status(v73="COMPLETE", v74="COMPLETE", rows8="RUNNING", x1t="RUNNING")
    b.output(v73=FX["v73_pass"], v74=FX["v74_pass"])
    rc, out = b("go", now="2026-10-31T01:40:00Z")
    C.check("A go #1: pulls v73 + v74 (both PASS with the real readouts), pushes rows8 + x1t, S1 WAITs for v7.4 "
            "(G-R) with v7.3 as the ready fallback, no APPROVAL line yet",
            b.k("v73")["verdict"] == "PASS" and b.k("v74")["verdict"] == "PASS" and b.k("rows8")["version"] == 1
            and b.k("x1t")["version"] == 1 and "WAIT for v7.4" in out and "ready fallback" in out
            and "v7.3" in line(out, "ready fallback") and "APPROVAL" not in out
            and os.path.exists(os.path.join(b.env["SATGO_OUT"], "v74_readouts", "rows8c.txt")),
            {k: b.k(k).get("verdict") for k in ("v73", "v74")} | {"out": out[-1500:]})
    b.status(rows8="COMPLETE", x1t="COMPLETE")
    b.output(rows8=FX["rows8_pass"], x1t=FX["x1t_go"])
    rc, out = b("go", now="2026-10-31T03:30:00Z")
    C.check("A go #2: G-R PASS (+0.45), X1TK GO; S1 = v7.4 at T 0.6 (S1 is never a T twin, rule 2 of 10-28), go "
            "pushes v74t itself (plain go, as the crons run it), APPROVAL = submit_poller.sh 1 30 arc-agi2-hybrid-v74",
            b.k("rows8")["verdict"] == "PASS" and b.k("rows8").get("booking") == "+0.45" and b.k("x1t")["verdict"] == "GO"
            and "S1: v7.4  <- G-R PASS" in out and "auto-wave2: pushing v74t first" in out and b.k("v74t")["version"] == 1
            and "S1 is never a T twin" in out
            and line(out, "APPROVAL NEEDED").endswith("bash work_2026-10-07/hybrid/submit_poller.sh 1 30 arc-agi2-hybrid-v74"),
            out[-1500:])
    b.status(v74t="COMPLETE")
    b.output(v74t=FX["v74t_pass"])
    rc, out = b("push", "2", "--only", "v74t")
    rc2, out2 = b("pull", "v74t")
    C.check("A push 2 --only v74t (already pushed by go: nothing new), pull v74t: PASS incl. the QWEN_TEMP 1.0 line",
            b.k("v74t")["version"] == 1 and b.k("v74t")["verdict"] == "PASS" and "QWEN_TEMP line 1.0" in b.k("v74t")["detail"],
            out[-300:] + out2[-500:])
    csv_path = os.path.join(b.d, "subs.csv")
    open(csv_path, "w").write(HDR + "60000001,submission.json,2026-10-31 04:00:00,hybrid-v74 version 1: v7.4,"
                              "SubmissionStatus.PENDING,,\n" + V7ROWS)
    rc, out = b("decide", "--subs-csv", csv_path)
    C.check("A decide with S1 pending: S2 WAITs for S1 to land, no APPROVAL; picks = the two v7 draws (only healthy)",
            "S2: -  <- WAIT: S1 (60000001) is still scoring" in out and "APPROVAL" not in out
            and "57592836" in line(out, "PICKS") and "57675966" in line(out, "PICKS"), out[-900:])
    open(csv_path, "w").write(HDR + "60000001,submission.json,2026-10-31 04:00:00,hybrid-v74 version 1: v7.4,"
                              "SubmissionStatus.COMPLETE,33.90,\n" + V7ROWS)
    rc, out = b("decide", "--subs-csv", csv_path)
    pk = line(out, "PICKS")
    C.check("A S1 healthy (33.90 >= 31): S2 = the T 1.0 twin (X1TK GO + its own G-C PASS) as a first draw; picks put "
            "v7.4 (33.90) above v7 draw 2 (34.86): offline EV, not public score",
            "S2: v7.4  <- S1 healthy" in out and "-> the T 1.0 twin" in out
            and "T SPEED: PASS speed-adjusted rho 1.310 = X1-T-K rho 1.31 x Q 1.000 (decode tok/s" in out
            and line(out, "APPROVAL NEEDED").endswith("submit_poller.sh 1 30 arc-agi2-hybrid-v74t")
            and pk.index("60000001") < pk.index("57592836") and "57675966" not in pk, out[-900:])
    open(csv_path, "w").write(HDR + "60000002,submission.json,2026-11-01 02:00:00,hybrid-v74t version 1: v7.4 T1.0,"
                              "SubmissionStatus.COMPLETE,35.00,\n60000001,submission.json,2026-10-31 04:00:00,"
                              "hybrid-v74 version 1: v7.4,SubmissionStatus.COMPLETE,33.90,\n" + V7ROWS)
    rc, out = b("decide", "--subs-csv", csv_path)
    C.check("A S3: another draw of the leader by offline EV (v7.4 T1.0, +1.85: T booked at the speed-adjusted rho "
            "1.31 = +0.87) -> 'submit_poller.sh 1 30 "
            "arc-agi2-hybrid-v74t 2'; picks = v74t then v74",
            "S3: v7.4 T1.0  <- another draw of the leader" in out
            and line(out, "APPROVAL NEEDED").endswith("submit_poller.sh 1 30 arc-agi2-hybrid-v74t 2")
            and re.search(r"PICKS.*60000002 v7.4 T1.0 \(EV \+1.85\); 60000001 v7.4 \(EV \+0.98\)", out), out[-900:])
    open(csv_path, "w").write(HDR + "60000001,submission.json,2026-10-31 04:00:00,hybrid-v74 version 1: v7.4,"
                              "SubmissionStatus.COMPLETE,28.10,\n" + V7ROWS)
    rc, out = b("decide", "--subs-csv", csv_path)
    C.check("A S1 unhealthy (28.1 < 31): outside the 10-28 scope (S2/S3 = further draws of a healthy config): ask Eesh, "
            "no APPROVAL line, runbook 4.4's v7.3 fallback named",
            "S2: -  <- S1 unhealthy" in out and "ask Eesh" in line(out, "S2: -") and "v7.3 version 1" in line(out, "S2: -")
            and "APPROVAL" not in out, out[-700:])

    # ------------------------------------------------------------ B: refusals
    b = Box(td, "B")
    ALL_BOXES.append(b)
    b("preflight")
    b.sc["push"] = {"eeshsaxena/arc-agi2-hybrid-v74": ["concurrency", "ok"]}
    b.status(v73="RUNNING", v74="RUNNING", rows8="RUNNING", x1t="RUNNING")
    t0 = time.time()
    rc, out = b("push", "1", "--max-active", "4")
    C.check("B concurrency refusal: v73 pushed, v74 refused_concurrency, the wave stops (rows8, x1t not tried), "
            "recorded, no loop (< 60 s)",
            len(b.calls("kernels push")) == 2 and b.k("v74")["pushes"][-1]["result"] == "refused_concurrency"
            and b.k("v74")["version"] is None and "rows8" not in b.state()["kernels"] and "wave stopped at v74" in out
            and time.time() - t0 < 60, out[-600:])
    rc, out = b("status")
    C.check("B status shows v74 REFUSED and NEXT push 1", "REFUSED (refused_concurrency)" in line(out, "  v74 ")
            and "push 1:" in out, out[-600:])
    rc, out = b("push", "1", "--max-active", "4")
    C.check("B retry: v74 (version 1), rows8 and x1t pushed; v73 not pushed again",
            len(b.calls("kernels push")) == 5 and all(b.k(n)["version"] == 1 for n in ("v73", "v74", "rows8", "x1t")),
            out[-600:])
    b = Box(td, "B2")
    ALL_BOXES.append(b)
    b("preflight")
    b.sc["push"] = {"eeshsaxena/arc-agi2-hybrid-v73": ["quota"], "eeshsaxena/arc-agi2-hybrid-v74": ["sources"]}
    b.write()
    rc, out = b("push", "1")
    C.check("B quota refusal: v73 refused_quota, wave stops after 1 push call",
            len(b.calls("kernels push")) == 1 and b.k("v73")["pushes"][-1]["result"] == "refused_quota", out[-400:])
    b.sc["push"]["eeshsaxena/arc-agi2-hybrid-v73"] = ["ok"]
    b.status(v73="RUNNING", v74="RUNNING")
    rc, out = b("push", "1")
    C.check("B invalid-sources warning at push: recorded, status flags it",
            b.k("v74")["pushes"][-1].get("warning") == "invalid sources" and "INVALID SOURCES" in b("status")[1], out[-400:])

    # ------------------------------------------------------------ C: a failed commit and the TB-only branch
    b = Box(td, "C")
    ALL_BOXES.append(b)
    b("preflight")
    b.status(v73="RUNNING", v74="RUNNING")
    b("push", "1")
    b.status(v73="ERROR", v74="COMPLETE", rows8="RUNNING", x1t="RUNNING")
    b.output(v73=FX["v73_fail"], v74=FX["v74_tbonly"])
    rc, out = b("go", "--no-auto-wave2", now="2026-10-31T01:40:00Z")
    C.check("C go --no-auto-wave2: v73 ERROR -> pulled, FAIL (G1); v74 TB_ONLY (TB0 only, rows8 check PASS); S1 WAITs "
            "on the v7.4-noTB row and asks for push 2 --only v74notb; rows8 pushed, x1t held back (its slot is kept for "
            "v74notb)",
            b.k("v73")["verdict"] == "FAIL" and "G1" in b.k("v73")["detail"] and b.k("v74")["verdict"] == "TB_ONLY"
            and "rows8 check PASS" in b.k("v74")["detail"] and "WAIT for v7.4-noTB" in out
            and "push 2 --only v74notb" in out and "v74notb" not in b.state()["kernels"]
            and b.k("rows8")["version"] == 1 and b.k("x1t").get("version") is None
            and "x1t: waiting for a free slot (limit 2; reserved for v74notb" in out,
            {k: b.k(k).get("detail") for k in ("v73", "v74")} | {"out": out[-1200:]})
    b.status(rows8="COMPLETE", x1t="RUNNING", v74notb="RUNNING")
    b.output(rows8=FX["rows8_pass"])
    rc, out = b("go", now="2026-10-31T03:30:00Z")  # plain go (the crons): pushes the wave-2 kernels decide asks for
    order = [json.load(open(os.path.join(c["argv"][3], "kernel-metadata.json")))["id"].split("/")[1]
             for c in b.calls("kernels push")]
    C.check("C go (auto-wave2 is the default): G-R PASS; v7.4-noTB pushed automatically FIRST (the pre-registered "
            "branch), then x1t",
            b.k("rows8")["verdict"] == "PASS" and b.k("v74notb")["version"] == 1 and b.k("x1t")["version"] == 1
            and order[-2:] == ["arc-agi2-hybrid-v74notb", "arc-x1t-temp"] and "auto-wave2: pushing v74notb" in out,
            (order, out[-1200:]))
    b.status(v74notb="COMPLETE", x1t="COMPLETE")
    b.output(v74notb=FX["v74notb_pass"], x1t=FX["x1t_nogo"])
    rc, out = b("go", now="2026-10-31T05:30:00Z")
    C.check("C go: v7.4-noTB PASS -> S1 = v7.4-noTB by row 3, X1TK NO-GO -> T 0.6, APPROVAL for "
            "arc-agi2-hybrid-v74notb version 1",
            b.k("v74notb")["verdict"] == "PASS" and b.k("x1t")["verdict"] == "NO-GO"
            and "S1: v7.4-noTB  <- G-R PASS, v7.4's G-C fails only on TB0-TB5" in out
            and "T 0.6 (X1TK NO-GO)" in out
            and line(out, "APPROVAL NEEDED").endswith("submit_poller.sh 1 30 arc-agi2-hybrid-v74notb"), out[-1200:])
    b.status(v74t="COMPLETE")
    b.output(v74t=FX["v74t_notemp"])
    b("push", "2", "--only", "v74t")
    b("pull", "v74t")
    C.check("C a T build whose log has no QWEN_TEMP line FAILs (its G-C cannot certify T 1.0)",
            b.k("v74t")["verdict"] == "FAIL" and "QWEN_TEMP line none WRONG" in b.k("v74t")["detail"], b.k("v74t"))

    # ------------------------------------------------------------ D: missing output, missing readout, preflight FAIL
    b = Box(td, "D")
    ALL_BOXES.append(b)
    b("preflight")
    b.status(v73="COMPLETE", v74="RUNNING")
    b.output(v73=None)
    b("push", "1")
    rc, out = b("pull", "v73")
    rc2, out2 = b("decide")
    C.check("D missing output: v73 MISSING (nothing downloaded), decide asks to pull again / repush",
            b.k("v73")["verdict"] == "MISSING" and "pull v73 again; if still MISSING: push 1 --repush v73" in out2,
            out[-300:] + out2[-800:])
    b.status(v74="COMPLETE", x1t="COMPLETE", rows8="RUNNING")
    b.output(v74=FX["v74_pass"], x1t=FX["x1t_go"])
    b("go", now="2026-10-31T01:40:00Z")
    os.rename(os.path.join(b.w27, "x1t_kaggle", "x1tk_readout.py"), os.path.join(b.w27, "x1t_kaggle", "ro.bak"))
    rc, out = b("pull", "x1t")
    rc2, out2 = b("decide")
    C.check("D missing X1-T readout: READOUT_MISSING, the gate table says so, temperature stays 0.6",
            b.k("x1t")["verdict"] == "READOUT_MISSING" and "READOUT_MISSING" in line(out2, "X1-T-K"), out[-300:] + out2[-900:])
    os.rename(os.path.join(b.w27, "x1t_kaggle", "ro.bak"), os.path.join(b.w27, "x1t_kaggle", "x1tk_readout.py"))
    n_out = len(b.calls("kernels output"))
    rc, out = b("pull", "x1t", "--no-download")
    C.check("D pull x1t --no-download once the readout exists: GO, no new download",
            b.k("x1t")["verdict"] == "GO" and len(b.calls("kernels output")) == n_out, out[-300:])
    b = Box(td, "D2", preflight_ok=False)
    ALL_BOXES.append(b)
    rc, out = b("push", "1")
    C.check("D preflight FAIL blocks the push (auto preflight, no push call), the FAIL line is printed",
            "PREFLIGHT FAIL" in out and "NOT pushing: preflight FAIL" in out and not b.calls("kernels push")
            and "FAIL v74_build: stand-in failure" in out, out[-600:])

    # ------------------------------------------------------------ E: resume, lost state, locks
    b = Box(td, "E")
    ALL_BOXES.append(b)
    b("preflight")
    b.status(v73="RUNNING", v74="RUNNING")
    b("push", "1")
    rc, out = b("status")  # a new process = a restarted session
    C.check("E resume: a new process reads the state: v73/v74 version 1 RUNNING, push 1 pushes nothing new",
            "RUNNING" in line(out, "  v74 ") and b("push", "1")[0] == 0 and len(b.calls("kernels push")) == 2, out[-500:])
    os.remove(b.env["SATGO_STATE"])
    b.sc["exists"] += ["eeshsaxena/arc-agi2-hybrid-v73", "eeshsaxena/arc-agi2-hybrid-v74"]
    b.write()
    rc, out = b("push", "1", "--skip-preflight")
    C.check("E lost state file: v73/v74 found running remotely, recorded (version '?'), NOT pushed again, and they take "
            "the 2 slots (rows8 waits)",
            len(b.calls("kernels push")) == 2 and "already exists remotely" in out and b.k("v73")["version"] == "?"
            and "rows8: waiting for a free slot" in out, out[-700:])
    b2 = Box(td, "E2")
    ALL_BOXES.append(b2)
    b2("preflight")
    b2.status(v73="RUNNING", v74="RUNNING", rows8="RUNNING", x1t="RUNNING")
    rc, out = b2("push", "1", "--max-active", "4")
    C.check("E arc-rows8-bench exists without a session (the real CLI's 404 since the quota-refused push of 10-27): "
            "pushed (version 1), not taken for a lost-state kernel; all four of wave 1 pushed",
            "already exists remotely" not in out and b2.k("rows8")["version"] == 1 and not b2.k("rows8").get("discovered")
            and len(b2.calls("kernels push")) == 4, out[-700:])
    lock = b.env["SATGO_STATE"] + ".lock"
    open(lock, "w").write("1 x")
    rc, out = b("status")
    C.check("E a live lock refuses (exit non-zero, says locked)", rc != 0 and "locked" in out, out[-200:])
    os.utime(lock, (time.time() - 2000, time.time() - 2000))
    rc, out = b("status")
    C.check("E a stale lock (> 15 min) is taken over, the lock is gone afterwards",
            rc == 0 and not os.path.exists(lock), out[-200:])
    before = open(b.env["SATGO_STATE"], "rb").read()
    n = len(b.calls())
    for args in (["push", "1"], ["status"], ["pull", "all"], ["decide"], ["go"], ["push", "2", "--only", "v74notb"]):
        rc, out = b(*args, "--dry-run")
    C.check("E --dry-run on push / status / pull / decide / go: no fake call, the state file byte-identical",
            len(b.calls()) == n and open(b.env["SATGO_STATE"], "rb").read() == before, out[-300:])

    # ------------------------------------------------------------ F: no submit path
    src = open(GO, encoding="utf-8").read()
    tree = ast.parse(src)
    run_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    in_run = {id(n) for n in ast.walk(run_fn)}
    shell_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and isinstance(n.func.value, ast.Name) and n.func.value.id in ("subprocess", "os")
                   and n.func.attr in ("run", "Popen", "call", "check_call", "check_output", "system", "popen",
                                       "execv", "execvp", "spawnv", "startfile")]
    C.check("F grep: no 'competitions submit' (any spacing / quoting) in saturday_go.py; no os.system / Popen / exec",
            not re.search(r"competitions\W+submit\b", src) and not re.search(r"\bos\.(system|popen|exec|spawn)|Popen\(", src),
            re.findall(r".{30}competitions\W+submit.{10}", src))
    C.check("F AST: the only subprocess call is inside run()", len(shell_calls) == 1 and id(shell_calls[0]) in in_run,
            [ast.unparse(n)[:80] for n in shell_calls])
    os.environ.update(SATGO_TEST="1", SATGO_KAGGLE=FAKE)
    import saturday_go as SG  # noqa: E402
    refused = []
    for argv in (["kaggle", "competitions", "submit", "arc-prize-2026-arc-agi-2", "-k", "x"],
                 ["bash", "work_2026-10-07/hybrid/submit_poller.sh", "1", "30", "arc-agi2-hybrid-v74"]):
        try:
            SG.run(argv)
        except SystemExit as e:
            refused.append("REFUSED" in str(e))
    C.check("F run() refuses a 'competitions submit' argv and a submit_poller.sh argv", refused == [True, True], refused)
    viol = [x for bx in ALL_BOXES for x in bx.calls() if "VIOLATION" in x or "submit" in x.get("argv", [])]
    C.check(f"F no submit call reached the fake CLI in any scenario ({sum(len(bx.calls()) for bx in ALL_BOXES)} calls)",
            not viol, viol)
    C.check("F the real work_2026-10-27/saturday_state.json was not created by the tests",
            os.path.exists(REAL_STATE) == real_state_before)

    # ------------------------------------------------------------ G: decide rules in process
    os.environ["SATGO_NOW"] = "2026-10-31T03:00:00Z"
    T = SG.now()

    def S_of(t0="2026-10-31T00:05:00Z", pulls=None, **g):
        """a state where each kernel's gate is g[name]: PASS / FAIL / TB_ONLY / GO / ... (pulled), PENDING (running);
        pulls {name: the dir its last pull wrote}; X1TK GO carries the stand-in's verdict line (rho 1.31)"""
        p = os.path.join(td, "g_state.json")
        if os.path.exists(p):
            os.remove(p)  # every case starts from an empty state
        S = SG.State(p)
        S.d["t0"] = t0
        for n, v in g.items():
            k = S.k(n)
            k.update(version=1, status="RUNNING" if v == "PENDING" else "COMPLETE")
            if v != "PENDING":
                k.update(verdict=v, verdict_version=1)
            if v == "GO" and n == "x1t":
                k["detail"] = "X1TK VERDICT: GO H 17/48, rho 1.31, lb80 1.05"
        for n, d in (pulls or {}).items():
            S.k(n)["pulls"].append({"t": "2026-10-31T02:00:00Z", "version": 1, "dir": os.path.relpath(d, C.ROOT)})
        return S

    cases = [
        ("row 1: G-R PASS, v7.4 PASS -> v7.4", dict(rows8="PASS", v74="PASS", v73="PASS"), "v74"),
        ("row 2: G-R FAIL -> v7.3", dict(rows8="FAIL", v74="PASS", v73="PASS"), "v73"),
        ("row 2: v7.4 G-C FAIL (not TB) -> v7.3", dict(rows8="PASS", v74="FAIL", v73="PASS"), "v73"),
        ("row 3: v7.4 TB_ONLY + v7.4-noTB PASS -> v7.4-noTB", dict(rows8="PASS", v74="TB_ONLY", v74notb="PASS",
                                                                  v73="TB_ONLY"), "v74notb"),
        ("row 2 before row 3: v7.4-noTB FAIL, v7.3 PASS -> v7.3", dict(rows8="PASS", v74="TB_ONLY", v74notb="FAIL",
                                                                      v73="PASS"), "v73"),
        ("row 2 before row 3 (approved wording 10-28): v7.4 TB_ONLY, G-R PASS, v7.3 PASS -> v7.3 at once, no noTB "
         "push", dict(rows8="PASS", v74="TB_ONLY", v73="PASS"), "v73"),
        ("row 4: v7.3 TB_ONLY + v7.3-noTB PASS (G-R FAIL) -> v7.3-noTB", dict(rows8="FAIL", v74="PASS", v73="TB_ONLY",
                                                                             v73notb="PASS"), "v73notb"),
        ("row 4 when G-R fails and v7.4 is TB_ONLY too", dict(rows8="FAIL", v74="TB_ONLY", v73="TB_ONLY",
                                                              v73notb="PASS"), "v73notb"),
        ("G-R MISSING before the cutoff -> WAIT (re-pull rows8)", dict(rows8="MISSING", v74="PASS", v73="PASS"), None),
        ("G-R pending before the cutoff -> WAIT, fallback v7.3", dict(rows8="PENDING", v74="PASS", v73="PASS"), None),
        ("v7.4 and v7.3 TB_ONLY, v7.4-noTB not pushed -> WAIT + push 2 --only v74notb", dict(rows8="PASS",
                                                                                            v74="TB_ONLY",
                                                                                            v73="TB_ONLY"), None),
        ("all fail -> no pre-registered S1", dict(rows8="FAIL", v74="FAIL", v73="FAIL"), None),
        ("v7.3 TB_ONLY and v7.3-noTB FAIL -> no S1", dict(rows8="FAIL", v74="FAIL", v73="TB_ONLY", v73notb="FAIL"), None),
    ]
    for name, g, want in cases:
        cfg, rule, waits, fb = SG.choose_s1(S_of(**g), T)
        ok = cfg == want
        if name.startswith("G-R pending"):
            ok = ok and fb == "v73" and waits == [("rows8", "wait for rows8 (RUNNING); status / go later")]
        if name.startswith("G-R MISSING"):
            ok = ok and "pull rows8 again" in waits[0][1]
        if "not pushed" in name:
            ok = ok and waits == [("v74notb", "push 2 --only v74notb   (v7.4-noTB)")] and fb is None
        if "no noTB push" in name:
            ok = ok and waits == [] and "3.3 row 2" in rule
        if "no " in name.split("->")[-1] and "no noTB push" not in name:
            ok = ok and rule.startswith("NO PRE-REGISTERED S1") and "Ask Eesh" in rule
        if name.startswith("all fail"):  # 10-28 review: the message names what failed (noTB was never pushed)
            ok = ok and "v7.3 FAIL" in rule and "v7.3-noTB" not in rule and "TB_ONLY" in rule
        if name.startswith("v7.3 TB_ONLY and v7.3-noTB FAIL"):
            ok = ok and "v7.3-noTB FAIL" in rule
        C.check("G S1 " + name, ok, (cfg, rule, waits, fb))
    cfg, rule, _, _ = SG.choose_s1(S_of(rows8="PENDING", v74="PASS", v73="PASS"), SG.parse_t("2026-10-31T09:10:00Z"))
    C.check("G S1 cutoff: G-R still pending at T0 + 9.1 h -> v7.3, the rule says the cutoff passed",
            cfg == "v73" and "cutoff" in rule, (cfg, rule))
    same = {"v74": FX["v74_pass"], "v74t": FX["v74t_pass"]}  # equal server logs: Q 1.000
    slow = {"v74": FX["v74_pass"], "v74t": FX["v74t_slow"]}  # the T run 20 % slower at matched concurrency: Q 0.800
    for x, tw, want, key, pl in [("GO", "PASS", "v74t", "T SPEED: PASS speed-adjusted rho 1.310", same),
                                 ("GO", "PASS", "v74", "but T SPEED: FAIL speed-adjusted rho 1.048", slow),
                                 ("GO", "PASS", "v74", "but T SPEED: INVALID no X1-T-K rho or no pulled G-C output", None),
                                 ("GO", None, "v74", "S2 is the only slot a T twin can take", None),
                                 ("GO", "PENDING", "v74", "does not wait for it", None),
                                 ("GO", "FAIL", "v74", "stay at T 0.6", same),
                                 ("NO-GO", "PASS", "v74", "X1TK NO-GO", same), ("INVALID", "PASS", "v74", "X1TK INVALID", same),
                                 ("READOUT_MISSING", None, "v74", "X1TK READOUT_MISSING", None),
                                 ("PENDING", None, "v74", "not read yet", None)]:
        g = dict(rows8="PASS", v74="PASS", x1t=x)
        if tw:
            g["v74t"] = tw
        c2, note, acts = SG.twin_overlay(S_of(pulls=pl, **g), "v74")
        ok = c2 == want and key in note and (acts == [("v74t", "push 2 --only v74t   (v7.4 T1.0)")] if tw is None and x == "GO"
                                             else True)
        C.check(f"G temperature overlay X1TK {x}, v74t {tw}" + (", T run 20 % slower" if pl is slow else ", no pulled outputs"
                                                               if pl is None and tw == "PASS" else "") + f": {want}",
                ok, (c2, note, acts))
    evs = {}
    for tag, pl in (("same", same), ("slow", slow), ("none", None)):
        S = S_of(pulls=pl, rows8="PASS", v74="PASS", v73="PASS", x1t="GO", v74t="PASS")
        S.k("rows8")["booking"] = "+0.25"
        SG._SPEED.clear()
        evs[tag] = [round(SG.ev(S, c), 2) for c in ("v7", "v73", "v74", "v74t", "v74notb")]
    C.check("G offline EV: v7 0, v7.3 0.53, v7.4 0.78 at a +0.25 booking, v7.4-noTB 0.35; v7.4 T1.0 on GO at its "
            "speed-adjusted rho: 1.65 (rho 1.31 x 1.000: +0.87), 0.91 (x 0.800 = 1.048: +0.13), 0.78 (no speed measure)",
            evs == {"same": [0.0, 0.53, 0.78, 1.65, 0.35], "slow": [0.0, 0.53, 0.78, 0.91, 0.35],
                    "none": [0.0, 0.53, 0.78, 0.78, 0.35]}, evs)
    a = argparse.Namespace(subs_csv=os.path.join(td, "g.csv"))
    open(a.subs_csv, "w").write(HDR + "60000001,submission.json,2026-10-31 04:00:00,hybrid-v73 version 1: v7.3,"
                                "SubmissionStatus.ERROR,,\n" + V7ROWS)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = SG.decide(S_of(rows8="FAIL", v74="PASS", v73="PASS"), a)
    C.check("G S2 after an unhealthy S1 that WAS the v7.3 fallback: no config, ask Eesh, no command",
            res["config"] is None and res["command"] is None and "ask Eesh" in buf.getvalue(), buf.getvalue()[-500:])
    open(a.subs_csv, "w").write(HDR + "60000001,submission.json,2026-10-31 04:00:00,hybrid-v74 version 1: v7.4,"
                                "SubmissionStatus.PENDING,,\n" + V7ROWS)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = SG.decide(S_of(rows8="PASS", v74="PASS", v73="PASS", x1t="GO"), a)
    C.check("G S2 while S1 (v7.4) scores, X1TK GO, v74t never pushed: no config yet, decide asks to push v74t (runbook "
            "4.3: the twin's G-C runs while S1 scores)", res["config"] is None and res["push"] == ["v74t"]
            and "still scoring" in buf.getvalue() and "needs v74t: push 2 --only v74t" in buf.getvalue(),
            (res, buf.getvalue()[-500:]))
    open(a.subs_csv, "w").write(HDR + V7ROWS)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = SG.decide(S_of(pulls=same, rows8="PASS", v74="PASS", v73="PASS", x1t="GO", v74t="PASS"), a)
    C.check("G S1 when X1TK GO, v74t's own G-C PASS and T SPEED PASS are all in already: S1 = v7.4 at T 0.6 all the "
            "same (rule 2 of 10-28: S1 is never a T twin), command for arc-agi2-hybrid-v74",
            res["config"] == "v74" and (res["command"] or "").endswith("1 30 arc-agi2-hybrid-v74")
            and "T SPEED: PASS" in buf.getvalue() and "S1 is never a T twin" in buf.getvalue(), (res, buf.getvalue()[-500:]))
    # the 10-28 scope rules of decide (timeline review): S3 waits for S2, at most 3, no command on a failed listing,
    # early arming only once the choice is final, no first T draw at S3
    sub = lambda ref, date, tag, st, sc="": f"{ref},submission.json,{date},{tag}: x,SubmissionStatus.{st},{sc},\n"  # noqa
    S1C = sub(60000001, "2026-10-31 04:00:00", "hybrid-v74 version 1", "COMPLETE", "33.90")

    def dec(S, rows, now):
        open(a.subs_csv, "w").write(HDR + "".join(rows) + V7ROWS)
        os.environ["SATGO_NOW"] = now
        b_ = io.StringIO()
        with contextlib.redirect_stdout(b_):
            r = SG.decide(S, a)
        return r, b_.getvalue()

    res, o = dec(S_of(rows8="PASS", v74="PASS", v73="PASS", x1t="NO-GO"),
                 [sub(60000002, "2026-11-01 00:05:00", "hybrid-v74 version 1 draw 2", "PENDING"), S1C], "2026-11-01T10:00:00Z")
    C.check("G S3 while S2 is still scoring: WAIT, no command (S3 = a further draw of the best healthy config once S2 "
            "has landed)", res["command"] is None and "S3: -  <- WAIT: S2 (60000002) is still scoring" in o, o[-600:])
    res, o = dec(S_of(rows8="PASS", v74="PASS", v73="PASS", x1t="NO-GO"),
                 [sub(60000003, "2026-11-02 00:05:00", "hybrid-v74 version 1 draw 3", "COMPLETE", "34.00"),
                  sub(60000002, "2026-11-01 00:05:00", "hybrid-v74 version 1 draw 2", "COMPLETE", "34.10"), S1C],
                 "2026-11-02T16:00:00Z")
    C.check("G all 3 pre-approved submissions in: S4 prints no command (a 4th needs Eesh)",
            res["command"] is None and "S4: -  <- all 3 pre-approved submissions are in" in o and "APPROVAL" not in o, o[-600:])
    a_fail = argparse.Namespace(subs_csv=None)
    os.environ["SATGO_NOW"] = "2026-10-31T17:47:00Z"
    with open(os.path.join(td, "fake_sc.json"), "w") as f:
        json.dump({"subs_error": True}, f)
    os.environ.update(FAKE_KAGGLE_SCENARIO=os.path.join(td, "fake_sc.json"), FAKE_KAGGLE_LOG=os.path.join(td, "fake.log"))
    b_ = io.StringIO()
    with contextlib.redirect_stdout(b_):
        res = SG.decide(S_of(rows8="PASS", v74="PASS", v73="PASS"), a_fail)
    C.check("G the submissions listing fails (fake CLI rc 1): no command (it used to assume no submission, i.e. S1 again)",
            res["command"] is None and "the listing FAILED" in b_.getvalue() and "APPROVAL" not in b_.getvalue(),
            b_.getvalue()[-600:])
    with open(os.path.join(td, "fake_sc.json"), "w") as f:  # 10-28 final review: a CLI notice line before the header
        json.dump({"subs_csv": "Notice: a new kaggle CLI message, ref, not a warning\n" + HDR + V7ROWS}, f)
    b_ = io.StringIO()
    with contextlib.redirect_stdout(b_):
        res = SG.decide(S_of(rows8="PASS", v74="PASS", v73="PASS"), a_fail)
    C.check("G a notice line before the CSV header (rc 0) is still a good listing: S1 = v7.4 is printed, not 'the listing "
            "FAILED'", (res["command"] or "").endswith("1 30 arc-agi2-hybrid-v74") and "FAILED" not in b_.getvalue(),
            b_.getvalue()[-600:])
    with open(os.path.join(td, "fake_sc.json"), "w") as f:  # back to what the checks below ran with before
        json.dump({"subs_error": True}, f)
    res, o = dec(S_of(rows8="PASS", v74="PASS", v73="PASS", x1t="GO", v74t="PENDING"), [S1C], "2026-10-31T21:00:00Z")
    res2, o2 = dec(S_of(rows8="PASS", v74="PASS", v73="PASS", x1t="GO", v74t="PENDING"), [S1C], "2026-11-01T00:30:00Z")
    C.check("G S2 when S1 landed healthy on Saturday but the twin's G-C is still running: NOT ARMED YET (today's slot is "
            "used and the choice can still change), no command; Sunday 00:30 the same state prints S2 = v7.4 at T 0.6",
            res["command"] is None and "NOT ARMED YET" in o
            and (res2["command"] or "").endswith("1 30 arc-agi2-hybrid-v74 2"), o[-600:] + o2[-300:])
    res, o = dec(S_of(rows8="PASS", v74="PASS", v73="PASS", x1t="NO-GO"), [S1C], "2026-10-31T21:00:00Z")
    C.check("G S2 when S1 landed healthy on Saturday and X1TK NO-GO: the choice is final, so the command is printed at "
            "once (the poller waits for 00:00 UTC)", (res["command"] or "").endswith("1 30 arc-agi2-hybrid-v74 2")
            and "can no longer change" in o, o[-600:])
    res, o = dec(S_of(pulls=same, rows8="PASS", v74="PASS", v73="PASS", x1t="GO", v74t="PASS"),
                 [sub(60000002, "2026-11-01 00:05:00", "hybrid-v74 version 1 draw 2", "COMPLETE", "34.10"), S1C],
                 "2026-11-01T18:00:00Z")
    C.check("G S3 after two healthy v7.4 draws while v74t passed everything only after S2: S3 = v7.4 draw 3, not a first "
            "T draw (rule 2 of 10-28: a T twin's first draw is S2 only)",
            (res["command"] or "").endswith("1 30 arc-agi2-hybrid-v74 3") and "a T twin's first draw is S2 only" in o,
            o[-600:])
    # the rho t_speed reads, from the REAL readout's verdict line (x1tk_readout.py on a synthetic GO run, not the stand-in)
    sys.path.insert(0, os.path.join(W27, "x1t_kaggle"))
    import x1tk_readout as XR  # noqa: E402
    kit = os.path.join(W27, "gold_rental", "kit_x1t")
    BT = {t["key"]: t for t in map(json.loads, open(os.path.join(W27, "gold_rental", "kit", "g2c_traces.jsonl")))}
    base = json.load(open(os.path.join(kit, "g2c_baseline_per_output.json")))["outputs"]
    used, flip = set(), []
    for k in base:
        if not base[k]["correct"] and base[k]["task"] not in used:
            flip.append(k)
            used.add(base[k]["task"])
    arm = lambda R, n: {k: dict(t, arm=n, temperature=XR.ARM_T[n], top_p=0.95, top_k=20,  # noqa: E731
                                cap=min(61440, 81920 - t["prompt_tokens"] - 4096 - 64)) for k, t in R.items()}
    XR._write_case(os.path.join(td, "xr_go"), arm({k: dict(t, correct=t["correct"] or k in flip[:6]) for k, t in BT.items()},
                                                  "T"), arm(BT, "C"), kit)
    v, lines = XR.readout(os.path.join(td, "xr_go"), boot=400)
    S = S_of(pulls=same, rows8="PASS", v74="PASS", x1t="GO", v74t="PASS")
    m = re.search(r"X1TK VERDICT: (GO|NO-GO|INVALID)\b(.*)", lines[-1])
    S.k("x1t")["detail"] = m.group(0)[:300] if m else ""  # what pull_one stores (verdict_of)
    SG._SPEED.clear()
    sv, adj, sl = SG.t_speed(S, "v74", "v74t")
    C.check("G t_speed reads the rho of the real readout's GO line (%s): speed-adjusted rho = that rho x Q 1.000"
            % lines[-1][:90], v["verdict"] == "GO" and sv == "PASS" and adj is not None
            and abs(adj - round(v["paired"]["rho"], 2)) < 1e-9, (v["verdict"], sv, adj, sl))

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
