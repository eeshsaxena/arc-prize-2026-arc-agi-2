"""saturday_go.py push / pull edge cases (Kaggle-failure review, 2026-10-28) against the fake kaggle CLI
v8_tests/fake_kaggle.py. CPU only, no network, nothing pushed or submitted: SATGO_TEST=1 + SATGO_KAGGLE=<the fake>, a
private state file, sat_out and push-dir tree under a temp dir. Kept apart from test_saturday_go.py so both can change.
  H1 a push whose CLI line has no version number ("Kernel version successfully pushed", CLI 2.2.4 when the API sends
     none): recorded as pushed with version '?', it takes its slot, and the next push 1 does not push it again (a second
     push would bill the quota twice)
  H2 a download that fails part way (kernels output rc 1): DOWNLOAD_FAILED, never the decision value (G-R stays PENDING),
     and the next go downloads it again and reads it (PASS)
  H3 pull --force on a running X1-T-K: PARTIAL, never the decision value (its gate stays PENDING, the temperature stays
     0.6, even though the partial copy read GO); once it is COMPLETE, go pulls it again and reads GO
Run: python v8_tests/test_saturday_go_pull.py
"""
import json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.dirname(HERE)
ROOT = os.path.dirname(W27)
sys.path.insert(0, os.path.join(W27, "forge", "nvarc-stage", "kaggle_bench"))
import rows8_readout as R8  # noqa: E402

GO = os.path.join(W27, "saturday_go.py")
FAKE = os.path.join(HERE, "fake_kaggle.py")
HDR = "ref,fileName,date,description,status,publicScore,privateScore\n"
V7ROWS = ('57592836,submission.json,2026-10-24 11:33:37,"hybrid-v4b version 7: v6 (storage insurance, 3-vote merge)",'
          'SubmissionStatus.COMPLETE,34.72,\n')
SLUG = {"v73": "arc-agi2-hybrid-v73", "v74": "arc-agi2-hybrid-v74", "rows8": "arc-rows8-bench", "x1t": "arc-x1t-temp"}
REAL_STATE = os.path.join(W27, "saturday_state.json")
real_state_before = os.path.exists(REAL_STATE)
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ((": " + str(detail)[:600]) if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sha(p):
    return __import__("hashlib").sha256(open(p, "rb").read()).hexdigest()


def make_w27(root):
    """v73 / v74 builds byte for byte (with their saturday_builds.json records), the rows8 bench, a stand-in X1-T-K dir
    whose readout prints the verdict a fixture holds (as test_saturday_go.py's)"""
    recs = {}
    for b in ("v73_build", "v74_build"):
        shutil.copytree(os.path.join(W27, b), os.path.join(root, b))
        recs[b] = {"notebook_sha256": sha(os.path.join(root, b, "arc-agi2-hybrid-v4.ipynb"))}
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


class Box:
    def __init__(self, td, name):
        self.d = os.path.join(td, name)
        os.makedirs(self.d)
        self.w27 = make_w27(os.path.join(self.d, "w27"))
        self.sc_path, self.log = os.path.join(self.d, "scenario.json"), os.path.join(self.d, "fake_calls.jsonl")
        self.sc = {"push": {}, "status": {}, "output": {}, "output_rc": {}, "subs_csv": HDR + V7ROWS,
                   "nosession": ["eeshsaxena/arc-rows8-bench"]}
        self.write()
        self.env = dict(os.environ, SATGO_TEST="1", SATGO_KAGGLE=FAKE, SATGO_W27=self.w27,
                        SATGO_STATE=os.path.join(self.d, "state.json"), SATGO_OUT=os.path.join(self.d, "sat_out"),
                        SATGO_NOW="2026-10-31T00:05:00Z", FAKE_KAGGLE_SCENARIO=self.sc_path, FAKE_KAGGLE_LOG=self.log,
                        PYTHONIOENCODING="utf-8")

    def write(self):
        json.dump(self.sc, open(self.sc_path, "w"))

    def set(self, key, **kv):
        for k, v in kv.items():
            self.sc[key]["eeshsaxena/" + SLUG[k]] = v
        self.write()

    def __call__(self, *args, now=None):
        env = dict(self.env, SATGO_NOW=now or self.env["SATGO_NOW"])
        p = subprocess.run([sys.executable, GO] + list(args), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, cwd=ROOT, timeout=900)
        return p.returncode, p.stdout + p.stderr

    def calls(self, kind):
        if not os.path.exists(self.log):
            return []
        return [c for c in map(json.loads, open(self.log, encoding="utf-8"))
                if "argv" in c and " ".join(c["argv"][:2]) == kind]

    def k(self, name):
        return json.load(open(self.env["SATGO_STATE"], encoding="utf-8"))["kernels"].get(name, {})


def line(out, key):
    return next((l for l in out.splitlines() if key in l), "")


with tempfile.TemporaryDirectory() as td:
    rows8_pass = os.path.join(td, "fx", "rows8_pass")
    os.makedirs(os.path.join(rows8_pass, "rows8"))
    with open(os.path.join(rows8_pass, "rows8", "rows8_r0.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in R8.synth())
    open(os.path.join(rows8_pass, "arc-rows8-bench.log"), "w").write("[]")
    x1t_go = os.path.join(td, "fx", "x1t_go")
    os.makedirs(x1t_go)
    open(os.path.join(x1t_go, "x1t_verdict.txt"), "w").write("GO T 1.0 21/48 vs T 0.6 15/48 on 48 paired keys, rho 1.40")
    open(os.path.join(x1t_go, "arc-x1t-temp.log"), "w").write("[]")

    # ------------------------------------------------------------ H1: a push line without a version number
    b = Box(td, "H1")
    b.set("push", v73=["ok_nonum"])
    b.set("status", v73=["RUNNING"], v74=["RUNNING"])
    rc, out = b("push", "1", "--skip-preflight")
    rc2, out2 = b("push", "1", "--skip-preflight")
    pushes = [json.load(open(os.path.join(c["argv"][3], "kernel-metadata.json")))["id"] for c in b.calls("kernels push")]
    check("H1 'Kernel version successfully pushed' (no number): v73 recorded as pushed, version '?', it takes a slot "
          "(rows8 waits) and the second push 1 pushes nothing",
          b.k("v73")["version"] == "?" and b.k("v73")["pushes"][-1]["result"] == "pushed" and b.k("v74")["version"] == 1
          and pushes == ["eeshsaxena/arc-agi2-hybrid-v73", "eeshsaxena/arc-agi2-hybrid-v74"]
          and "rows8: waiting for a free slot" in out2, (pushes, out[-500:], out2[-300:]))
    rc, out = b("status")
    check("H1 status: v73 version '?' RUNNING (read the version on the kernel page before a submit)",
          "?" in line(out, "  v73 ") and "RUNNING" in line(out, "  v73 "), out[-500:])

    # ------------------------------------------------------------ H2: a download that fails part way
    b = Box(td, "H2")
    b.set("status", v73=["RUNNING"], v74=["RUNNING"], rows8=["COMPLETE"], x1t=["RUNNING"])
    b.set("output", rows8=rows8_pass)
    b.set("output_rc", rows8=[1, 0])
    b("push", "1", "--skip-preflight", "--max-active", "4")
    rc, out = b("pull", "rows8")
    k = b.k("rows8")
    check("H2 kernels output rc 1: DOWNLOAD_FAILED (the partial copy's own reading kept in the detail), verdict_version "
          "None", k.get("verdict") == "DOWNLOAD_FAILED" and k.get("verdict_version") is None
          and "kernels output rc 1" in (k.get("detail") or "") and "PASS" in (k.get("detail") or ""),
          (k.get("detail"), out[-400:]))
    rc, out = b("decide")
    check("H2 decide: G-R is PENDING (a failed download is never the decision value), S1 WAITs, NEXT asks to pull rows8",
          "PENDING" in line(out, "rows8 bench (G-R)") and "WAIT for v7.4" in out and "pull rows8" in out, out[-900:])
    rc, out = b("go", "--skip-preflight", "--max-active", "4")
    k = b.k("rows8")
    check("H2 the next go downloads rows8 again (2 output calls) and reads G-R PASS as the decision value",
          len([c for c in b.calls("kernels output") if c["argv"][2].endswith("arc-rows8-bench")]) == 2
          and k.get("verdict") == "PASS" and k.get("verdict_version") == 1 and "PASS" in line(out, "rows8 bench (G-R)"),
          (k.get("detail"), out[-900:]))

    # ------------------------------------------------------------ H3: pull --force on a running X1-T-K
    b = Box(td, "H3")
    b.set("status", v73=["RUNNING"], v74=["RUNNING"], rows8=["RUNNING"], x1t=["RUNNING"])
    b.set("output", x1t=x1t_go)
    b("push", "1", "--skip-preflight", "--max-active", "4")
    rc, out = b("pull", "x1t")
    check("H3 pull x1t while RUNNING (no --force): not fetched", "not finished" in out and not b.calls("kernels output"),
          out[-300:])
    rc, out = b("pull", "x1t", "--force")
    k = b.k("x1t")
    check("H3 pull x1t --force while RUNNING: PARTIAL, verdict_version None, the partial copy's GO only in the detail",
          k.get("verdict") == "PARTIAL" and k.get("verdict_version") is None and "GO" in (k.get("detail") or ""),
          (k.get("detail"), out[-300:]))
    rc, out = b("decide")
    check("H3 decide: X1-T-K PENDING, no temperature GO from a partial read",
          "PENDING" in line(out, "X1-T-K (temperature)") and "X1TK GO" not in out, out[-900:])
    b.set("status", x1t=["COMPLETE"])
    rc, out = b("go", "--skip-preflight", "--max-active", "4")
    k = b.k("x1t")
    check("H3 once COMPLETE, go pulls x1t again and reads GO as the decision value",
          len(b.calls("kernels output")) == 2 and k.get("verdict") == "GO" and k.get("verdict_version") == 1
          and "GO" in line(out, "X1-T-K (temperature)"), (k.get("detail"), out[-900:]))

    viol = [c for bx in ("H1", "H2", "H3") for c in map(json.loads, open(os.path.join(td, bx, "fake_calls.jsonl")))
            if "VIOLATION" in c or "submit" in c.get("argv", [])]
    check("H no submit call reached the fake CLI; the real saturday_state.json was not created",
          not viol and os.path.exists(REAL_STATE) == real_state_before, viol)

print("RESULT", "ALL PASS" if not FAILS else "FAILED: %s" % FAILS)
sys.exit(1 if FAILS else 0)
