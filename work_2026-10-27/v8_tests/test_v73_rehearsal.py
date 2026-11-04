"""(m) v7.3 real-engine rehearsal KIT (work_2026-10-27/gold_rental/kit_v73). CPU only, network only on 127.0.0.1, the
real Qwen3.8 tokenizer, real eval2 data; no GPU, no real model, nothing rented or submitted. The rehearsal's central
per-run call -- rehearse_qp.py around qwen_phase.py -- is dry-run against the v8 mock vLLM TB server (mock_vllm_tb.py,
a real subprocess) exactly as run_v73.sh issues it, with the GPU parts mocked (nvidia-smi 0 MiB, a fake venv holder,
the vLLM serve argv swapped for the mock). run_v73.sh / start_v73.sh themselves are box-only shell (Linux /proc, pkill)
and are only syntax- and content-checked here.
  1 make_kit_v73.py staged the kit: qwen_phase.py sha == work_2026-10-07/hybrid/qwen_phase.py, the patched holder sha,
    the commit extras (v7.3 has --route-order r1 --inline-commit --tb-patch and == v7's plus those), MANIFEST covers
    every file and verifies, a re-run is byte-stable.
  2 make_dumps.py: the dumps route() reads == the v8 tests' route(ch, votes, 3) routed set.
  3 R1 dry run (TB): TP1 is the only server change (--tensor-parallel-size 1, every other flag the notebook's), the
    holder is patched before the start, PROBE_TB OK, 6 forced-exact records, per-chunk token_ids (tb_stream), a valid
    submission; the anchor re-set the deadline.
  4 R3 dry run (version 7, default flags): no inline-commit, no --reasoning-config, no TB record, forced two-stage
    commits, a valid submission.
  5 R2 dry run (TB + a mock that dies mid-stream): ENGINE_DEATH detected, exactly one plain version-7 restart (2nd
    start has no --reasoning-config, stock holder), the in-flight keys requeued and completed, a valid submission.
  6 rehearsal_readout.py on the three dry-run dirs: R1 / R3 pass their checks, R2 shows the death + restart + requeue,
    and the R1-vs-R3 tokens/s + forced-commit timing lines are produced.
  7 self_guard.py: no CONTAINER_* env -> SELF_GUARD_MISSING (exit 2); with the env and a local stub Vast API (not the
    real one) --check-only does the harmless GET and SELF_GUARD_ARMED (exit 0), and the API key never appears in the log.
  8 run_v73.sh / start_v73.sh: bash -n parses them; start launches self_guard before setup; run does TP1 via
    rehearse_qp and touches JOB_DONE; neither carries a secret.
Run: python v8_tests/test_v73_rehearsal.py
"""
import glob, hashlib, http.server, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v8_common as C  # noqa: E402

KIT = C.ROOT + "/work_2026-10-27/gold_rental/kit_v73"
MOCK_TB = os.path.dirname(os.path.abspath(__file__)) + "/mock_vllm_tb.py"
UPSTREAM = C.ROOT + "/work_2026-10-27/forge/outside-in/vllm_src/vllm_v1_sample_thinking_budget_state.py"
PATCHED = KIT + "/thinking_budget_state_patched.py"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
PY = sys.executable
ch, sol, nv, rf = C.eval2()


def run(args, **kw):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.update(kw.pop("env", None) or {})
    return subprocess.run([PY, "-I"] + args, capture_output=True, text=True, env=env, **kw)


# ================================================================ 1 the kit was staged correctly
r = run([KIT + "/make_kit_v73.py"])
C.check("make_kit_v73.py runs", r.returncode == 0, r.stdout[-300:] + r.stderr[-800:])
man = {}
for l in open(KIT + "/MANIFEST.sha256", encoding="utf-8"):
    h, n = l.split()
    man[n] = h
C.check("MANIFEST: qwen_phase.py == work_2026-10-07/hybrid/qwen_phase.py, patched holder sha, setup.sh present",
        man.get("qwen_phase.py") == sha(C.HY + "/qwen_phase.py")
        and man.get("thinking_budget_state_patched.py") == "3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0"
        and "setup.sh" in man, man.get("qwen_phase.py", "")[:16])
C.check("MANIFEST verifies (every file's sha matches on disk)",
        all(sha(os.path.join(KIT, n)) == h for n, h in man.items()), [n for n, h in man.items()
        if not os.path.exists(os.path.join(KIT, n)) or sha(os.path.join(KIT, n)) != h])
x73 = open(KIT + "/commit_extra_v73.txt").read().strip()
x7 = open(KIT + "/commit_extra_v7.txt").read().strip()
C.check("commit_extra_v73 has --route-order r1 --inline-commit --tb-patch and == v7's plus those; v7 has neither",
        "--route-order r1" in x73 and "--inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py" in x73
        and "--inline-commit" not in x7 and "--route-order" not in x7
        and x73.replace(" --route-order r1 --inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py",
                        "").strip() == x7.strip(), (x73, x7))
r2 = run([KIT + "/make_kit_v73.py"])
C.check("make_kit_v73.py is byte-stable (a re-run leaves the same MANIFEST + qwen_phase.py)",
        r2.returncode == 0 and sha(KIT + "/qwen_phase.py") == man["qwen_phase.py"]
        and sha(KIT + "/MANIFEST.sha256"), r2.stderr[-300:])

# ================================================================ 2 make_dumps -> route()'s routed set
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(C.TOKDIR)
qp = C.load(C.HY + "/qwen_phase.py", "qp_reh")
keys_all = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
votes = {k: rf[k]["top_votes"] for k in keys_all if rf[k]["top_votes"] > 0}
routed = [k for k, _, _ in qp.route(ch, votes, 3, tok)]
with tempfile.TemporaryDirectory() as td:
    dd = os.path.join(td, "dumps")
    r = run([KIT + "/make_dumps.py", "--route-feats", KIT + "/route_feats_eval2.json", "--nvarc",
             KIT + "/nvarc_submission.json", "--tasks", KIT + "/ev2_ch.json", "--out", dd])
    v2 = qp.nvarc_votes(dd)
    routed2 = [k for k, _, _ in qp.route(ch, v2, 3, tok)]
    C.check("make_dumps.py: route() on its dumps gives the same routed set as the v8 tests' votes",
            r.returncode == 0 and "DUMPS_OK" in r.stdout and routed2 == routed, (r.stdout[-120:], len(routed2), len(routed)))

# ================================================================ dry-run helper (one rehearse_qp.py run vs the mock)
def dry_run(td, name, anchor, extra, mock_knobs=None, restart_s=3, start_timeout=90):
    """rehearse_qp.py --dry around qwen_phase.py, as run_v73.sh issues it. Returns the run dir."""
    d = os.path.join(td, name)
    os.makedirs(d)
    shutil.copy(KIT + "/nvarc_submission.json", os.path.join(d, "submission.json"))
    run([KIT + "/make_dumps.py", "--route-feats", KIT + "/route_feats_eval2.json", "--nvarc",
         KIT + "/nvarc_submission.json", "--tasks", KIT + "/ev2_ch.json", "--out", os.path.join(d, "dumps")])
    etime = str(time.time() + 36000)
    args = [KIT + "/rehearse_qp.py", "--rehearsal-dir", d, "--anchor-min", str(anchor), "--start-timeout",
            str(start_timeout), "--dry", "--dry-mock", MOCK_TB, "--dry-sp", os.path.join(d, "sp"), "--dry-holder",
            UPSTREAM, "--dry-restart-s", str(restart_s), "--dry-mock-knobs", json.dumps(mock_knobs or []),
            "--qp", KIT + "/qwen_phase.py", "--",
            "--end-time", etime, "--submission", os.path.join(d, "submission.json"), "--tasks", KIT + "/ev2_ch.json",
            "--dumps", os.path.join(d, "dumps"), "--model-dir", C.TOKDIR, "--records", os.path.join(d, "qwen_records.jsonl"),
            "--server-log", os.path.join(d, "vllm_server.log"), "--min-start", "0", "--max-outputs", "6", "--think-cap",
            "512", "--answer-cap", "32", "--concurrency", "4", "--sweep-margin", "12", "--admit-margin", "6"] + extra
    r = run(args, timeout=400)
    open(os.path.join(d, "qwen.log"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    return d, r


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def evs(d):
    return jl(os.path.join(d, "rehearsal_events.jsonl"))


def recs(d):
    return jl(os.path.join(d, "qwen_records.jsonl"))


def valid(d):
    sub = json.load(open(os.path.join(d, "submission.json")))
    return all(qp.valid_grid(x.get("attempt_1")) and qp.valid_grid(x.get("attempt_2")) for o in sub.values() for x in o)


TBX = ["--route-order", "r1", "--inline-commit", "--tb-patch", PATCHED]
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    # ---- 3 R1 (TB)
    d1, r1 = dry_run(td, "R1_v73", 0.6, TBX)
    E, R = evs(d1), recs(d1)
    ss = [e for e in E if e["ev"] == "server_start"]
    tp1 = ss and "--tensor-parallel-size" in ss[0]["cmd"] and ss[0]["cmd"][ss[0]["cmd"].index("--tensor-parallel-size") + 1] == "1" \
        and ss[0].get("tp_orig") == "4" and "--reasoning-config" in ss[0]["cmd"] and ss[0]["holder"] == "patched"
    C.check("R1 dry: TP1 is the only server change (4->1), every other flag kept, holder patched before the start, "
            "--reasoning-config present", bool(tp1), ss[0] if ss else "no server_start")
    C.check("R1 dry: PROBE_TB OK, 6 forced-exact records, a valid submission, run finished",
            "PROBE_TB OK" in r1.stdout and len(R) == 6 and all(r.get("tb_exact") is True for r in R)
            and valid(d1) and "done" in r1.stdout, (r1.returncode, [r.get("mode") for r in R], r1.stderr[-300:]))
    streams = [e for e in E if e["ev"] == "tb_stream"]
    C.check("R1 dry: every budgeted stream carried per-chunk token_ids (tb_stream: ids and chunks > 0, phrase reached)",
            len(streams) >= 6 and all(e.get("n_ids", 0) > 0 and e.get("id_chunks", 0) > 0
            and e.get("t_phrase") is not None for e in streams[:6]), [(e["key"], e.get("n_ids")) for e in streams[:3]])
    C.check("R1 dry: the deadline was re-anchored at server up", any(e["ev"] == "anchor" for e in E)
            and "re-anchored at server up" in r1.stdout)

    # ---- 4 R3 (version 7, default flags)
    d3, r3 = dry_run(td, "R3_v7", 0.4, [])
    R3 = recs(d3)
    C.check("R3 dry: no inline-commit line, no --reasoning-config, no TB record, forced two-stage commits, valid submission",
            "inline commit" not in r3.stdout and len(R3) == 6 and not any("tb" in r for r in R3)
            and all(r.get("mode") in ("forced", "continued", "natural", "swept") for r in R3) and valid(d3),
            (r3.returncode, [r.get("mode") for r in R3], r3.stderr[-300:]))
    ss3 = [e for e in evs(d3) if e["ev"] == "server_start"]
    C.check("R3 dry: the server argv has no --reasoning-config (version 7) but TP1",
            ss3 and "--reasoning-config" not in ss3[0]["cmd"] and "1" == ss3[0]["cmd"][ss3[0]["cmd"].index(
                "--tensor-parallel-size") + 1], ss3[0]["cmd"] if ss3 else "none")

    # ---- 5 R2 (TB + a mock that dies mid-stream): the watchdog restarts plain version 7 and requeues
    d2, r2 = dry_run(td, "R2_fault", 0.8, TBX, mock_knobs=[{"die_after_chunks": 30}, {}], restart_s=3)
    E2, R2 = evs(d2), recs(d2)
    ss2 = [e for e in E2 if e["ev"] == "server_start"]
    req = [r for r in R2 if r.get("requeued")]
    plain2 = len(ss2) == 2 and "--reasoning-config" not in ss2[1]["cmd"] and ss2[1]["holder"] == "stock" \
        and "VLLM_USE_V2_MODEL_RUNNER" not in ss2[1].get("vllm_env", {})
    C.check("R2 dry: ENGINE_DEATH detected and exactly one plain version-7 restart (2 starts, 2nd has no "
            "--reasoning-config, stock holder, '1 restarts')", "ENGINE_DEATH" in r2.stdout and plain2
            and "ENGINE_RESTART ok in" in r2.stdout and "1 restarts" in r2.stdout,
            (len(ss2), [s.get("holder") for s in ss2], [l for l in r2.stdout.splitlines() if "ENGINE" in l][:3]))
    C.check("R2 dry: the in-flight keys were requeued and completed (requeued records, mode forced/continued, stage2>0); "
            "record keys == the 6-output queue; valid submission; no exception escaped",
            bool(req) and all(r.get("mode") in ("forced", "continued") and r.get("stage2", 0) > 0 for r in req)
            and len({r["key"] for r in R2}) == 6 and valid(d2) and "FAILED" not in r2.stdout,
            (len(req), [(r["key"], r.get("mode"), r.get("stage2")) for r in req[:5]]))

    # ---- 6 rehearsal_readout.py over the three dirs
    out = os.path.join(td, "out")
    rr = run([KIT + "/rehearsal_readout.py", "--base", td, "--nvarc", KIT + "/nvarc_submission.json", "--copy-to", out],
             timeout=200)
    txt = rr.stdout
    C.check("rehearsal_readout: R1 run completes + TB0-TB7 present; R3 version-7 line; R2 death + 1 restart + requeue; "
            "the R1-vs-R3 comparison is printed",
            "R1 v73 (TB)" in txt and "TB0 inline commit ON" in txt and "R2 engine death DETECTED" in txt
            and "exactly one plain version-7 restart" in txt and "R1 vs R3 comparison" in txt
            and "R3 no inline-commit line" in txt, txt[-600:])
    C.check("rehearsal_readout exits 0 (no FAIL) on the clean dry runs", rr.returncode == 0,
            [l for l in txt.splitlines() if "  FAIL" in l][:8] or rr.stderr[-300:])
    C.check("rehearsal_readout --copy-to copied each run's files", os.path.isdir(out)
            and os.path.exists(os.path.join(out, "R1_v73", "qwen_records.jsonl"))
            and os.path.exists(os.path.join(out, "R3_v7", "qwen.log")),
            sorted(os.listdir(out)) if os.path.isdir(out) else "no out dir")

# ================================================================ 7 self_guard.py: missing env, and check-only vs a stub
r = run([KIT + "/self_guard.py", "--log", os.path.join(tempfile.mkdtemp(), "g.log"), "--check-only"],
        **{})
C.check("self_guard: no CONTAINER_* env -> SELF_GUARD_MISSING, exit 2",
        r.returncode == 2 and "SELF_GUARD_MISSING" in r.stdout, (r.returncode, r.stdout[-200:]))


class StubVast(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        self.server.seen.append(("GET", self.path, self.headers.get("Authorization")))
        self._send(200, {"instances": {"id": 999, "actual_status": "running", "start_date": time.time() - 120}})

    def do_DELETE(self):
        self.server.seen.append(("DELETE", self.path))
        self._send(200, {"success": True})


with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
srv = http.server.HTTPServer(("127.0.0.1", port), StubVast)
srv.seen = []
threading.Thread(target=srv.serve_forever, daemon=True).start()
gd = tempfile.mkdtemp()
glog = os.path.join(gd, "g.log")
r = run([KIT + "/self_guard.py", "--log", glog, "--check-only", "--api-base", f"http://127.0.0.1:{port}",
         "--deadline", str(time.time() + 4800)],
        env=dict(os.environ, PYTHONIOENCODING="utf-8", CONTAINER_ID="999", CONTAINER_API_KEY="SEKRET_test_key_123"))
logtxt = open(glog, encoding="utf-8").read() if os.path.exists(glog) else ""
C.check("self_guard --check-only vs a stub Vast API: harmless GET (owner=me), SELF_GUARD_ARMED, exit 0; the DELETE is "
        "NOT called in check-only", r.returncode == 0 and "SELF_GUARD_ARMED" in r.stdout
        and any(m == "GET" and "owner=me" in p for m, p, *_ in srv.seen)
        and not any(m == "DELETE" for m, *_ in srv.seen), (r.returncode, srv.seen, r.stdout[-200:]))
C.check("self_guard never prints or logs the API key", "SEKRET_test_key_123" not in r.stdout
        and "SEKRET_test_key_123" not in r.stderr and "SEKRET_test_key_123" not in logtxt,
        "key leaked" if "SEKRET_test_key_123" in (r.stdout + r.stderr + logtxt) else "ok")
gets = [x for x in srv.seen if x[0] == "GET"]
C.check("self_guard sent the key as a Bearer header to the stub",
        bool(gets) and all(a and a.startswith("Bearer ") for *_, a in gets), gets)
srv.shutdown()

# ================================================================ 8 the box scripts: parse, structure, no secrets
for name in ("run_v73.sh", "start_v73.sh"):
    rc = subprocess.run(["bash", "-n", os.path.join(KIT, name)], capture_output=True, text=True)
    C.check(f"{name}: bash -n parses it", rc.returncode == 0, rc.stderr[-200:])
run_sh = open(KIT + "/run_v73.sh", encoding="utf-8").read()
start_sh = open(KIT + "/start_v73.sh", encoding="utf-8").read()
guard_sh = open(KIT + "/self_guard.py", encoding="utf-8").read()
C.check("run_v73.sh: three runs (R1_v73, R2_fault, R3_v7) via rehearse_qp, R1/R2 use commit_extra_v73, R3 commit_extra_v7, "
        "MANIFEST checked, JOB_DONE touched",
        all(x in run_sh for x in ("R1_v73", "R2_fault", "R3_v7", "rehearse_qp.py", "commit_extra_v73.txt",
            "commit_extra_v7.txt", "sha256sum -c", "JOB_DONE")),
        [x for x in ("R1_v73", "R2_fault", "R3_v7", "rehearse_qp.py", "commit_extra_v73.txt", "commit_extra_v7.txt",
                     "sha256sum -c", "JOB_DONE") if x not in run_sh])
C.check("start_v73.sh launches self_guard before setup and chains run_v73.sh (actual commands, not comments)",
        "$K/self_guard.py --log" in start_sh and "bash /workspace/setup.sh" in start_sh and "bash $K/run_v73.sh" in start_sh
        and start_sh.index("$K/self_guard.py --log") < start_sh.index("bash /workspace/setup.sh") < start_sh.index("bash $K/run_v73.sh"))
# the scripts must not ASSIGN or EXPORT the instance key (the name may appear in a comment; its value never does)
C.check("no script assigns/exports CONTAINER_API_KEY (self_guard reads it from the injected env only)",
        not re.search(r"(export\s+)?CONTAINER_API_KEY\s*=", start_sh + run_sh)
        and not re.search(r"CONTAINER_API_KEY\s*=", guard_sh))
# self_guard reads the key only from os.environ and never writes it to a file or stdout (the one replace() masks it)
C.check("self_guard reads CONTAINER_API_KEY only from os.environ and masks it in every log line",
        'os.environ.get("CONTAINER_API_KEY"' in guard_sh and 'msg.replace(key, "***")' in guard_sh)
C.check("the kit scripts carry no Vast account API key, Kaggle token or SSH private key literal",
        not re.search(r"vast[_-]?api[_-]?key\s*[:=]|kaggle\.json|BEGIN [A-Z ]*PRIVATE KEY",
                      run_sh + start_sh + guard_sh, re.I))

print("RESULT", "ALL PASS" if not C.FAILS else f"FAILED: {C.FAILS}")
sys.exit(1 if C.FAILS else 0)
