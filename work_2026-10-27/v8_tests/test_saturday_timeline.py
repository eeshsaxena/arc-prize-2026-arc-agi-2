"""Sat 10-31 to Mon 11-02 end to end, by simulation: saturday_go.py's own code driven by the session crons' clock against
the fake kaggle CLI v8_tests/fake_kaggle.py in its timeline mode. CPU only, no network, nothing pushed or submitted
(SATGO_TEST=1 + SATGO_KAGGLE=<the fake>; private state / sat_out / push-dir tree under a temp dir).

The clock: the four session crons as CronList shows them on 10-28 (IST = UTC + 5:30): 90bdd847 Sat 00:07 UTC
(preflight + go), aa71d91e Sat 00:47-18:17 UTC every 30 min, 3eaf7caa Sat 18:43 to Mon 17:43 UTC hourly, 19de4fed Mon
18:43-22:43 UTC hourly (that one arms an in-scope S3 only). Scenario main_30min ticks every 30 min instead (Sat 00:07 to
Mon 23:37). Every tick runs `go` exactly as the crons do (plain `go`, in process: saturday_go.main, so every tick
reloads the state file; after a session restart the first tick runs `status` then `go` as fresh processes).
The fake moves every pushed kernel through QUEUED / RUNNING / COMPLETE on its scripted timeline (queue h, run h), bills
2 x the run h of quota, refuses a push at the real concurrency limit (2 unless the scenario says 1 or 3) and at 30 quota h.
Whenever decide prints an APPROVAL line, the harness acts as the cron prompt says: it "runs" that submit_poller.sh
command unless a poller for that slot is still alive. The simulated poller has submit_poller.sh's semantics: a check
at once and then every 20 min, exit if its tag is already in the listing, wait while any submission is PENDING, wait
while one is dated today (UTC), else submit; give up after MAX_HOURS (30). A submission lands 14-18 h later (scripted)
with a scripted public score. A session restart kills every live poller (background processes die with the session).

Invariants checked in every scenario (an independent oracle of the 10-28 pre-approved rules, not saturday_go's code):
  I1 at most one submission per UTC day and at most 3 in total; no APPROVAL line for a 4th
  I2 never a submission while one is PENDING
  I3 every submission: its config's own G-C PASS on the submitted version; a T build also X1TK GO + T SPEED PASS
  I4 S1 = v7.4 if G-R + its own G-C pass, else v7.3, else the noTB fallback, in the approved wording's order (10-28
     final review: v7.3 before v7.4-noTB, so v7.4 TB_ONLY + v7.3 PASS -> v7.3); no lower row before T0 + 9 h while a
     higher row can still pass;
     never a T build; armed at the first tick it is decidable
  I5 S2: only after S1 landed; S1 healthy (public >= 31.0) -> a further draw of S1's config, or its T twin when X1TK GO
     + the twin's own G-C PASS + T SPEED PASS; S1 unhealthy -> no command (ask Eesh)
  I6 S3: only after S2 landed; another draw of the healthy config with the highest pre-registered offline EV (ties:
     earlier draw); no healthy new config -> no command (ask Eesh); never a first T draw
  I7 every submission equals what the rules give AT ITS SUBMIT TIME (no stale poller); every APPROVAL line equals the
     rules at that tick; an APPROVAL line is printed at the first tick a slot is submittable (liveness)
  I8 no kernel pushed twice (successful pushes per slug <= 1)
  I9 quota billed by Tue 00:00 <= 30 h
  I10 S3 submitted by Mon 23:59 UTC whenever S1 was submitted by Sat 18:00 UTC (all-healthy scenarios)
  I11 the last printed provisional picks = the 2 healthy draws by offline EV (ties: earlier)
  I12 no submit call reached the fake CLI; the real saturday_state.json was not touched
Plus each scenario's expected S1 / S2 / S3.

  python v8_tests/test_saturday_timeline.py [--only NAME,NAME] [--verbose] [--list]
"""
import argparse, contextlib, csv, datetime as dt, hashlib, io, json, os, re, shutil, subprocess, sys, tempfile, time

os.environ["SATGO_EV_POLICY"] = "0"  # these tests pin the 10-28 rules; the 10-31 policy: test_policy_1031.py

HERE = os.path.dirname(os.path.abspath(__file__))
W27 = os.path.dirname(HERE)
ROOT = os.path.dirname(W27)
sys.path.insert(0, HERE)
sys.path.insert(0, W27)
sys.path.insert(0, os.path.join(W27, "forge", "nvarc-stage", "kaggle_bench"))
import v8_commit_readout as RO  # noqa: E402
import t_speed_check as TS  # noqa: E402
import rows8_readout as R8  # noqa: E402

GO = os.path.join(W27, "saturday_go.py")
FAKE = os.path.join(HERE, "fake_kaggle.py")
V7C = os.path.join(ROOT, "work_2026-10-23", "v4b_v7_commit")
V7LOG = "arc-agi2-hybrid-v4b.log"
REAL_STATE = os.path.join(W27, "saturday_state.json")
real_state_before = (os.path.exists(REAL_STATE), os.path.getmtime(REAL_STATE) if os.path.exists(REAL_STATE) else None)
UTC = dt.timezone.utc
SAT = dt.datetime(2026, 10, 31, tzinfo=UTC)
END = SAT + dt.timedelta(days=3)  # Tue 11-03 00:00 UTC
DEADLINE = SAT + dt.timedelta(days=2, hours=23, minutes=59)
HDR = ["ref", "fileName", "date", "description", "status", "publicScore", "privateScore"]
V7ROWS = [["57675966", "submission.json", "2026-10-26 18:59:30", "hybrid-v4b version 7 draw 2 (34.72 config): v6",
           "SubmissionStatus.COMPLETE", "34.86", ""],
          ["57592836", "submission.json", "2026-10-24 11:33:37",
           "hybrid-v4b version 7: v6 (storage insurance, 3-vote merge)", "SubmissionStatus.COMPLETE", "34.72", ""]]
HEALTHY, CUTOFF_H, POLL_MIN, POLL_MAX_H = 31.0, 9.0, 20, 30
DONE = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED")
UNKNOWN = ("PENDING", "NOT_PUSHED", "MISSING")
# the oracle's own tables (the pre-registered values of SATURDAY_RUNBOOK2 4 and 7, written out again here)
SLUG = {"v73": "arc-agi2-hybrid-v73", "v74": "arc-agi2-hybrid-v74", "rows8": "arc-rows8-bench", "x1t": "arc-x1t-temp",
        "v73notb": "arc-agi2-hybrid-v73notb", "v74notb": "arc-agi2-hybrid-v74notb", "v73t": "arc-agi2-hybrid-v73t",
        "v74t": "arc-agi2-hybrid-v74t", "v73notb_t": "arc-agi2-hybrid-v73notbt", "v74notb_t": "arc-agi2-hybrid-v74notbt"}
CFG_OF_SLUG = {v: k for k, v in SLUG.items()}
TWIN = {"v73": "v73t", "v74": "v74t", "v73notb": "v73notb_t", "v74notb": "v74notb_t"}
BASE = {t: b for b, t in TWIN.items()}
TAGNAME = {"v73": "v73", "v74": "v74", "v73notb": "v73notb", "v74notb": "v74notb", "v73t": "v73t", "v74t": "v74t",
           "v73notb_t": "v73notbt", "v74notb_t": "v74notbt"}
# approved 10-28 "v7.4 if G-R + its own G-C pass, else v7.3, else the noTB fallback", in that wording's order (10-28
# final review): v7.3 (3.3 row 2) before v7.4-noTB (row 3), so a v7.4 G-C that fails ONLY on TB0-TB5 (TB_ONLY) with
# v7.3 PASS gives v7.3; v7.4-noTB only when v7.3 is out too
S1_ROWS = [("v74", [("rows8", "PASS"), ("v74", "PASS")]),
           ("v73", [("v73", "PASS")]),
           ("v74notb", [("rows8", "PASS"), ("v74", "TB_ONLY"), ("v74notb", "PASS")]),
           ("v73notb", [("v73", "TB_ONLY"), ("v73notb", "PASS")])]
# typical runs (queue h, run h): wall push -> result ~2.0 / 1.7 / 6.0 h; quota 2 x run = 3.0 / 2.8 / 11.6
RUN = {"hybrid": (0.4, 1.5), "bench": (0.3, 1.4), "x1t": (0.2, 5.8)}
KIND = {"rows8": "bench", "x1t": "x1t"}
FAILS, RESULTS = [], []


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def hm(t):
    return t.strftime("%a %H:%M") if t else "-"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- fixtures (as test_saturday_go.py's)
RL = "route order r1: 167 routed outputs, 0 route() exceptions (v7 key kept); first ['0934a4d8_0']"
TBSUM = "inline commit: forced 8, exact 8, fallbacks 0, guard on; watchdog: 0 lost streams, 0 restarts"
CLEAN = [{"type": "start", "t0_epoch": 1.0, "uptime_s": 25200.0, "uptime_epoch": 1.2},
         {"type": "commit", "key": "d35bdbdc_0", "via": "abort", "forced": True, "prompt_tokens": 8500, "t": 9.0,
          "seconds": 20.0, "tokens": 310, "ttft": 3.0}]


def commit_fixture(dst, slug, tb=False, rows8=False, temp=None):
    """version 7's real commit + the r1 line + a clean timing file; tb: a good --inline-commit run's TB lines, records
    and server reasoning_config (without tb a TB build reads TB_ONLY: no 'inline commit: ON'); rows8: 36a08778 faster +
    the 'rows8: 8 rows' line; temp: the QWEN_TEMP line"""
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
        L[d] = dict(L[d], time=1215.909138326 - 70.0)
        f = idx("[Rank 2] finished 36a08778 in 1142.5s")
        L[f] = dict(L[f], data=L[f]["data"].replace("1142.5s", "950.0s"))
        s = idx("[Rank 2] training stats for puzzle 36a08778")
        L.insert(s + 1, dict(L[s], data="[Rank 2] rows8: 8 rows, 2 batches merged (36a08778)\r\n"))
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


def make_fixtures(td):
    f = lambda n: os.path.join(td, "fx", n)  # noqa: E731
    fx = dict(
        v73_pass=commit_fixture(f("v73_pass"), SLUG["v73"], tb=True),
        v73_tbonly=commit_fixture(f("v73_tbonly"), SLUG["v73"]),
        v74_pass=commit_fixture(f("v74_pass"), SLUG["v74"], tb=True, rows8=True),
        v74_tbonly=commit_fixture(f("v74_tbonly"), SLUG["v74"], rows8=True),
        v73notb_pass=commit_fixture(f("v73notb_pass"), SLUG["v73notb"]),
        v74notb_pass=commit_fixture(f("v74notb_pass"), SLUG["v74notb"], rows8=True),
        v73t_pass=commit_fixture(f("v73t_pass"), SLUG["v73t"], tb=True, temp="1.0"),
        v74t_pass=commit_fixture(f("v74t_pass"), SLUG["v74t"], tb=True, rows8=True, temp="1.0"),
        rows8_pass=bench_fixture(f("rows8_pass")), rows8_fail=bench_fixture(f("rows8_fail"), ratio=0.85),
        x1t_go=x1t_fixture(f("x1t_go"), "GO H 17/48, rho 1.31, lb80 1.05"),
        x1t_nogo=x1t_fixture(f("x1t_nogo"), "NO-GO H 13/48, rho 0.95"),
        x1t_invalid=x1t_fixture(f("x1t_invalid"), "INVALID time box 6.9 h reached with 29/48 paired keys"))
    fx["v74t_slow"] = TS.scaled_copy(fx["v74t_pass"], f("v74t_slow"), gen=0.8, acc=0.8)  # 1.31 x 0.80 = 1.05 < 1.10
    return fx


def make_w27(root):
    """the push-dir tree shared by every scenario (read-only): the four READY base builds byte for byte, four stand-in T
    builds (sha in this tree's saturday_builds.json), the rows8 bench and a stand-in X1-T-K dir + readout"""
    recs = {}
    for b in ("v73_build", "v74_build", "v73notb_build", "v74notb_build"):
        shutil.copytree(os.path.join(W27, b), os.path.join(root, b))
        recs[b] = {"notebook_sha256": sha(os.path.join(root, b, "arc-agi2-hybrid-v4.ipynb"))}
    for t, b in (("v73t_build", "v73_build"), ("v74t_build", "v74_build"), ("v73notb_t_build", "v73notb_build"),
                 ("v74notb_t_build", "v74notb_build")):
        os.makedirs(os.path.join(root, t))
        nb = open(os.path.join(W27, b, "arc-agi2-hybrid-v4.ipynb"), "rb").read() + b"\n"
        open(os.path.join(root, t, "arc-agi2-hybrid-v4.ipynb"), "wb").write(nb)
        m = json.load(open(os.path.join(W27, b, "kernel-metadata.json")))
        slug = SLUG[t[:-len("_build")]]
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
    for n, ok in (("inputs", True), ("builds", True)):
        open(os.path.join(root, f"fake_{n}.py"), "w").write("print('PASS stand-in check')\nprint('RESULT ALL PASS')\n")
    return root


# ---------------------------------------------------------------- the clock
def cron_ticks(cadence):
    """[(time, kind)]: kind reset (preflight + go), tick (go; arms any slot), final (go; arms an S3 only)"""
    if cadence == "30min":
        return [(SAT + dt.timedelta(minutes=7 + 30 * i), "reset" if i == 0 else "tick") for i in range(144)]
    out = [(SAT + dt.timedelta(minutes=7), "reset")]
    out += [(SAT + dt.timedelta(minutes=47 + 30 * i), "tick") for i in range(36)]  # IST 06:17-23:47 = UTC 00:47-18:17
    out += [(SAT + dt.timedelta(hours=18, minutes=43) + dt.timedelta(hours=i), "tick") for i in range(48)]  # to Mon 17:43
    out += [(SAT + dt.timedelta(days=2, hours=18 + i, minutes=43), "final") for i in range(5)]  # Mon 18:43-22:43
    return out


def at(day, h, m=0):
    return SAT + dt.timedelta(days=day, hours=h, minutes=m)


# ---------------------------------------------------------------- the oracle (the approved rules, independent code)
def gate(st, n):
    k = (st.get("kernels") or {}).get(n)
    if not k or k.get("version") is None:
        return "NOT_PUSHED"
    if k.get("status") in DONE and k.get("verdict") and k.get("verdict_version") == k["version"]:
        return k["verdict"]
    return "PENDING"


def pulled_dir(st, n):
    k = (st.get("kernels") or {}).get(n) or {}
    return os.path.join(ROOT, k["pulls"][-1]["dir"]) if k.get("pulls") else None


def speed(st, tw):
    """(verdict, rho_adj) of the speed rule (c) for the T build tw, on the outputs the driver pulled"""
    x = (st["kernels"].get("x1t") or {}).get("detail") or ""
    m = re.search(r"\brho ([0-9]+\.[0-9]+)", x)
    dt_, db = pulled_dir(st, tw), pulled_dir(st, BASE[tw])
    if not (m and dt_ and db):
        return "INVALID", None
    r = TS.speed(dt_, db, float(m.group(1)))
    return r["verdict"], r["rho_adj"]


def t_ok(st, cfg):
    return gate(st, "x1t") == "GO" and gate(st, cfg) == "PASS" and speed(st, cfg)[0] == "PASS"


def ev(st, cfg):
    if cfg == "v7":
        return 0.0
    b = (st["kernels"].get("rows8") or {}).get("booking") or "+0.45"
    base = BASE.get(cfg, cfg)
    e = 0.10 + (0.43 if base in ("v73", "v74") else 0.0) + (float(b) if base in ("v74", "v74notb") else 0.0)
    if cfg in BASE and gate(st, "x1t") == "GO":
        adj = speed(st, cfg)[1]
        e += 0.70 * (adj - 1) / 0.25 if adj is not None else 0.0
    return e


def oracle(st, subs, t):
    """what the approved rules give for the next slot at t: (slot, cfg | None (wait) | 'ASK' | 'DONE', why)"""
    ours = [s for s in subs if s["cfg"] != "v7"]
    slot = len(ours) + 1
    if slot > 3:
        return slot, "DONE", "3 submissions used"
    if slot == 1:
        t0 = dt.datetime.fromisoformat(st["t0"].replace("Z", "+00:00")) if st.get("t0") else None
        past = t0 is not None and (t - t0).total_seconds() > CUTOFF_H * 3600
        for cfg, req in S1_ROWS:
            v = [None if gate(st, n) in UNKNOWN else gate(st, n) == w for n, w in req]
            if False in v:
                continue
            if all(v):
                return 1, cfg, "row " + cfg
            if not past:
                return 1, None, "wait for " + cfg
        return 1, None, "no row passed"
    if any(s["status_at"] == "PENDING" for s in ours):
        return slot, None, "a submission is scoring"
    if slot == 2:
        s1 = ours[0]
        if not (s1["status_at"] == "COMPLETE" and s1["score"] >= HEALTHY):
            return 2, "ASK", "S1 unhealthy"
        tw = TWIN.get(s1["cfg"])
        return 2, (tw if tw and t_ok(st, tw) else s1["cfg"]), "S1 healthy"
    healthy = [s for s in ours if s["status_at"] == "COMPLETE" and s["score"] >= HEALTHY]
    if not healthy:
        return 3, "ASK", "no healthy new draw"
    lead = max(healthy, key=lambda s: (ev(st, s["cfg"]), -ours.index(s)))
    return 3, lead["cfg"], "leader by EV"


def picks_oracle(st, rows):
    healthy = [s for s in rows if s["status_at"] == "COMPLETE" and s["score"] >= HEALTHY]
    order = sorted(rows, key=lambda s: s["date"])
    return [s["ref"] for s in sorted(healthy, key=lambda s: (-ev(st, s["cfg"]), order.index(s)))[:2]]


# ---------------------------------------------------------------- one scenario
class Sim:
    def __init__(self, spec, td, fx, SG):
        self.spec, self.fx, self.SG = spec, fx, SG
        self.name = spec["name"]
        self.d = os.path.join(td, self.name)
        os.makedirs(self.d)
        self.state_path, self.out_root = os.path.join(self.d, "state.json"), os.path.join(self.d, "sat_out")
        self.sc_path, self.log = os.path.join(self.d, "scenario.json"), os.path.join(self.d, "fake_calls.jsonl")
        q = spec.get("queue_h")
        runs = {}
        for n in SLUG:
            qq, rr = RUN[KIND.get(n, "hybrid")]
            r = dict(queue_h=qq if q is None else q, run_h=rr, final="COMPLETE")
            r.update(spec.get("runs", {}).get(n, {}))
            runs["eeshsaxena/" + SLUG[n]] = [r]
        out = {"v73": "v73_pass", "v74": "v74_pass", "rows8": "rows8_pass", "x1t": "x1t_nogo",
               "v73notb": "v73notb_pass", "v74notb": "v74notb_pass", "v73t": "v73t_pass", "v74t": "v74t_pass"}
        out.update(spec.get("outputs", {}))
        self.sc = {"push": {}, "status": {"eeshsaxena/arc-agi2-hybrid-v4b": ["COMPLETE"]},
                   "exists": ["eeshsaxena/arc-agi2-hybrid-v4b"], "nosession": ["eeshsaxena/arc-rows8-bench"],
                   "runs": runs, "limit": spec.get("limit", 2), "quota_h": 30.0,
                   "output": {"eeshsaxena/" + SLUG[n]: (fx[v] if v else None) for n, v in out.items()},
                   "output_rc": {"eeshsaxena/" + SLUG[n]: v for n, v in spec.get("output_rc", {}).items()},
                   "subs_csv": ""}
        self.subs, self.pollers, self.events, self.fails = [], [], [], []
        self.picks_line, self.asks, self.approvals = None, [], []
        self.restart_first = False

    # -- the world at t
    def rows_at(self, t):
        rows = []
        for s in self.subs:
            landed = t >= s["land"]
            st = ("ERROR" if s["score"] is None else "COMPLETE") if landed else "PENDING"
            rows.append(dict(s, status_at=st))
        for r in V7ROWS:
            rows.append({"ref": r[0], "date": r[2], "cfg": "v7", "desc": r[3], "status_at": "COMPLETE",
                         "score": float(r[5])})
        return rows

    def csv_at(self, t):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(HDR)
        for s in sorted(self.rows_at(t), key=lambda s: s["date"], reverse=True):  # newest first, as Kaggle lists
            sc = "" if s["status_at"] != "COMPLETE" else f"{s['score']:.2f}"
            w.writerow([s["ref"], "submission.json", s["date"], s["desc"], "SubmissionStatus." + s["status_at"], sc, ""])
        return buf.getvalue()

    def state(self):
        return json.load(open(self.state_path, encoding="utf-8")) if os.path.exists(self.state_path) else {"kernels": {}}

    def fail(self, inv, msg):
        key = (inv, re.sub(r"^\w{3} \d\d:\d\d ", "", msg))  # a repeat at a later tick is counted, not listed again
        self.seen = getattr(self, "seen", {})
        if key in self.seen:
            self.seen[key][1] += 1
            self.fails[self.seen[key][0]] = f"{inv} {self.seen[key][2]} (and {self.seen[key][1]} later ticks)"
            return
        self.seen[key] = [len(self.fails), 0, msg]
        self.fails.append(f"{inv} {msg}")

    def ev_(self, t, msg):
        self.events.append(f"{hm(t)}  {msg}")

    # -- the driver
    def env(self, t):
        return dict(SATGO_NOW=iso(t), SATGO_STATE=self.state_path, SATGO_OUT=self.out_root,
                    FAKE_KAGGLE_SCENARIO=self.sc_path, FAKE_KAGGLE_LOG=self.log)

    def call(self, t, *argv):
        os.environ.update(self.env(t))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                self.SG.main(list(argv) + self.spec.get("go_args", []) if argv[0] == "go" else list(argv))
            except SystemExit as e:
                print(f"SystemExit {e}")
        return buf.getvalue()

    def subproc(self, t, *argv):
        p = subprocess.run([sys.executable, GO] + list(argv) + (self.spec.get("go_args", []) if argv[0] == "go" else []),
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=dict(os.environ, **self.env(t), PYTHONIOENCODING="utf-8"), cwd=ROOT, timeout=900)
        return p.stdout + p.stderr

    # -- one cron tick
    def tick(self, t, kind):
        self.sc["subs_csv"] = self.csv_at(t)
        self.sc["subs_error"] = any(abs((t - e).total_seconds()) < 60 for e in self.spec.get("subs_error_at", []))
        json.dump(self.sc, open(self.sc_path, "w"))
        if self.sc["subs_error"]:
            self.ev_(t, "the submissions listing fails this tick (fake CLI rc 1)")
        before = self.state()
        if kind == "reset":
            out = self.call(t, "preflight") + self.call(t, "go")
        elif self.restart_first:
            out = self.subproc(t, "status") + self.subproc(t, "go")
            self.restart_first = False
            self.ev_(t, "session restarted: status + go as fresh processes (the state file reloaded)")
        else:
            out = self.call(t, "go")
        st = self.state()
        self.log_changes(t, before, st, out)
        dec = out[out.rfind("DECISION "):] if "DECISION " in out else ""
        sl = re.search(r"^  S(\d+): (.*?)  <- (.*)$", dec, re.M)
        ap = re.search(r"APPROVAL NEEDED \(Eesh\): (bash work_2026-10-07/hybrid/submit_poller\.sh (\S+) 30 (\S+)"
                       r"(?: (\d+))?)\s*$", dec, re.M)
        pk = re.search(r"PICKS \(provisional[^)]*\): (.*)$", dec, re.M)
        if pk:
            self.picks_line = (t, re.findall(r"(?:^|; )(\d+) ", pk.group(1)))
        rows = self.rows_at(t)
        slot, want, why = oracle(st, rows, t)
        live = [p for p in self.pollers if p["alive"]]
        pend = any(s["status_at"] == "PENDING" for s in rows)
        used = any(s["date"][:10] == t.strftime("%Y-%m-%d") for s in rows)
        listing_ok = not self.sc["subs_error"]
        if self.sc["subs_error"]:
            self.ev_(t, "decide: " + (f"S{sl.group(1)}: {sl.group(2)} <- {sl.group(3)[:100]}" if sl else
                                      (re.search(r"^  S\?: .*$", dec, re.M) or re.search("$", dec)).group(0).strip()[:140]))
        if sl and "ask eesh" in sl.group(3).lower():
            if not self.asks or self.asks[-1][1] != sl.group(1):
                self.asks.append((t, sl.group(1), sl.group(3)[:160]))
                self.ev_(t, f"decide: S{sl.group(1)} ask Eesh ({sl.group(3)[:110]})")
        if ap:
            cfg = CFG_OF_SLUG.get(ap.group(3))
            pslot = int(sl.group(1)) if sl else None
            self.approvals.append((t, pslot, cfg))
            if pslot is None or pslot != slot:
                self.fail("I7", f"{hm(t)} APPROVAL for slot {pslot} ({cfg}) but the next slot is S{slot}")
            if slot > 3:
                self.fail("I1", f"{hm(t)} an APPROVAL line for a 4th submission: {ap.group(1)}")
            elif want in (None, "ASK", "DONE") and listing_ok:
                self.fail("I7", f"{hm(t)} APPROVAL {cfg} for S{slot} while the rules say {want} ({why})")
            elif want not in (None, "ASK", "DONE") and cfg != want:
                self.fail("I7", f"{hm(t)} APPROVAL {cfg} for S{slot}, the rules give {want} ({why})")
            if not listing_ok:
                self.fail("I7", f"{hm(t)} an APPROVAL line although the submissions listing failed (slot unknown)")
            if (kind != "final" or pslot == 3) and pslot is not None and pslot <= 3 \
                    and not any(p["slot"] == pslot for p in live):
                self.arm(t, pslot, cfg, ap)
        elif (want not in (None, "ASK", "DONE") and listing_ok and not pend and not used
              and not any(p["slot"] == slot for p in live) and (kind != "final" or slot == 3)):
            self.fail("I7", f"{hm(t)} S{slot} = {want} is submittable now ({why}) but decide printed no APPROVAL"
                            + (f" (S-line: {sl.group(2)} <- {sl.group(3)[:120]})" if sl else ""))
        if want == "ASK" and not (sl and "ask eesh" in sl.group(3).lower()) and listing_ok:
            self.fail("I5" if slot == 2 else "I6", f"{hm(t)} the rules say ask Eesh for S{slot} ({why}); decide: "
                      + (f"S{sl.group(1)}: {sl.group(2)} <- {sl.group(3)[:120]}" if sl else "no S line"))

    def log_changes(self, t, before, st, out):
        for n, k in (st.get("kernels") or {}).items():
            b = (before.get("kernels") or {}).get(n) or {}
            for p in k.get("pushes", [])[len(b.get("pushes", [])):]:
                self.ev_(t, f"push {n}: {p['result']}" + (f" v{p['version']}" if p.get("version") else ""))
            for p in k.get("pulls", [])[len(b.get("pulls", [])):]:
                self.ev_(t, f"pull {n}: {p['verdict']}")
        if "SystemExit" in out or "Traceback" in out:
            self.fail("RUN", f"{hm(t)} the driver raised: " + out[max(0, out.find("Traceback")):][:400])

    # -- the poller
    def arm(self, t, slot, cfg, ap):
        tag = f"hybrid-{TAGNAME.get(cfg, '?')} version {ap.group(2)}" + (f" draw {ap.group(4)}" if ap.group(4) else "")
        self.pollers.append({"slot": slot, "cfg": cfg, "ver": ap.group(2), "tag": tag, "start": t, "next": t,
                             "alive": True, "cmd": ap.group(1)})
        self.ev_(t, f"cron runs: {ap.group(1)}   (S{slot})")

    def poll(self, p, t):
        if t > p["start"] + dt.timedelta(hours=POLL_MAX_H):
            p["alive"] = False
            self.ev_(t, f"poller S{p['slot']} {p['tag']} gave up after {POLL_MAX_H} h")
            return
        p["next"] = t + dt.timedelta(minutes=POLL_MIN)
        txt = self.csv_at(t)
        if self.spec.get("trace_polls"):
            self.ev_(t, f"poller S{p['slot']} check")
        if p["tag"] in txt:
            p["alive"] = False
            self.ev_(t, f"poller S{p['slot']} {p['tag']}: already submitted, exit")
            return
        rows = self.rows_at(t)
        if "PENDING" in txt or any(s["date"][:10] == t.strftime("%Y-%m-%d") for s in rows):
            return
        self.submit(p, t, rows)
        p["alive"] = False

    def submit(self, p, t, rows):
        st = self.state()
        cfg, ver = p["cfg"], p["ver"]
        slot, want, why = oracle(st, rows, t)
        i = len([s for s in self.subs])
        if any(s["status_at"] == "PENDING" for s in rows):
            self.fail("I2", f"{hm(t)} submitted {p['tag']} while one is PENDING")
        if i >= 3:
            self.fail("I1", f"{hm(t)} a 4th submission {p['tag']}")
        if sum(1 for s in self.subs if s["t"].date() == t.date()):
            self.fail("I1", f"{hm(t)} a second submission on {t.date()}")
        k = (st.get("kernels") or {}).get(cfg) or {}
        if not (gate(st, cfg) == "PASS" and str(k.get("verdict_version")) == ver):
            self.fail("I3", f"{hm(t)} {p['tag']}: G-C of {cfg} is {gate(st, cfg)} (verdict_version "
                            f"{k.get('verdict_version')}), not PASS on version {ver}")
        if cfg in BASE and not t_ok(st, cfg):
            self.fail("I3", f"{hm(t)} {p['tag']}: a T build without X1TK GO + its G-C PASS + T SPEED PASS")
        if want != cfg:
            self.fail("I7" if p["start"] != t else ("I4" if slot == 1 else "I5" if slot == 2 else "I6"),
                      f"{hm(t)} submitted {cfg} as S{slot} (armed {hm(p['start'])} for S{p['slot']}); the rules at "
                      f"submit time give {want} ({why})")
        sc = self.spec.get("scores", [])
        land = self.spec.get("land_h", [])
        score = sc[i] if i < len(sc) else 33.9
        ref = str(60000001 + i)
        self.subs.append({"ref": ref, "t": t, "date": t.strftime("%Y-%m-%d %H:%M:%S"), "cfg": cfg, "slot": slot,
                          "desc": f"{p['tag']}: stand-in description", "score": None if score == "ERROR" else score,
                          "land": t + dt.timedelta(hours=land[i] if i < len(land) else 16.0), "tag": p["tag"]})
        self.ev_(t, f"SUBMIT S{slot} {p['tag']} (ref {ref}); lands {hm(self.subs[-1]['land'])} with "
                    f"{score if score == 'ERROR' else f'{score:.2f}'}")

    # -- the whole run
    def run(self):
        ticks = cron_ticks(self.spec.get("cadence", "cron"))
        down = self.spec.get("restarts", [])
        ticks = [(t, k) for t, k in ticks if not any(a <= t < b for a, b in down)]
        i, t = 0, SAT
        killed = set()
        while True:
            nxt = [ticks[i][0]] if i < len(ticks) else []
            nxt += [p["next"] for p in self.pollers if p["alive"]]
            nxt += [a for a, b in down if a not in killed]
            if not nxt:
                break
            t = min(nxt)
            if t >= END:
                break
            for a, b in down:
                if a == t and a not in killed:
                    killed.add(a)
                    for p in self.pollers:
                        if p["alive"]:
                            p["alive"] = False
                            self.ev_(t, f"session died: poller S{p['slot']} {p['tag']} killed")
                    self.ev_(t, f"session down until {hm(b)} (no cron ticks)")
                    self.restart_first = True
            while i < len(ticks) and ticks[i][0] == t:
                self.tick(t, ticks[i][1])
                i += 1
            for p in list(self.pollers):
                if p["alive"] and p["next"] == t:
                    self.poll(p, t)
        self.final_checks()

    def final_checks(self):
        st = self.state()
        rows = self.rows_at(END)
        ours = [s for s in rows if s["cfg"] != "v7"]
        if len(ours) > 3:
            self.fail("I1", f"{len(ours)} submissions")
        fst = json.load(open(self.sc_path + ".state"))
        twice = {s: v for s, v in fst.get("versions", {}).items() if v > 1}
        if twice:
            self.fail("I8", f"kernels pushed more than once: {twice}")
        self.quota = TSQ(self.sc, fst)
        if self.quota > 30.0 + 1e-9:
            self.fail("I9", f"quota billed {self.quota:.1f} h > 30")
        s1 = ours[0] if ours else None
        allhealthy = all(s["score"] is not None and s["score"] >= HEALTHY for s in ours) and not self.asks
        if s1 and s1["t"] <= at(0, 18) and allhealthy and not (len(ours) >= 3 and ours[2]["t"] <= DEADLINE):
            self.fail("I10", f"S1 submitted {hm(s1['t'])} but no S3 by Mon 23:59 UTC")
        want = picks_oracle(st, rows)
        got = self.picks_line[1] if self.picks_line else []
        if got != want:
            self.fail("I11", f"last printed picks {got} (at {hm(self.picks_line[0]) if self.picks_line else '-'}) != "
                             f"2 healthy draws by offline EV {want}")
        calls = [json.loads(l) for l in open(self.log, encoding="utf-8")] if os.path.exists(self.log) else []
        if any("VIOLATION" in c or "submit" in c.get("argv", []) for c in calls):
            self.fail("I12", "a submit call reached the fake CLI")
        self.ncalls = len(calls)
        exp = self.spec.get("expect")
        if exp:
            got_cfg = [s["cfg"] for s in ours] + ["-"] * (3 - len(ours))
            if got_cfg[:3] != exp:
                self.fail("EXP", f"S1/S2/S3 {got_cfg[:3]} != expected {exp}")
        for n, (t, what) in (self.spec.get("expect_t") or {}).items():
            s = next((x for x in ours if x["slot"] == n), None)
            if not s or (what == "by" and s["t"] > t) or (what == "at" and abs((s["t"] - t).total_seconds()) > 1300):
                self.fail("EXP", f"S{n} at {hm(s['t']) if s else '-'}, expected {what} {hm(t)}")
        self.ours = ours


def TSQ(sc, fst):
    """quota billed by END from the fake's own push times"""
    h = 0.0
    for slug, pts in fst.get("push_t", {}).items():
        q = sc["runs"][slug]
        for i, p in enumerate(pts):
            r = q[min(i, len(q) - 1)]
            e = (END - dt.datetime.fromisoformat(p)).total_seconds() / 3600 - r["queue_h"]
            h += 2 * max(0.0, min(e, r["run_h"]))
    return h


# ---------------------------------------------------------------- the branches
SCEN = [
    dict(name="main", note="all PASS, X1TK NO-GO", expect=["v74", "v74", "v74"],
         expect_t={1: (at(0, 4, 17), "at"), 2: (at(1, 0, 20), "by"), 3: (at(2, 0, 20), "by")}),
    dict(name="main_30min", note="as main, go every 30 min Sat 00:07 to Mon 23:37", cadence="30min",
         expect=["v74", "v74", "v74"]),
    dict(name="x1tk_go", note="X1TK GO + v74t G-C PASS + T SPEED PASS", outputs={"x1t": "x1t_go"},
         expect=["v74", "v74t", "v74t"]),
    dict(name="x1tk_go_slow", note="X1TK GO, v74t G-C PASS, T SPEED FAIL (rho 1.31 x Q 0.80)",
         outputs={"x1t": "x1t_go", "v74t": "v74t_slow"}, expect=["v74", "v74", "v74"]),
    dict(name="v74_tbonly", note="v7.4 TB_ONLY, v7.3 PASS, G-R PASS -> v7.3 at once (approved wording, row 2 first)",
         outputs={"v74": "v74_tbonly"}, expect=["v73", "v73", "v73"]),
    dict(name="rows8_fail", note="G-R FAIL", outputs={"rows8": "rows8_fail"}, expect=["v73", "v73", "v73"]),
    dict(name="both_tbonly", note="v7.3 and v7.4 TB_ONLY, G-R PASS -> the noTB fallback",
         outputs={"v74": "v74_tbonly", "v73": "v73_tbonly"}, expect=["v74notb", "v74notb", "v74notb"]),
    dict(name="s1_unhealthy", note="S1 scores 28.10 (< 31.0)", scores=[28.10], expect=["v74", "-", "-"]),
    dict(name="queue7", note="7 h commit queue on every kernel; listing fails Sat 17:47", queue_h=7.0,
         subs_error_at=[at(0, 17, 47)], expect=["v73", "v73", "v73"],
         expect_t={1: (at(0, 9, 17), "at")}),
    dict(name="queue7_go", note="7 h queue, X1TK GO lands after S1: v73t passes only after S2 (no first T draw at S3)",
         queue_h=7.0, outputs={"x1t": "x1t_go"}, expect=["v73", "v73", "v73"]),
    dict(name="queue15", note="15 h commit queue, every submission lands after 18 h", queue_h=15.0,
         land_h=[18, 18, 18], expect=["v73", "v73", "v73"]),
    dict(name="limit1", note="real concurrency limit 1 (the driver assumes 2)", limit=1, expect=["v74", "v74", "v74"]),
    dict(name="limit3", note="real concurrency limit 3", limit=3, expect=["v74", "v74", "v74"]),
    dict(name="restart", note="session down Sat 03:00-05:30 and 23:00-23:30 (the waiting S2 poller dies)",
         outputs={"x1t": "x1t_go"}, restarts=[(at(0, 3), at(0, 5, 30)), (at(0, 23), at(0, 23, 30))],
         expect=["v74", "v74t", "v74t"], expect_t={1: (at(0, 5, 47), "at"), 2: (at(1, 0, 20), "by")}),
    dict(name="download_failed", note="rows8 kernels output fails once (DOWNLOAD_FAILED), then succeeds",
         output_rc={"rows8": [1, 0]}, expect=["v74", "v74", "v74"], expect_t={1: (at(0, 4, 47), "at")}),
    dict(name="x1tk_invalid", note="X1-T-K INVALID after its 6.9 h time box", runs={"x1t": {"run_h": 6.9}},
         outputs={"x1t": "x1t_invalid"}, expect=["v74", "v74", "v74"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for s in SCEN:
            print(f"{s['name']:16s} {s['note']}")
        return 0
    todo = [s for s in SCEN if not a.only or s["name"] in a.only.split(",")]
    t_start = time.time()
    with tempfile.TemporaryDirectory() as td:
        fx = make_fixtures(td)
        w27 = make_w27(os.path.join(td, "w27"))
        os.environ.update(SATGO_TEST="1", SATGO_KAGGLE=FAKE, SATGO_W27=w27, PYTHONIOENCODING="utf-8",
                          SATGO_INPUTS_CHECK=os.path.join(w27, "fake_inputs.py"),
                          SATGO_BUILDS_CHECK=os.path.join(w27, "fake_builds.py"))
        import saturday_go as SG
        for spec in todo:
            t1 = time.time()
            sim = Sim(spec, td, fx, SG)
            sim.run()
            RESULTS.append(sim)
            ok = not sim.fails
            print(f"{'PASS' if ok else 'FAIL'} scenario {sim.name:16s} ({spec['note']}): "
                  + " | ".join(f"S{s['slot']} {s['cfg']} {hm(s['t'])}" for s in sim.ours)
                  + (f" | ask Eesh S{sim.asks[0][1]} {hm(sim.asks[0][0])}" if sim.asks else "")
                  + f" | quota {sim.quota:.1f} h | {sim.ncalls} CLI calls | {time.time() - t1:.0f} s", flush=True)
            for f in sim.fails:
                print("      " + f)
                FAILS.append(f"{sim.name}: {f}")
            if a.verbose or not ok:
                for e in sim.events:
                    print("        " + e)
    rs = (os.path.exists(REAL_STATE), os.path.getmtime(REAL_STATE) if os.path.exists(REAL_STATE) else None)
    if rs != real_state_before:
        FAILS.append("I12 the real work_2026-10-27/saturday_state.json changed")
    print()
    print(f"{'scenario':16s} {'S1':22s} {'S2':22s} {'S3':22s} quota")
    for sim in RESULTS:
        cells = [f"{s['cfg']} {hm(s['t'])}" for s in sim.ours] + [
            f"ask Eesh {hm(x[0])}" for x in sim.asks if int(x[1]) > len(sim.ours)][:1]
        cells += ["-"] * (3 - len(cells))
        print(f"{sim.name:16s} {cells[0]:22s} {cells[1]:22s} {cells[2]:22s} {sim.quota:4.1f}")
    print(f"({time.time() - t_start:.0f} s)")
    print("RESULT", "ALL PASS" if not FAILS else f"FAILED: {len(FAILS)}: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
