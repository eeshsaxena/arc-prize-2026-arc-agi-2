"""Saturday 10-31 driver (GOLD2_PLAN 2.2, 5.1, 5.2.4, 5.4; runbook SATURDAY_RUNBOOK2.md): push the pre-registered
kernels in priority order into the free GPU slots, poll them, pull and read out each one, and print the S1/S2/S3
decision with the exact submit command for Eesh to approve. It NEVER submits: no code path runs the Kaggle CLI's
submission upload or submit_poller.sh, and run() refuses any argv that carries a 'submit' word (test F greps this file
for the CLI's submit phrase and finds none). CPU only. Every state change is
written to work_2026-10-27/saturday_state.json at once, so a restarted session continues with `status` or `go`.

  python work_2026-10-27/saturday_go.py preflight                  inputs_check.py, make_saturday_builds.py --check-only,
                                                                   kaggle CLI auth (no secret printed), every push dir,
                                                                   and the list of what will be pushed
  python work_2026-10-27/saturday_go.py push 1                     wave 1, priority order, into the free slots
  python work_2026-10-27/saturday_go.py push 2 --only v74notb      wave 2 (noTB and T 1.0 builds), on demand only
  python work_2026-10-27/saturday_go.py status [--all]             kaggle kernels status of every pushed kernel
  python work_2026-10-27/saturday_go.py pull v73|all               output -> sat_out/<name>/, then the readouts
  python work_2026-10-27/saturday_go.py decide                     S1/S2/S3 table, picks, the command to approve
  python work_2026-10-27/saturday_go.py go [--no-auto-wave2]       status -> pull finished -> push the wave-2 kernels
                                                                   decide asks for, then wave 1, into free slots ->
                                                                   decide; re-run any time (the crons run plain `go`)
Every subcommand takes --dry-run (print each command it would run, write nothing) and --state / --out-root.

Kernels (name: slug, push dir). Wave 1 in this PRIORITY order: v73 (K2, v7.3 commit), v74 (K4, v7.4 commit), rows8
(K1, the rows8 bench, gate G-R), x1t (X1-T-K, temperature A/B). Wave 2, only when decide asks for it (go pushes it
first; --no-auto-wave2 only keeps a slot free for it): v73notb, v74notb (the TB-off branch of SATURDAY_BUILDS 3.3) and
the T 1.0 twins v73t, v74t, v73notb_t, v74notb_t (only after X1TK VERDICT GO, for S2).
The build dirs are push-ready as they are (own slug in kernel-metadata.json, code_file = the notebook), so a push is
`kaggle kernels push -p <dir>`: no copy into hybrid_nb_b (SATURDAY_BUILDS section 2 supersedes HANDOFF step 1(b)).
Before each push: the dir's notebook sha == the sha pinned below (the four base builds) and == saturday_builds.json,
kernel-metadata == the expected id / sources / image / NvidiaL4 / private / no internet; the rows8 bench script sha ==
the reviewed one. A push also needs a PASS preflight younger than 3 h (else it runs one) and the clock past
EARLIEST_PUSH (the reset; --ignore-reset-time overrides).

Concurrency: ASSUMED_LIMIT = 2 GPU sessions per user (forum 743927, a participant to Kaggle staff on 10-06: "per user
allowed concurrent session ... 2" for commits; 10-27 we ran EXP-T with EXP-F v1, and EXP-F v2 with EXP-P, never 3).
push counts the kernels it knows are queued / running and fills only the free slots (--max-active overrides). A refused
push (concurrency, quota or any error) is recorded and the wave stops there; nothing retries in a loop. Re-run push or go
later.

Readouts (pull, automatic): hybrid builds v8_tests/v8_commit_readout.py <out> --mode off --expect-route-order r1
(+ --inline-commit for TB builds) and v8_tests/rows8_commit_check.py <out> (ROWS8 builds); a QWEN_TEMP line check (T
builds log 'QWEN_TEMP: temperature 1.0', the others no QWEN_TEMP line); rows8 forge/nvarc-stage/kaggle_bench/
rows8_readout.py <out>; x1t x1t_kaggle/x1tk_readout.py <out> (agreed CLI, last line 'X1TK VERDICT: GO|NO-GO|INVALID').
A hybrid verdict is PASS, TB_ONLY (every FAIL line is one of TB0-TB5 and the ROWS8 check passes: the streamed token_ids
failure, SATURDAY_BUILDS 3.3), FAIL, MISSING (no notebook log downloaded) or READOUT_ERROR. A pull whose download
failed (DOWNLOAD_FAILED) or that was forced on an unfinished run (PARTIAL) is never a decision value: the next go /
pull all reads that kernel again.
A T 1.0 build replaces its T 0.6 twin only if X1TK GO, its own G-C PASS and the speed rule (c) (X1TK_PREREG "Speed
rule", pre-registered 10-28): X1-T-K rho x Q >= 1.10, Q = its commit run's decode tok/s (or MTP acceptance) / the twin's,
v8_tests/t_speed_check.py on the two pulled outputs; its EV is booked at that speed-adjusted rho.
Submission scope (Eesh, 10-28 ~12:50 UTC, "yes to all three rules"; the crons submit what decide prints): S1 by the
chain (cutoff T0 + 9 h), never a T twin; a T twin's first draw only at S2; S2 / S3 = further draws of the best healthy
config (G-H public >= 31.0), S3 by offline EV once S2 has landed; at most 3. Anything else prints "ask Eesh" and no
command. An APPROVAL line is printed only when the poller would submit at once (nothing pending, today's UTC slot free)
or the choice can no longer change, so an armed poller never carries a stale choice; a failed submissions listing
prints no command.

Test hooks (v8_tests/test_saturday_go.py): SATGO_KAGGLE (a fake CLI, .py or executable), SATGO_TEST=1 (refuse the real
CLI), SATGO_W27 (where the push dirs, saturday_builds.json and x1t_kaggle live), SATGO_INPUTS_CHECK /
SATGO_BUILDS_CHECK (the two preflight scripts), SATGO_NOW (the clock, ISO UTC), SATGO_STATE, SATGO_OUT.
"""
import argparse, contextlib, csv, datetime as dt, glob, hashlib, io, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
W27 = os.path.normpath(os.environ.get("SATGO_W27") or HERE)
V8 = os.path.join(HERE, "v8_tests")
BENCH_RO = os.path.join(HERE, "forge", "nvarc-stage", "kaggle_bench", "rows8_readout.py")
INPUTS_CHECK = os.environ.get("SATGO_INPUTS_CHECK") or os.path.join(HERE, "inputs_check.py")
BUILDS_CHECK = os.environ.get("SATGO_BUILDS_CHECK") or os.path.join(HERE, "make_saturday_builds.py")
POLLER = "work_2026-10-07/hybrid/submit_poller.sh"
COMP = "arc-prize-2026-arc-agi-2"
OWNER = "eeshsaxena"
NB_NAME = "arc-agi2-hybrid-v4.ipynb"
QP_SHA = "2c8e552c3c8febd6511feeab56196a437d0b2fdc308e407ef8a59c3e7ac1ead5"  # qwen_phase.py on disk (rehearsal kit)
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
SOURCES = {"kernel_sources": ["eeshsaxena/qwen38-vllm0271-py312", "sorokin/pip-install-unsloth-flash-patch"],
           "model_sources": ["mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1",
                             "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"],
           "competition_sources": [COMP], "dataset_sources": []}  # == inputs_check.SOURCES
MODEL_27B = SOURCES["model_sources"][0]
ASSUMED_LIMIT = 2            # GPU sessions per user (module docstring)
EARLIEST_PUSH = "2026-10-30T23:00:00Z"  # 10-28 04:48 UTC + "67 h" = 10-30 23:48; earlier pushes only meet the quota
PREFLIGHT_MAX_AGE_H = 3.0
HEALTHY = 31.0               # G-H (FORGE_PLAN 3): public >= 31.0 is a healthy draw
PICK_FLOOR = 34.0            # K2 picks floor (forge 2, 10-30): ~2 sd below v7's draws 34.44 / 34.72 / 34.86
S1_CUTOFF_H = 9.0            # approved 10-28 (runbook 4.2): after T0 + 9 h, S1 stops waiting for a stronger config
MAX_SUBS = 3                 # the 10-28 pre-approved scope: S1-S3 from 10-31; a 4th always needs Eesh
QUOTA_WEEK = 30.0
ACTIVE = ("PUSHED", "QUEUED", "RUNNING", "NEW_SCRIPT", "UNKNOWN", "CANCEL_REQUESTED", "NO_SESSION")
DONE = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED")
TB_ONLY_IDS = {"TB0", "TB1", "TB2", "TB3", "TB4", "TB5"}

# name: (wave, kind, push dir under W27, slug, pinned notebook sha prefix, TB, ROWS8, T 1.0, typical wall h, quota h)
# wall h = push to result on an idle queue (EXP-T 10-27: ~2 h; X1-T-K = the AB arms at 18 clients, 5.6-5.9 h by
# x1t_kaggle/x1tk_walltime_output.txt); quota h = 2 x the run (4x L4 bills 2x).
K = {
    "v73":       (1, "hybrid", "v73_build", "arc-agi2-hybrid-v73", "1b27e0a2", True, False, False, 2.0, 3.0),
    "v74":       (1, "hybrid", "v74_build", "arc-agi2-hybrid-v74", "50db52a2", True, True, False, 2.0, 3.0),
    "rows8":     (1, "bench", "forge/nvarc-stage/kaggle_bench", "arc-rows8-bench", None, False, True, False, 1.7, 2.8),
    "x1t":       (1, "x1t", "x1t_kaggle", "arc-x1t-temp", None, False, False, True, 6.0, 12.0),  # x1tk_walltime
    "v73notb":   (2, "hybrid", "v73notb_build", "arc-agi2-hybrid-v73notb", "b84bb254", False, False, False, 2.0, 3.0),
    "v74notb":   (2, "hybrid", "v74notb_build", "arc-agi2-hybrid-v74notb", "45768f38", False, True, False, 2.0, 3.0),
    "v73t":      (2, "hybrid", "v73t_build", "arc-agi2-hybrid-v73t", None, True, False, True, 2.0, 3.0),
    "v74t":      (2, "hybrid", "v74t_build", "arc-agi2-hybrid-v74t", None, True, True, True, 2.0, 3.0),
    "v73notb_t": (2, "hybrid", "v73notb_t_build", "arc-agi2-hybrid-v73notbt", None, False, False, True, 2.0, 3.0),
    "v74notb_t": (2, "hybrid", "v74notb_t_build", "arc-agi2-hybrid-v74notbt", None, False, True, True, 2.0, 3.0),
    # 10-31 path fix (make_pathfix_builds.py): v7.3 / v7.3 T1.0 with the competition dir resolved at run time (a host
    # with the old /kaggle/input/<slug> layout killed v74's commit). Never chosen by decide; Eesh's call only
    "v73p":      (2, "hybrid", "v73p_build", "arc-agi2-hybrid-v73p", "bc9409c2", True, False, False, 2.0, 3.0),
    "v73tp":     (2, "hybrid", "v73tp_build", "arc-agi2-hybrid-v73tp", None, True, False, True, 2.0, 3.0),
    "v74p":      (2, "hybrid", "v74p_build", "arc-agi2-hybrid-v74p", "6e00722f", True, True, False, 2.0, 3.0),
    "v74tp":     (2, "hybrid", "v74tp_build", "arc-agi2-hybrid-v74tp", None, True, True, True, 2.0, 3.0),
}
WAVE1 = ["v73", "v74", "rows8", "x1t"]  # the pre-registered priority order
BENCH_SHA = "1476e1d056bbac46b0c382586461868acf8ed23daa53aa7a513c64cd2c310f24"  # rows8_bench.py, reviewed READY 10-27
# 10-31: build_kernel.py --no-merged from the same reviewed kit (arc_*.py and bench_rows8.py byte-identical; plan.json
# without the M steps, --merged 0). v1 / v2 lost 3 / 4 workers to the host RAM limit after the merged arms pinned
# their 6.9 GB CPU copies; G-R never reads the merged arms.
BENCH_SHA_NOMERGED = "de7f7c7c4e85735469566784cd018354f5300126b252b9a90c14f2fcc8d25051"
TWIN = {"v73": "v73t", "v74": "v74t", "v73notb": "v73notb_t", "v74notb": "v74notb_t", "v73p": "v73tp", "v74p": "v74tp"}
PATHFIX = {"v73p": "v73", "v73tp": "v73t", "v74p": "v74", "v74tp": "v74t"}  # same config as their source builds (offline EV, picks)
BASE = {t: b for b, t in TWIN.items()}
LABEL = {"v7": "v7 (hybrid-v4b version 7)", "v73": "v7.3", "v74": "v7.4", "v73notb": "v7.3-noTB",
         "v74notb": "v7.4-noTB", "v73t": "v7.3 T1.0", "v74t": "v7.4 T1.0", "v73notb_t": "v7.3-noTB T1.0",
         "v74notb_t": "v7.4-noTB T1.0", "v73p": "v7.3p (path fix)", "v73tp": "v7.3p T1.0 (path fix)",
         "v74p": "v7.4p (path fix)", "v74tp": "v7.4p T1.0 (path fix)",
         "rows8": "rows8 bench (G-R)", "x1t": "X1-T-K (temperature)"}
# offline EV over version 7 (GOLD2 / FORGE bookings): r1 +0.10, TB +0.43, rows8 by G-R's booking, T 1.0 on GO at its
# speed-adjusted rho (GOLD2 5.2.1: +0.70 is rho 1.25, so EV_T x (rho_adj - 1) / (EV_T_RHO - 1); X1TK_PREREG speed rule)
EV_R1, EV_TB, EV_T, EV_T_RHO = 0.10, 0.43, 0.70, 1.25
# the S1 chain (SATURDAY_BUILDS 3.3 rows 1-4, GOLD2 5.1): (config, [(kernel, wanted verdict)], rule). The order is
# Eesh's approved wording of 10-28 ~12:50 UTC, "S1 = v7.4 if G-R and its own G-C pass, else v7.3, else noTB": v7.3 (row
# 2) is checked BEFORE v7.4-noTB (row 3), so a v7.4 that is only TB_ONLY with v7.3 PASS gives v7.3 at once (3.3 had
# v7.4-noTB first; EV +0.53 vs +0.55, and v7.3's own G-C then proved TB on Kaggle). 10-28 final review.
CHAIN = [("v74", [("rows8", "PASS"), ("v74", "PASS")], "G-R PASS and v7.4's own G-C PASS (GOLD2 5.1; 3.3 row 1)"),
         ("v73", [("v73", "PASS")], "v7.4 is out (G-R or its G-C failed), v7.3's G-C PASS (3.3 row 2)"),
         ("v74notb", [("rows8", "PASS"), ("v74", "TB_ONLY"), ("v74notb", "PASS")],
          "G-R PASS, v7.4's G-C fails only on TB0-TB5, v7.4-noTB's G-C PASS, v7.3 out (3.3 row 3)"),
         ("v73notb", [("v73", "TB_ONLY"), ("v73notb", "PASS")],
          "v7.3's G-C fails only on TB0-TB5, v7.3-noTB's G-C PASS (3.3 row 4)")]
SUBMIT_WORD = re.compile(r"\bsubmit\b|submit_poller")
PUSH_OK = re.compile(r"Kernel version (?:(\d+) )?successfully pushed")  # CLI 2.2.4 omits N if the API sends none
QUOTA_MSG = re.compile(r"(?i)quota")
CONC_MSG = re.compile(r"(?i)concurren|session|too many|at a time|simultaneous|already running|limit|maximum")
STATUS_RE = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"')
SUB_TAG = re.compile(r"^hybrid-(v73notbt|v74notbt|v73notb|v74notb|v73tp|v73p|v74tp|v74p|v73t|v74t|v73|v74) version (\d+)(?: draw (\d+))?\b")
V7_TAG = re.compile(r"^hybrid-v4b version 7\b")
DRY = False


# ---------------------------------------------------------------- clock, state, shell
def now():
    t = os.environ.get("SATGO_NOW")
    return dt.datetime.fromisoformat(t.replace("Z", "+00:00")) if t else dt.datetime.now(dt.timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def hm(t):
    return t.strftime("%a %H:%M UTC") + " / " + (t + dt.timedelta(hours=5, minutes=30)).strftime("%H:%M IST")


class State:
    """saturday_state.json: {kernels: {name: {...}}, preflight: [...], events: [...]} written atomically (tmp +
    os.replace) after every change, under a lock file (stale after 15 min). --dry-run never writes."""

    def __init__(self, path):
        self.path, self.lock = path, path + ".lock"
        self.d = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {
            "schema": 1, "created": iso(now()), "t0": None, "kernels": {}, "preflight": [], "events": []}

    def __enter__(self):
        if DRY:
            return self
        for _ in range(2):
            try:
                fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {iso(now())}".encode())
                os.close(fd)
                return self
            except FileExistsError:
                if time.time() - os.path.getmtime(self.lock) > 900:
                    os.remove(self.lock)  # a crashed run's lock
                    continue
                raise SystemExit(f"state locked by another saturday_go run ({self.lock}); retry in a minute")
        raise SystemExit("could not take the state lock " + self.lock)

    def __exit__(self, *a):
        if not DRY and os.path.exists(self.lock):
            os.remove(self.lock)

    def k(self, name):
        return self.d["kernels"].setdefault(name, {"slug": f"{OWNER}/{K[name][3]}", "pushes": [], "statuses": [],
                                                   "pulls": [], "version": None, "status": None, "verdict": None})

    def event(self, cmd, msg):
        self.d["events"].append({"t": iso(now()), "cmd": cmd, "msg": msg[:2000]})
        self.save()

    def save(self):
        if DRY:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.d, f, indent=1)
            f.write("\n")
        os.replace(tmp, self.path)


def run(argv, timeout=600, cwd=None):
    """The ONLY place that shells out. Refuses any argv with a 'submit' word (no code path submits). --dry-run prints
    the command and returns (None, '')."""
    line = " ".join(str(a) for a in argv)
    if SUBMIT_WORD.search(line):
        raise SystemExit("REFUSED: saturday_go never submits (argv: " + line[:200] + ")")
    if DRY:
        print("DRY-RUN would run: " + line)
        return None, ""
    try:
        p = subprocess.run([str(a) for a in argv], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, cwd=cwd or ROOT,
                           # PYTHONUTF8 (10-31): the CLI writes the kernel log with open()'s default cp1252 and dies on
                           # unsloth's sloth emoji, leaving a 0-byte log (v73 / rows8 read DOWNLOAD_FAILED)
                           env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
        out = p.stdout + p.stderr
        return p.returncode, "\n".join(l for l in out.splitlines() if "outdated" not in l)
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout} s: {line[:200]}"
    except OSError as e:
        return 127, f"could not run {line[:200]}: {e!r}"


def kaggle(args, timeout=600):
    k = os.environ.get("SATGO_KAGGLE")
    if not k and os.environ.get("SATGO_TEST") == "1":
        raise SystemExit("SATGO_TEST=1 without SATGO_KAGGLE: refusing the real kaggle CLI")
    cmd = ([sys.executable, k] if k.endswith(".py") else [k]) if k else [shutil.which("kaggle") or "kaggle"]
    return run(cmd + args, timeout=timeout)


QUOTA_FLOOR_H = 3.0  # a commit run's log spans ~0.85 h (v73 / v73p 10-31) x 2 (4x L4 bills 2x) + start-up + margin


def quota_left():
    """GPU quota hours left per `kaggle quota` (read-only), else None; never with the fake CLI"""
    if os.environ.get("SATGO_KAGGLE") or os.environ.get("SATGO_TEST") == "1" or DRY:
        return None
    rc, txt = kaggle(["quota"], timeout=90)
    m = re.search(r"(?m)^GPU\s+([0-9.]+)h\s+([0-9.]+)h", txt or "")
    return float(m.group(2)) if rc == 0 and m else None


def active_quota_h(S):
    """quota h the active kernels still bill: 2 x (last push + typical wall - now), at least 0.25 h each"""
    t, h = now(), 0.0
    for n in active(S):
        ps = [p for p in S.d["kernels"][n]["pushes"] if p["result"] == "pushed"]
        end = parse_t(ps[-1]["t"]) + dt.timedelta(hours=K[n][8]) if ps else t
        h += 2 * max((end - t).total_seconds() / 3600, 0.25)
    return h


def remote_version(slug):
    """a kernel's current version number via the logged-in API (ApiGetKernel, as inputs_check.py reads it), else None;
    never with the fake CLI. 10-31 03:00 UTC: v74's push reply was lost (RemoteDisconnected) but the push landed"""
    if os.environ.get("SATGO_KAGGLE") or os.environ.get("SATGO_TEST") == "1" or DRY:
        return None
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
        api = KaggleApi()
        api.authenticate()
        with api.build_kaggle_client() as kg:
            r = ApiGetKernelRequest()
            r.user_name, r.kernel_slug = slug.split("/", 1)
            v = kg.kernels.kernels_api_client.get_kernel(r).metadata.current_version_number
        return v if isinstance(v, int) and v > 0 else None
    except Exception:
        return None


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- push dirs
def push_dir(name):
    """the push dir of a kernel; for x1t the first of x1t_kaggle/ and its subdirs whose kernel-metadata.json has the
    agreed id (built in parallel: None until it exists)"""
    d = os.path.join(W27, K[name][2])
    if K[name][1] != "x1t":
        return d
    for c in [d] + sorted(glob.glob(os.path.join(d, "*", ""))):
        try:
            if json.load(open(os.path.join(c, "kernel-metadata.json")))["id"] == f"{OWNER}/{K[name][3]}":
                return os.path.normpath(c)
        except Exception:
            pass
    return None


def x1t_readout():
    return os.path.join(W27, "x1t_kaggle", "x1tk_readout.py")


def check_dir(name):
    """pre-push check of one kernel's push dir -> (ok, detail, sha of the pushed code file)"""
    wave, kind, rel, slug, pin, tb, rows8, temp = K[name][:8]
    d = push_dir(name)
    if not d or not os.path.isdir(d):
        return False, f"push dir {rel} not found" + (" (X1-T-K not built yet)" if kind == "x1t" else ""), None
    try:
        m = json.load(open(os.path.join(d, "kernel-metadata.json"), encoding="utf-8"))
    except Exception as e:
        return False, f"kernel-metadata.json unreadable: {e!r}"[:200], None
    bad = []
    if m.get("id") != f"{OWNER}/{slug}" or m.get("title") != slug:
        bad.append(f"id/title {m.get('id')}/{m.get('title')} != {OWNER}/{slug}")
    if not (m.get("machine_shape") == "NvidiaL4" and m.get("docker_image") == IMAGE and m.get("is_private") is True
            and m.get("enable_internet") is False and m.get("enable_gpu") is True):
        bad.append("not NvidiaL4 + the pinned image + private + GPU + no internet")
    code = os.path.join(d, m.get("code_file") or "-")
    if not os.path.isfile(code):
        return False, f"code_file {m.get('code_file')} missing; " + "; ".join(bad), None
    h = sha(code)
    if kind == "hybrid":
        if m.get("code_file") != NB_NAME or any(sorted(m.get(k_, [])) != sorted(v) for k_, v in SOURCES.items()):
            bad.append("code_file / sources differ from version 7's (inputs_check.SOURCES)")
        try:
            rec = json.load(open(os.path.join(W27, "pathfix_builds.json" if name in PATHFIX else "saturday_builds.json"),
                                 encoding="utf-8"))["builds"][rel]
            want = rec["notebook_sha256"]
        except Exception:
            want = None
            bad.append(f"no build record for {rel}: run " + ("make_pathfix_builds.py --check" if name in PATHFIX else
                                                             "make_saturday_builds.py --check-only"))
        if want and h != want:
            bad.append(f"notebook sha {h[:8]} != saturday_builds.json {want[:8]}")
        if pin and not h.startswith(pin):
            bad.append(f"notebook sha {h[:8]} != the pinned {pin} (READY build changed)")
    elif kind == "bench":
        if h not in (BENCH_SHA, BENCH_SHA_NOMERGED) or any(sorted(m.get(k_, [])) != sorted(v) for k_, v in SOURCES.items()):
            bad.append(f"rows8_bench.py sha {h[:8]} != the reviewed {BENCH_SHA[:8]}, or sources differ")
    elif MODEL_27B not in m.get("model_sources", []):
        bad.append("no 27B FP8 model source")
    bk = os.path.join(W27, "x1t_kaggle", "build_kernel.py")
    if kind == "x1t" and os.path.exists(bk):  # X1TK_PREREG runbook step 1: push/ == a fresh build of the reviewed files
        rc, out = run([sys.executable, bk, "--check"], timeout=300)
        if rc is not None and not (rc == 0 and "CHECK OK" in out):
            bad.append("build_kernel.py --check: " + (out.strip().splitlines() or ["(no output)"])[-1][:200])
    return not bad, "; ".join(bad) or f"ready ({os.path.relpath(d, ROOT)}, {m['code_file']} sha {h[:8]})", h


# ---------------------------------------------------------------- preflight
def preflight(S, a):
    fails, warns = [], []
    print(f"PREFLIGHT {iso(now())} (dry-run: {DRY})")
    rc, out = run([sys.executable, "-P", INPUTS_CHECK], timeout=900)
    last = (out.strip().splitlines() or ["(no output)"])[-1]
    print(f"  inputs_check.py: rc {rc}; {last[:200]}")
    if rc is not None and not (rc == 0 and "RESULT ALL PASS" in out):
        fails.append("inputs_check: " + last[:200])
    rc, out = run([sys.executable, BUILDS_CHECK, "--check-only"], timeout=1800)
    last = (out.strip().splitlines() or ["(no output)"])[-1]
    print(f"  make_saturday_builds.py --check-only: rc {rc}; {last[:200]}")
    if rc is not None and not (rc == 0 and "RESULT ALL PASS" in out):
        fails.append("builds check: " + "; ".join(l for l in out.splitlines() if l.startswith("FAIL"))[:400])
    rc, out = kaggle(["kernels", "status", f"{OWNER}/arc-agi2-hybrid-v4b"], timeout=120)
    st = STATUS_RE.search(out or "")
    print(f"  kaggle CLI auth: rc {rc}; " + (f"hybrid-v4b reads {st.group(1)}" if st else (out or "")[-160:].strip()))
    if rc is not None and not st:
        fails.append("kaggle CLI auth / reachability (kernels status of hybrid-v4b)")
    qp = os.path.join(ROOT, "work_2026-10-07", "hybrid", "qwen_phase.py")
    ok = os.path.exists(qp) and sha(qp) == QP_SHA
    print(f"  qwen_phase.py on disk sha {sha(qp)[:8] if os.path.exists(qp) else 'missing'} (must stay {QP_SHA[:8]})")
    if not ok:
        fails.append("qwen_phase.py on disk is not 2c8e552c (the rehearsal kit and the base builds embed that file)")
    print("  push dirs (wave, name, slug, check):")
    for name in WAVE1 + [n for n in K if n not in WAVE1]:
        good, det, _ = check_dir(name)
        print(f"    {K[name][0]}  {name:10s} {OWNER}/{K[name][3]:28s} {'ready' if good else 'NOT READY'}: {det}")
        if not good and name in WAVE1 and name != "x1t":
            fails.append(f"{name}: {det}")
        elif not good:
            warns.append(f"{name}: {det}")
    if not os.path.exists(x1t_readout()):
        warns.append("x1t_kaggle/x1tk_readout.py not there yet (pull x1t will say READOUT_MISSING)")
    print("  will be pushed by `push 1` (priority order, at most the free slots of the assumed limit "
          f"{ASSUMED_LIMIT}): " + ", ".join(f"{n} ({LABEL[n]})" for n in WAVE1 if check_dir(n)[0]))
    print("  wave 2 (on demand: `push 2 --only NAME`): " + ", ".join(n for n in K if K[n][0] == 2))
    res = "FAIL" if fails else "PASS"
    for w in warns:
        print("  WARN " + w)
    for f in fails:
        print("  FAIL " + f)
    print(f"PREFLIGHT {res}" + (" (dry run: nothing was checked remotely)" if DRY else ""))
    if not DRY:
        S.d["preflight"].append({"t": iso(now()), "result": res, "fails": fails, "warns": warns})
        S.event("preflight", res + ("; " + "; ".join(fails) if fails else ""))
    return res


def preflight_fresh(S):
    p = [x for x in S.d["preflight"] if x["result"] == "PASS"]
    return p and (now() - parse_t(p[-1]["t"])).total_seconds() < PREFLIGHT_MAX_AGE_H * 3600


# ---------------------------------------------------------------- status
def refresh(S, names, cmd="status"):
    for name in names:
        rc, out = kaggle(["kernels", "status", S.k(name)["slug"]], timeout=120)
        if rc is None:
            continue
        m = STATUS_RE.search(out)
        # NO_SESSION: the kernel exists but never ran. A push refused for the quota still creates it: on 10-28 the real
        # CLI answers arc-rows8-bench (refused 10-27 14:27 UTC) with "404 ... GetKernelSessionStatus"
        st = m.group(1) if m else ("NOT_CREATED" if "kernels.get" in out or "Permission" in out else
                                   "NO_SESSION" if "GetKernelSessionStatus" in out else "UNKNOWN")
        msg = re.search(r'Failure message: "([^"]*)"', out)
        k = S.k(name)
        k["statuses"].append({"t": iso(now()), "status": st, "version": k["version"],
                              "msg": (msg.group(1) if msg else "" if m else out[-200:])})
        if m or k["version"] is not None:  # only a real status line finds a kernel this state never pushed
            k["status"] = st
            if k["version"] is None:  # pushed outside this state (a lost state file or push reply): ask the API
                k.update(version=remote_version(k["slug"]) or "?", discovered=iso(now()))
        S.save()
    return S


def active(S):
    return [n for n, k in S.d["kernels"].items() if k["version"] is not None and (k["status"] or "PUSHED") in ACTIVE]


def lifecycle(S, name):
    k = S.d["kernels"].get(name)
    if not k or (k["version"] is None and k.get("status") in (None, "NOT_CREATED")):
        if k and k["pushes"]:
            return "REFUSED (" + k["pushes"][-1]["result"] + ")"
        return "NOT_PUSHED"
    st = k["status"] or "PUSHED"
    if st in DONE and k.get("verdict_version") == k["version"] and k.get("verdict"):
        return "PULLED"
    return st


def status_cmd(S, a):
    names = list(K) if a.all else [n for n, k in S.d["kernels"].items() if k["version"] is not None]
    refresh(S, names if a.all else [n for n in names if lifecycle(S, n) != "PULLED"])
    names = names or [n for n in S.d["kernels"]]
    if not DRY:
        S.event("status", ", ".join(f"{n} {lifecycle(S, n)}" for n in names))
    print_status(S)


def print_status(S):
    t = now()
    print(f"STATUS {hm(t)}; T0 (first push) {S.d['t0'] or '-'}; assumed GPU session limit {ASSUMED_LIMIT}")
    print(f"  {'name':10s} {'ver':>3s} {'state':14s} {'verdict':12s} pushed / expected result (pessimistic: + 7-17 h queue)")
    booked = 0.0
    for name in WAVE1 + [n for n in K if n not in WAVE1]:
        k = S.d["kernels"].get(name)
        if not k and K[name][0] == 2:
            continue
        lc = lifecycle(S, name)
        ok_p = [p for p in (k or {}).get("pushes", []) if p["result"] == "pushed"]
        booked += K[name][9] * len(ok_p)
        when = ""
        if ok_p:
            tp = parse_t(ok_p[-1]["t"])
            when = f"{tp.strftime('%H:%M')} -> ~{(tp + dt.timedelta(hours=K[name][8])).strftime('%a %H:%M')} " \
                   f"(<= {(tp + dt.timedelta(hours=K[name][8] + 17)).strftime('%a %H:%M')}) UTC"
            late = (t - tp).total_seconds() > 2.5 * K[name][8] * 3600
            if lc in ("RUNNING", "QUEUED", "NO_SESSION", "UNKNOWN") and late:  # NO_SESSION after a push: never started
                when += "  LATE: > 2.5x the typical time, look at the kernel page"
        warn = " INVALID SOURCES AT PUSH: check the kernel page" if any(p.get("warning") for p in ok_p) else ""
        print(f"  {name:10s} {str((k or {}).get('version') or '-'):>3s} {lc:14s} {str((k or {}).get('verdict') or '-'):12s} "
              f"{when}{warn}")
    print(f"  quota booked ~{booked:.1f} of {QUOTA_WEEK:.0f} h (estimates; the Kaggle UI quota bar is the truth)")
    for x in next_actions(S):
        print("  NEXT: " + x)


def next_actions(S):
    out = []
    done = [n for n in S.d["kernels"] if lifecycle(S, n) in DONE]
    if done:
        out.append("pull " + " ".join(done) + "   (python work_2026-10-27/saturday_go.py pull all)")
    todo = [n for n in WAVE1 if lifecycle(S, n) == "NOT_PUSHED" or lifecycle(S, n).startswith("REFUSED")]
    free = ASSUMED_LIMIT - len(active(S))
    if todo and free > 0:
        out.append(f"push 1: {free} free slot(s), next {', '.join(todo[:free])}")
    elif todo:
        out.append(f"wave 1 waiting for a slot: {', '.join(todo)} (re-run go / push 1 when a kernel finishes)")
    if active(S):
        out.append("running: " + ", ".join(active(S)) + "; re-run status / go in ~30-60 min (never loop on it)")
    for n in S.d["kernels"]:
        if lifecycle(S, n) == "PULLED" and gate(S, n) in ("MISSING", "READOUT_ERROR"):
            out.append(f"{n} is {gate(S, n)}: " + (action_for(S, n) if gate(S, n) == "MISSING" else
                       f"read sat_out/{n}_readouts/, fix, then pull {n} --no-download"))
    return out


# ---------------------------------------------------------------- push
def push_one(S, name, cmd):
    """-> 'pushed' | 'refused_quota' | 'refused_concurrency' | 'push_error' | 'exists' | 'not_ready'"""
    good, det, h = check_dir(name)
    if not good:
        print(f"  {name}: NOT pushed, push dir check FAILED: {det}")
        if not DRY:
            S.k(name)["pushes"].append({"t": iso(now()), "result": "not_ready", "out": det})
            S.event(cmd, f"{name} not_ready: {det}")
        return "not_ready"
    k = S.k(name)
    if k["version"] is None and not DRY:  # first push from this state: does the slug exist already (lost state)?
        refresh(S, [name])
        if k.get("discovered"):
            print(f"  {name}: {k['slug']} already exists remotely ({k['status']}); recorded, NOT pushed again "
                  f"(push {K[name][0]} --repush {name} pushes a new version)")
            S.event(cmd, f"{name} exists remotely ({k['status']}), not pushed")
            return "exists"
    rc, out = kaggle(["kernels", "push", "-p", push_dir(name)], timeout=600)
    if rc is None:
        return "pushed"
    m = PUSH_OK.search(out)
    res = "pushed" if m else "refused_quota" if QUOTA_MSG.search(out) else \
        "refused_concurrency" if CONC_MSG.search(out) else "push_error"
    rec = {"t": iso(now()), "result": res, "version": (int(m.group(1)) if m.group(1) else "?") if m else None, "sha": h,
           "rc": rc, "out": out.strip()[-600:]}
    if m and re.search(r"not valid (kernel|dataset|competition) sources", out):
        rec["warning"] = "invalid sources"
    k["pushes"].append(rec)
    if m:
        k.update(version=rec["version"], status="PUSHED", verdict=None, verdict_version=None)
        S.d["t0"] = S.d["t0"] or rec["t"]
    S.event(cmd, f"{name} {res}" + (f" version {rec['version']}" if m else f": {out.strip()[-200:]}"))
    print(f"  {name}: {res}" + (f", version {rec['version']}" if m else f": {out.strip()[-300:]}")
          + (" WARNING: the CLI reported invalid sources" if rec.get("warning") else ""))
    return res


def push_cmd(S, a, names=None, fresh=True, reserve=()):
    """reserve: wave-2 kernels decide asks for (the S1 path); wave 1 leaves them a slot each"""
    t = now()
    if t < parse_t(EARLIEST_PUSH) and not a.ignore_reset_time:
        print(f"NOT pushing: {iso(t)} is before the quota reset ({EARLIEST_PUSH}); the quota is exhausted until then "
              "(--ignore-reset-time overrides)")
        return []
    if not a.skip_preflight and not preflight_fresh(S):
        print("no PASS preflight in the last %.0f h: running it now" % PREFLIGHT_MAX_AGE_H)
        if preflight(S, a) != "PASS" and not DRY:
            print("NOT pushing: preflight FAIL (read the FAIL lines; --skip-preflight only after you have)")
            return []
    if names is None:
        if str(a.wave) == "1":
            names = [n for n in WAVE1 if n not in (a.skip or [])]
        else:
            names = [n for n in (a.only or []) if n in K]
            if not names or any(n not in K for n in (a.only or [])):
                print(f"push 2 needs --only NAME ... from: {', '.join(n for n in K if K[n][0] == 2)}")
                return []
        if a.only and str(a.wave) == "1":
            names = [n for n in names if n in a.only]
    if fresh and not DRY:
        refresh(S, active(S))
    cap = a.max_active if a.max_active is not None else ASSUMED_LIMIT
    done, n_dry = [], 0
    print(f"PUSH {iso(t)}: active {active(S) or 'none'}, limit {cap}, free {max(cap - len(active(S)), 0)}")
    for name in names:
        lc = lifecycle(S, name)
        if lc not in ("NOT_PUSHED",) and not lc.startswith("REFUSED") and name not in (a.repush or []):
            continue  # pushed already (running, done or pulled)
        if cap - len(active(S)) - n_dry - len(reserve) <= 0:  # recounted each time: a remote find takes a slot too
            print(f"  {name}: waiting for a free slot (limit {cap}" + (f"; reserved for {', '.join(reserve)}: push 2 "
                  f"--only {' '.join(reserve)}" if reserve else "") + "); re-run push / go later")
            continue
        if K[name][1] == "hybrid":
            q = quota_left()
            if q is not None and q - active_quota_h(S) < QUOTA_FLOOR_H:
                print(f"  {name}: NOT pushed: {q:.2f} GPU quota h left - ~{active_quota_h(S):.1f} h for the active "
                      f"kernels < {QUOTA_FLOOR_H} h (a commit run that hits the cap is stopped); re-run go later")
                continue
        booked = sum(K[n][9] for n, k in S.d["kernels"].items() for p in k["pushes"] if p["result"] == "pushed")
        if booked + K[name][9] > QUOTA_WEEK:
            print(f"  WARN {name}: ~{booked:.1f} + {K[name][9]:.1f} quota h booked > {QUOTA_WEEK:.0f} (estimates): check "
                  "the Kaggle quota bar; a run that hits the cap may be stopped (runbook 3)")
        r = push_one(S, name, f"push {a.wave}")
        done.append((name, r))
        n_dry += DRY and r == "pushed"
        if r in ("refused_quota", "refused_concurrency", "push_error"):
            print(f"  wave stopped at {name} ({r}); recorded; retry later with the same command (no loop)")
            break
    return done


# ---------------------------------------------------------------- pull + readouts
def readout_cmds(name, out):
    kind, tb, rows8 = K[name][1], K[name][5], K[name][6]
    if kind == "hybrid":
        c = [("gc", [sys.executable, os.path.join(V8, "v8_commit_readout.py"), out, "--mode", "off",
                     "--expect-route-order", "r1"] + (["--inline-commit"] if tb else []))]
        return c + ([("rows8c", [sys.executable, os.path.join(V8, "rows8_commit_check.py"), out])] if rows8 else [])
    if kind == "bench":
        return [("gr", [sys.executable, BENCH_RO, out])]
    return [("x1t", [sys.executable, x1t_readout(), out])]


def notebook_text(out):
    t = []
    for p in glob.glob(os.path.join(out, "*.log")):
        if os.path.basename(p) != "vllm_server.log":
            try:
                L = json.load(open(p, encoding="utf-8", errors="ignore"))
                t.append("".join(e.get("data", "") for e in L) if isinstance(L, list) else "")
            except Exception:
                t.append(open(p, encoding="utf-8", errors="ignore").read())
    return "\n".join(t)


def verdict_of(name, out, runs):
    """the readouts' stdout -> (verdict, detail)"""
    kind = K[name][1]
    if kind == "hybrid":
        if not any(os.path.basename(p) != "vllm_server.log" for p in glob.glob(os.path.join(out, "*.log"))):
            return "MISSING", "no notebook log in the downloaded output"
        v8 = runs.get("gc", "")
        fin = re.search(r"^=> (PASS|FAIL)", v8, re.M)
        if not fin:
            return "READOUT_ERROR", "v8_commit_readout.py printed no '=>' line"
        fids = re.findall(r"^FAIL\s+(\S+)", v8, re.M)
        r8 = None
        if "rows8c" in runs:
            m = re.search(r"^=> (PASS|FAIL)", runs["rows8c"], re.M)
            if not m:
                return "READOUT_ERROR", "rows8_commit_check.py printed no '=>' line"
            r8 = m.group(1)
        txt = notebook_text(out)
        tq = re.search(r"QWEN_TEMP: temperature ([0-9.]+)", txt)
        temp_bad = (K[name][7] and not (tq and float(tq.group(1)) == 1.0)) or (not K[name][7] and tq)
        det = f"v8 {fin.group(1)} (FAIL {fids or 'none'})" + (f", rows8 check {r8}" if r8 else "") + \
              (f", QWEN_TEMP line {tq.group(1) if tq else 'none'}" + (" WRONG" if temp_bad else "") if K[name][7] or tq else "")
        if temp_bad:
            return "FAIL", det
        if fin.group(1) == "PASS" and r8 in (None, "PASS"):
            return "PASS", det
        if fids and set(fids) <= TB_ONLY_IDS and r8 in (None, "PASS"):
            return "TB_ONLY", det
        return "FAIL", det
    if kind == "bench":
        if not glob.glob(os.path.join(out, "**", "rows8_r*.jsonl"), recursive=True):
            return "MISSING", "no rows8_r*.jsonl in the downloaded output"
        m = re.search(r"^G-R (PASS|FAIL)(.*)$", runs.get("gr", ""), re.M)
        b = re.search(r"^booking: (\S+)", runs.get("gr", ""), re.M)
        if not m:
            return "READOUT_ERROR", "rows8_readout.py printed no 'G-R' line"
        return m.group(1), f"G-R {m.group(1)}{m.group(2)[:200]}; booking {b.group(1) if b else '?'}"
    if not os.listdir(out):
        return "MISSING", "empty output"
    if "x1t" not in runs:
        return "READOUT_MISSING", "x1t_kaggle/x1tk_readout.py does not exist yet: stay at T 0.6; pull x1t --no-download later"
    m = None
    for m in re.finditer(r"X1TK VERDICT: (GO|NO-GO|INVALID)\b(.*)", runs["x1t"]):
        pass
    return (m.group(1), m.group(0)[:300]) if m else ("READOUT_ERROR", "no 'X1TK VERDICT:' line")


def pull_one(S, name, a):
    k = S.k(name)
    if k["version"] is None:
        print(f"  {name}: never pushed from this state; nothing to pull")
        return None
    if (k["status"] not in DONE) and not DRY:
        refresh(S, [name])
    if k["status"] not in DONE and not a.force and not DRY:
        print(f"  {name}: status {k['status']}, not finished; pull --force to fetch anyway")
        return None
    out = os.path.join(a.out_root, name)
    dl_rc = None
    if not a.no_download:
        if os.path.isdir(out) and os.listdir(out) and not DRY:
            prev = f"{out}.prev{len(k['pulls'])}_{now().strftime('%H%M%S')}"
            os.replace(out, prev)  # never delete an earlier download
            print(f"  {name}: earlier download kept as {os.path.relpath(prev, ROOT)}")
        if not DRY:
            os.makedirs(out, exist_ok=True)
        rc, txt = kaggle(["kernels", "output", k["slug"], "-p", out], timeout=3600)
        dl_rc = rc
        if rc not in (None, 0):
            print(f"  {name}: kernels output rc {rc}: {txt.strip()[-300:]}")
    if DRY:
        for tool, argv in readout_cmds(name, out):
            run(argv)
        return None
    runs, logs = {}, {}
    rdir = os.path.join(a.out_root, name + "_readouts")
    os.makedirs(rdir, exist_ok=True)
    have = os.path.isdir(out) and bool(os.listdir(out))
    for tool, argv in readout_cmds(name, out) if have else []:
        if not os.path.exists(argv[1]):
            continue  # the x1t readout before the other agent has written it
        rc, txt = run(argv, timeout=1800)
        runs[tool], logs[tool] = txt, os.path.join(rdir, tool + ".txt")
        open(logs[tool], "w", encoding="utf-8").write(txt)
    v, det = verdict_of(name, out, runs) if have else ("MISSING", "nothing downloaded")
    # never the decision value (verdict_version None: the next go / pull all fetches it again): a failed download (the
    # copy may be partial, e.g. a commit without its submission files would read FAIL) or pull --force on a run that
    # has not finished
    final = dl_rc in (None, 0) and k["status"] in DONE
    if dl_rc not in (None, 0):
        v, det = "DOWNLOAD_FAILED", f"kernels output rc {dl_rc}; the partial copy read {v}: {det}"[:400]
    elif not final:
        v, det = "PARTIAL", f"pulled while {k['status']} (pull --force); it read {v}: {det}"[:400]
    k["pulls"].append({"t": iso(now()), "version": k["version"], "dir": os.path.relpath(out, ROOT), "verdict": v,
                       "detail": det, "readouts": {t: os.path.relpath(p, ROOT) for t, p in logs.items()}})
    k.update(verdict=v, verdict_version=k["version"] if final else None, detail=det)
    if K[name][1] == "bench":
        b = re.search(r"booking (\S+)", det)
        k["booking"] = b.group(1) if b else None
    S.event(f"pull {name}", f"{v}: {det}")
    print(f"  {name} version {k['version']}: {v} :: {det}")
    for t, p in logs.items():
        print(f"      readout {t}: {os.path.relpath(p, ROOT)}")
    return v


def pull_cmd(S, a):
    names = [n for n in K if lifecycle(S, n) in DONE] if a.name == "all" else [a.name]
    if a.name != "all" and a.name not in K:
        raise SystemExit(f"unknown kernel {a.name}; one of {', '.join(K)} or all")
    if not names:
        print("pull all: no finished kernel waiting to be pulled")
    for n in names:
        pull_one(S, n, a)


# ---------------------------------------------------------------- decide
def gate(S, name):
    """the decision value of a kernel: PASS | FAIL | TB_ONLY | GO | NO-GO | INVALID | READOUT_MISSING | READOUT_ERROR
    for a pulled latest version, else MISSING (pulled, nothing usable) or PENDING / NOT_PUSHED / REFUSED"""
    k = S.d["kernels"].get(name)
    lc = lifecycle(S, name)
    if lc == "PULLED":
        return k["verdict"]
    return "NOT_PUSHED" if lc == "NOT_PUSHED" or lc.startswith("REFUSED") else "PENDING"


def tri(S, name, want):
    """True / False / None (not known yet) for 'kernel's gate == want'"""
    g = gate(S, name)
    if g in ("PENDING", "NOT_PUSHED", "MISSING"):
        return None
    return g == want


def action_for(S, name):
    lc, g = lifecycle(S, name), gate(S, name)
    w = K[name][0]
    if g == "MISSING":
        return f"pull {name} again; if still MISSING: push {w} --repush {name}"
    if lc == "NOT_PUSHED" or lc.startswith("REFUSED"):
        return f"push {w}" + ("" if w == 1 else f" --only {name}") + f"   ({LABEL[name]})"
    if lc in DONE:
        return f"pull {name}"
    return f"wait for {name} ({lc}); status / go later"


def choose_s1(S, t):
    """-> (config or None, rule text, waits [(kernel, action)], fallback config or None)"""
    t0 = parse_t(S.d["t0"]) if S.d["t0"] else None
    past = t0 is not None and (t - t0).total_seconds() > S1_CUTOFF_H * 3600
    blocked = None
    for cfg, reqs, rule in CHAIN:
        v = [tri(S, n, w) for n, w in reqs]
        if False in v:
            continue
        if all(v):
            if blocked:
                return cfg, rule + f" [cutoff T0 + {S1_CUTOFF_H:.0f} h passed while waiting for {blocked[0]}]", [], None
            return cfg, rule, [], None
        if blocked is None:
            blocked = (cfg, rule, [(n, action_for(S, n)) for (n, w), x in zip(reqs, v) if x is None])
            if not past:
                # keep looking only to name the fallback that is already available
                fb = next((c for c, rq, _ in CHAIN[CHAIN.index((cfg, reqs, rule)) + 1:]
                           if all(tri(S, n, w) for n, w in rq)), None)
                return None, f"WAIT for {LABEL[cfg]}: {rule}", blocked[2], fb
    if blocked:
        return None, f"WAIT for {LABEL[blocked[0]]}: {blocked[1]} (cutoff passed, but no lower config passed either)", \
            blocked[2], None
    # say what actually failed: a noTB build is pre-registered (and pushed) only after a TB_ONLY G-C (3.3 rows 3 / 4)
    seen = ", ".join(f"{LABEL[n]} {gate(S, n)}" for n in ("rows8", "v74", "v73", "v74notb", "v73notb")
                     if n in ("rows8", "v74", "v73") or gate(S, n) != "NOT_PUSHED")
    death = [n for n in ("v74", "v73") if "'TB6'" in ((S.d["kernels"].get(n) or {}).get("detail") or "")]
    return None, ("NO PRE-REGISTERED S1 (" + seen + "): no row of 3.3 passed; a noTB build is pre-registered only "
                  "after a G-C that fails ONLY on TB0-TB5 (TB_ONLY). Ask Eesh (diagnose from sat_out/<name>_readouts/; "
                  "his options include `push 2 --only v73notb` or `push 1 --repush v73`)" +
                  (f"; {' and '.join(LABEL[n] for n in death)} FAILed TB6 (an ENGINE_DEATH in a TB build): the noTB "
                   "build is the likely fix" if death else "")), [], None


_SPEED = {}  # t_speed results of this process (decide clears it)


def t_speed(S, base, tw):
    """X1TK_PREREG speed rule (c) for the T build tw against its T 0.6 twin base, on their pulled G-C commit outputs and
    the rho of the X1TK VERDICT line (v8_tests/t_speed_check.py) -> (PASS | FAIL | INVALID, speed-adjusted rho or None,
    the 'T SPEED:' line). Never raises: any error is INVALID (the twin stays at T 0.6)."""
    x, kb, kt = (S.d["kernels"].get(n) or {} for n in ("x1t", base, tw))
    m = re.search(r"\brho ([0-9]+\.[0-9]+)", x.get("detail") or "")
    dirs = tuple(os.path.join(ROOT, k["pulls"][-1]["dir"]) if k.get("pulls") else None for k in (kt, kb))
    key = (m.group(1) if m else None,) + dirs
    if key not in _SPEED:
        if None in key:
            _SPEED[key] = ("INVALID", None, f"T SPEED: INVALID no X1-T-K rho or no pulled G-C output of {tw} / {base}")
        else:
            try:
                if V8 not in sys.path:
                    sys.path.insert(0, V8)
                import t_speed_check
                r = t_speed_check.speed(dirs[0], dirs[1], float(key[0]))
                _SPEED[key] = (r["verdict"], r["rho_adj"], r["line"])
            except Exception as e:
                _SPEED[key] = ("INVALID", None, f"T SPEED: INVALID t_speed_check.py raised {e!r}"[:300])
    return _SPEED[key]


def twin_overlay(S, cfg, slot=2):
    """-> (config for this slot, note, actions): X1TK GO + the T twin's own G-C PASS + the speed rule (c) -> the twin,
    at S2 only (rule 2 of 10-28: S1 never waits for and never is a T twin; a twin's first draw is S2). At S1 the note and
    the twin's push action are kept, so its G-C is read before S2."""
    if cfg is None or cfg not in TWIN:
        return cfg, "", []
    x, tw = gate(S, "x1t"), TWIN[cfg]
    if x != "GO":
        why = {"PENDING": "X1-T-K not read yet", "NOT_PUSHED": "X1-T-K not pushed"}.get(x, f"X1TK {x}")
        return cfg, f"temperature: T 0.6 ({why})", []
    g = gate(S, tw)
    s1 = " S1 is never a T twin (rule 2, 10-28): S1 stays T 0.6, S2 may use it." if slot == 1 else ""
    if g == "PASS":
        sv, _, line = t_speed(S, cfg, tw)
        if sv == "PASS":
            if slot == 1:
                return cfg, f"temperature: X1TK GO, {tw}'s own G-C PASS, {line}.{s1}", []
            return tw, f"temperature: X1TK GO, {tw}'s own G-C PASS, {line} -> the T 1.0 twin", []
        return cfg, f"temperature: X1TK GO and {tw}'s own G-C PASS, but {line}: stay at T 0.6", []
    if g in ("PENDING", "NOT_PUSHED", "MISSING"):
        return cfg, (f"temperature: X1TK GO but {tw}'s G-C is {g}: this slot stays T 0.6" +
                     (s1 if slot == 1 else f" (S2 is the only slot a T twin can take, and it does not wait for it)")), \
            [(tw, action_for(S, tw))]
    return cfg, f"temperature: X1TK GO but {tw}'s G-C is {g}: stay at T 0.6", []


def twin_final(S, cfg):
    """True when S2's temperature overlay can no longer change: X1TK read NO-GO / INVALID, or GO and the twin's G-C read
    (on PASS the speed rule is measured from the pulled outputs, so that is fixed too)"""
    x = gate(S, "x1t")
    if cfg not in TWIN or x in ("NO-GO", "INVALID"):
        return True
    return x == "GO" and gate(S, TWIN[cfg]) in ("PASS", "FAIL", "TB_ONLY")


def ev(S, cfg):
    """offline EV over version 7 (the picks and the S3 leader; never the public score)"""
    if cfg == "v7":
        return 0.0
    b = (S.d["kernels"].get("rows8") or {}).get("booking") or "+0.45"
    r8 = float(b) if re.match(r"^[+-]?[0-9.]+$", b) else 0.0
    base = PATHFIX.get(BASE.get(cfg, cfg), BASE.get(cfg, cfg))
    e = EV_R1 + (EV_TB if base in ("v73", "v74") else 0.0) + (r8 if base in ("v74", "v74notb") else 0.0)
    return e + (ev_t(S, cfg) if K[cfg][7] else 0.0)


def ev_t(S, cfg):
    """the T 1.0 part of a T build's EV, booked at its speed-adjusted rho (X1TK_PREREG speed rule): EV_T x (rho_adj - 1)
    / (EV_T_RHO - 1); 0 without X1TK GO or without a speed measure"""
    if gate(S, "x1t") != "GO":
        return 0.0
    adj = t_speed(S, BASE[cfg], cfg)[1]
    return EV_T * (adj - 1) / (EV_T_RHO - 1) if adj is not None else 0.0


def read_subs(a):
    """our submissions as dicts (ref, date, cfg, version, draw, status, score), oldest first; None if unknown"""
    if a.subs_csv:
        txt = open(a.subs_csv, encoding="utf-8").read()
    else:
        rc, txt = kaggle(["competitions", "submissions", COMP, "--csv"], timeout=120)  # read-only listing
        # the CSV header at a line start: a CLI notice line before it (run() drops only the 'outdated' one) must not
        # read as a failed listing, which prints no command at all (10-28 final review)
        if rc is None or rc != 0 or not re.search(r"(?m)^ref,fileName,", txt):
            return None
    h = re.search(r"(?m)^ref,", txt)
    rows = []
    for r in csv.DictReader(io.StringIO(txt[h.start():] if h else txt)):
        d, m = r.get("description") or "", SUB_TAG.match(r.get("description") or "")
        cfg = {"v73notbt": "v73notb_t", "v74notbt": "v74notb_t"}.get(m.group(1), m.group(1)) if m else \
            "v7" if V7_TAG.match(d) else None
        if not cfg:
            continue
        try:
            score = float(r.get("publicScore") or "nan")
        except ValueError:
            score = float("nan")
        rows.append({"ref": r["ref"], "date": r.get("date", ""), "cfg": cfg, "version": int(m.group(2)) if m else 7,
                     "draw": int(m.group(3) or 1) if m else None,
                     "status": (r.get("status") or "").replace("SubmissionStatus.", ""), "score": score, "desc": d})
    return sorted(rows, key=lambda x: x["date"])


def command(S, cfg, subs):
    """submit_poller.sh VERSION MAX_HOURS SLUG [DRAW]: VERSION = the version whose G-C was read; DRAW only for a repeat"""
    ver = (S.d["kernels"].get(cfg) or {}).get("verdict_version")
    n = sum(1 for s in subs if s["cfg"] == cfg and s["version"] == ver)
    v = ver if isinstance(ver, int) else "<VERSION? read it on the kernel page>"
    return f"bash {POLLER} {v} 30 {K[cfg][3]}" + (f" {n + 1}" if n else "")


# 10-31 ~07:30 UTC, Eesh in chat: "do whatever helps me win the competition". S2 / S3 are no longer bound to further
# draws of S1's config: they go to the path-fixed build (make_pathfix_builds.py) with the highest offline EV whose own
# G-C PASSed (a ROWS8 build also needs G-R PASS, a T build X1TK GO + T SPEED PASS against its T 0.6 path-fixed twin),
# whatever S1 scored. Plain builds stay the fallback when no path-fixed build passed. 1/day, 1 pending, 3 in total.
EV_POLICY = os.environ.get("SATGO_EV_POLICY", "1") != "0"  # SATGO_EV_POLICY=0: the 10-28 rules (their tests)
PATHFIX_CFGS = ("v73p", "v73tp", "v74p", "v74tp")


def policy_reqs(c):
    return ([("rows8", "PASS")] if K[c][6] else []) + ([("x1t", "GO")] if K[c][7] else [])


def ev_choice(S):
    """-> (config or None, rule, can_change): the 10-31 policy's S2 / S3 config; can_change while a config that could
    still qualify is running (re-decided at the next run while today's slot is used)"""
    ready, running = [], []
    for c in PATHFIX_CFGS:
        v = [tri(S, n, w) for n, w in policy_reqs(c)]
        if False in v:
            continue
        g = gate(S, c)
        if g == "PASS" and all(v) and (not K[c][7] or t_speed(S, BASE[c], c)[0] == "PASS"):
            ready.append(c)
        elif lifecycle(S, c) not in ("NOT_PUSHED",) and g == "PENDING" or (g == "PASS" and None in v):
            running.append(c)
    if not ready:
        return None, "no path-fixed build has passed yet", bool(running)
    best = max(ready, key=lambda c: (ev(S, c), -PATHFIX_CFGS.index(c)))
    later = [c for c in running if ev(S, c) > ev(S, best) or K[c][6] or K[c][7]]
    return best, (f"10-31 policy (Eesh: 'do whatever helps me win'): the path-fixed build with the best offline EV "
                  f"(+{ev(S, best):.2f}) and its own G-C PASS" + (f"; still running: {', '.join(later)}" if later else "")),         bool(later)


def policy_pushes(S):
    """[(kernel, action)]: the path-fixed builds to push now. 10-31 ~12:00 UTC, 12.6 GPU quota h left (Eesh): a ROWS8
    build only after G-R PASS, a T build only on X1TK GO and after its T 0.6 twin's own G-C PASS (its speed rule reads
    that run, and a twin that FAILed would make the T run wasted quota). push_cmd also checks the live quota."""
    out = []
    for c in PATHFIX_CFGS:
        v = dict((n, tri(S, n, w)) for n, w in policy_reqs(c))
        if (K[c][6] and v.get("rows8") is not True) or (K[c][7] and (v.get("x1t") is not True or gate(S, BASE[c]) != "PASS")):
            continue
        if lifecycle(S, c) == "NOT_PUSHED":
            out.append((c, action_for(S, c)))
    return out


def decide(S, a, subs=None, record=True):
    t = now()
    _SPEED.clear()  # the speed rule reads the pulled outputs as they are now
    subs = read_subs(a) if subs is None else subs
    print(f"DECISION {hm(t)} (pre-registered: GOLD2_PLAN 5.1 / 5.4, SATURDAY_BUILDS 3.3, G-H public >= {HEALTHY}; "
          "nothing here submits)")
    print("  gates:")
    for n in ["rows8", "v73", "v74", "v73notb", "v74notb", "x1t", "v73t", "v74t", "v73notb_t", "v74notb_t", "v73p", "v73tp",
              "v74p", "v74tp"]:
        k = S.d["kernels"].get(n) or {}
        if K[n][0] == 2 and not k:
            continue
        print(f"    {LABEL[n]:22s} {gate(S, n):14s} {(k.get('detail') or '')[:150]}")
    failed = subs is None and not DRY
    if subs is None:
        print("  submissions: unknown (" + ("dry run; assuming none since the reset)" if DRY else
              "the listing FAILED): no submit command this run, since the next slot is unknown; re-run go"))
        subs = []
    ours = [s for s in subs if s["cfg"] != "v7"]
    pend = [s for s in subs if s["status"] == "PENDING"]
    today = t.strftime("%Y-%m-%d")
    used = [s for s in subs if s["date"][:10] == today]
    for s in ours:
        print(f"  submitted: {s['ref']} {s['date'][:16]} {LABEL[s['cfg']]} version {s['version']} draw {s['draw']} "
              f"{s['status']} {s['score'] if s['score'] == s['score'] else ''}")
    slot = len(ours) + 1
    res = {"slot": slot, "config": None, "command": None, "push": [], "wait": []}
    cfg, waits, notes, final, policy = None, [], [], False, False
    if failed:
        slot, rule = "?", "the submissions listing failed: no command this run (re-run go)"
    elif slot > MAX_SUBS:
        rule = f"all {MAX_SUBS} pre-approved submissions are in (10-28 scope): no command; a 4th needs Eesh"
    elif slot == 1:
        cfg, rule, waits, fb = choose_s1(S, t)
        if fb:
            notes.append(f"ready fallback if this wait ends (cutoff T0 + {S1_CUTOFF_H:.0f} h): {LABEL[fb]}")
    elif slot == 2:
        s1 = ours[0]
        if s1["status"] == "PENDING":
            rule = f"WAIT: S1 ({s1['ref']}) is still scoring; S2 goes when it lands and G-H is read"
            # runbook 3: on X1TK GO the twin of S1's config is pushed while S1 scores, so its G-C is read before S2
            waits = policy_pushes(S) if EV_POLICY else twin_overlay(S, s1["cfg"])[2]
        elif EV_POLICY and ev_choice(S)[0]:
            cfg, rule, chg = ev_choice(S)
            final, policy = not chg, True
        elif s1["status"] == "COMPLETE" and s1["score"] >= HEALTHY:
            cfg, rule = s1["cfg"], f"S1 healthy ({s1['score']} >= {HEALTHY}): a second draw of S1's config"
            final = twin_final(S, cfg)
        else:  # G-H failed: no healthy config to draw again, so outside the 10-28 scope; name runbook 4.4's fallback
            rows = {c: rq for c, rq, _ in CHAIN}
            fb = next((c for c in ("v73", "v73notb") if all(tri(S, n, w) for n, w in rows[c])), None)
            fb = fb if fb and fb != BASE.get(s1["cfg"], s1["cfg"]) else None
            rule = (f"S1 unhealthy ({s1['status']} {s1['score']}): S2/S3 are pre-approved only as further draws of a "
                    "healthy config (10-28), so ask Eesh" + (
                        f"; runbook 4.4's fallback would be {LABEL[fb]} version "
                        f"{(S.d['kernels'].get(fb) or {}).get('verdict_version')} (its own G-C PASS)" if fb
                        else "; S1 was the v7.3 fallback itself"))
    else:
        healthy = [s for s in subs if s["status"] == "COMPLETE" and s["score"] >= HEALTHY]
        lead = max(healthy, key=lambda s: (ev(S, s["cfg"]), -subs.index(s)))["cfg"] if healthy else None
        if pend:
            rule = (f"WAIT: S{slot - 1} ({pend[0]['ref']}) is still scoring; S{slot} is chosen once it lands (a further "
                    "draw of the best healthy config by offline EV)")
            waits = policy_pushes(S) if EV_POLICY else []
        elif EV_POLICY and ev_choice(S)[0]:
            cfg, rule, chg = ev_choice(S)
            final, policy = not chg, True
        elif lead in (None, "v7"):
            rule = ("no healthy draw at all: ask Eesh" if not lead else
                    "the leader is version 7 itself (no healthy new draw): ask Eesh")
        else:
            cfg, final = lead, True
            rule = f"another draw of the leader by offline EV (+{ev(S, lead):.2f} over v7)"
            tw = twin_overlay(S, lead)[0]
            if tw != lead:  # rule 2 (10-28): a T twin's first draw is S2 only
                notes.append(f"temperature: {tw} passed X1TK GO + its own G-C + T SPEED only after S2; a T twin's first "
                             f"draw is S2 only (rule 2, 10-28), so S{slot} stays {LABEL[lead]} (Eesh's call otherwise)")
    print(f"  S{slot}: {LABEL.get(cfg, '-') if cfg else '-'}  <- {rule}")
    for x in notes:
        print("      " + x)
    if cfg and slot in (1, 2) and not policy:
        cfg2, note, tw_act = twin_overlay(S, cfg, slot)
        if note:
            print("      " + note)
        cfg, waits = cfg2, waits + tw_act
    for n, x in waits:
        print(f"      needs {n}: {x}")
        res["push" if x.startswith("push") else "wait"].append(n)
    if cfg:
        res["config"] = cfg
        if not pend and not used or final:
            res["command"] = command(S, cfg, subs)
            if used:
                print(f"      today's UTC slot ({used[-1]['ref']}) is used: the poller waits for 00:00 UTC; this choice "
                      "can no longer change")
            print(f"  APPROVAL NEEDED (Eesh): {res['command']}")
            print("      (the poller submits once no submission is pending and today's UTC slot is free; it never runs "
                  "from this script; it logs a line every 20 min, so a submit_poller.log silent for > 25 min means it "
                  "died: arm it again)")
        else:
            print(f"      NOT ARMED YET: {'a submission is pending' if pend else f'today UTC slot ({today}) is used'} "
                  "and this choice can still change (the T twin's G-C / X1TK): go prints the command at its first run "
                  "once the slot is free, re-decided then")
    # provisional final picks: healthy draws by offline EV, never by public score
    healthy = [s for s in subs if s["status"] == "COMPLETE" and s["score"] >= HEALTHY]
    picks = sorted(healthy, key=lambda s: (-ev(S, s["cfg"]), subs.index(s)))[:2]
    res["picks"] = [p["ref"] for p in picks]
    if picks:
        print("  PICKS (provisional, offline EV only; set them in the Kaggle UI now, Kaggle may auto-pick by public "
              "score): " + "; ".join(f"{p['ref']} {LABEL[p['cfg']]} (EV +{ev(S, p['cfg']):.2f})" for p in picks))
    # K2 (forge 2, work_2026-10-30_forge/FORGE2_PLAN.md lever #1): a new draw counts for the picks only at public >=
    # PICK_FLOOR, since a run on a degraded host scores low in public and private alike; the v7 draws are the fallback
    k2 = [s for s in subs if s["status"] == "COMPLETE" and (s["cfg"] == "v7" or s["score"] >= PICK_FLOOR)]
    k2 = sorted(k2, key=lambda s: (-ev(S, s["cfg"]), -s["score"], subs.index(s)))[:2]
    res["picks_k2"] = [p["ref"] for p in k2]
    if k2:
        print(f"  PICKS-K2 (floor public >= {PICK_FLOOR} + offline EV, else the v7 draws; Eesh selects them by hand): "
              + "; ".join(f"{p['ref']} {LABEL[p['cfg']]} ({p['score']})" for p in k2))
    for x in next_actions(S):
        print("  NEXT: " + x)
    if record and not DRY:
        S.d.setdefault("decisions", []).append({"t": iso(t), **{k_: v for k_, v in res.items()}})
        S.save()
    return res


# ---------------------------------------------------------------- go
def go_cmd(S, a):
    """status -> pull the finished -> the wave-2 kernels decide asks for (the S1 path's noTB build, the T twin on X1TK
    GO), pushed first since the S1 path outranks the rest of wave 1 (e.g. X1-T-K's 6 h run) and the crons run plain
    `go` (10-28 timeline simulation: without this the noTB fallback and the twin were never pushed);
    --no-auto-wave2 only keeps a slot free for each -> wave 1 -> decide"""
    if not DRY:
        refresh(S, active(S))
    a.name, a.force = "all", False
    pull_cmd(S, a)
    subs = read_subs(a)
    with contextlib.redirect_stdout(io.StringIO()):
        want = [n for n in decide(S, a, subs=subs, record=False)["push"] if K[n][0] == 2]
    auto = not a.no_auto_wave2
    if want and auto:
        a.wave, a.only, a.repush = 2, want, None
        print("auto-wave2: pushing " + ", ".join(want) + " first (the S1 path outranks the rest of wave 1)")
        push_cmd(S, a, fresh=False)
    a.wave, a.only, a.repush = 1, None, None
    push_cmd(S, a, fresh=False, reserve=() if auto else want)
    decide(S, a, subs=subs)
    print_status(S)


def main(argv=None):
    global DRY
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dry-run", action="store_true", help="print every command, run and write nothing")
    common.add_argument("--state", default=os.environ.get("SATGO_STATE") or os.path.join(HERE, "saturday_state.json"))
    common.add_argument("--out-root", default=os.environ.get("SATGO_OUT") or os.path.join(HERE, "sat_out"))
    pushopt = argparse.ArgumentParser(add_help=False)
    pushopt.add_argument("--max-active", type=int, default=None, help=f"GPU session cap (default {ASSUMED_LIMIT})")
    pushopt.add_argument("--skip-preflight", action="store_true")
    pushopt.add_argument("--ignore-reset-time", action="store_true")
    pushopt.add_argument("--skip", nargs="*", default=[])
    pushopt.add_argument("--repush", nargs="*", default=[], help="push a new version of these (after a failed run)")
    subsopt = argparse.ArgumentParser(add_help=False)
    subsopt.add_argument("--subs-csv", default=None, help="a saved `kaggle competitions submissions --csv` listing")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("preflight", parents=[common])
    p = sp.add_parser("push", parents=[common, pushopt])
    p.add_argument("wave", choices=["1", "2"])
    p.add_argument("--only", nargs="*", default=None)
    p = sp.add_parser("status", parents=[common])
    p.add_argument("--all", action="store_true", help="also ask about kernels this state never pushed")
    p = sp.add_parser("pull", parents=[common])
    p.add_argument("name")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-download", action="store_true", help="re-run the readouts on what is already there")
    sp.add_parser("decide", parents=[common, subsopt])
    p = sp.add_parser("go", parents=[common, pushopt, subsopt])
    p.add_argument("--auto-wave2", action="store_true", help="the default since 10-28 (kept for old command lines)")
    p.add_argument("--no-auto-wave2", action="store_true",
                   help="do not push the wave-2 kernels decide asks for; keep a slot free for each instead")
    p.add_argument("--no-download", action="store_true")
    a = ap.parse_args(argv)
    DRY = a.dry_run
    a.out_root = os.path.normpath(a.out_root)
    with State(os.path.normpath(a.state)) as S:
        if a.cmd == "preflight":
            return 0 if preflight(S, a) == "PASS" or DRY else 1
        if a.cmd == "push":
            push_cmd(S, a)
            print_status(S)
        elif a.cmd == "status":
            status_cmd(S, a)
        elif a.cmd == "pull":
            pull_cmd(S, a)
        elif a.cmd == "decide":
            decide(S, a)
        else:
            go_cmd(S, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
