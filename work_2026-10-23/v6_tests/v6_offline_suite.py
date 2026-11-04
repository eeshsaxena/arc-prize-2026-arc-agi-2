#!/usr/bin/env python3
"""v6 offline test suite for qwen_phase.py (A1 abort-if-no-progress, A3 merge rule) and the built v6 notebook.

CPU only. No GPU, no Kaggle API, nothing is pushed or submitted. The sources, the built notebooks and
work_2026-10-23/v5_snapshot are only read; their sha256 is taken before and after the run (section Z).
Written independently of the implementer's test_*.py files in this folder.

  A  A1 rule: vendored helpers == the research originals; the possessive TRAIL_JUNK / LABEL_LIKE / LABEL_HEAD give
     the simulated (backtracking) patterns' results on every G2c line + 200K fuzz lines and stay under 50 ms on
     adversarial lines (review 2026-10-24); expected_shape / prompt_rows / new_rows on handcrafted
     texts; the real watch closure that solve() builds; exact reproduction of the addendum's in-sample numbers on
     the 48 G2c traces (each trace cut at exact Qwen3.8 token positions, as the live stream would be)
  B  stream() + watch through an instrumented fake aiohttp session (per-chunk usage, final-only usage, no usage),
     solve() outcomes (aborted / NVARC kept / cheap forced commit / --no-abort-commit-blank / --abort-min-rows /
     deadline cancel + sweep), then the real main() against a real local aiohttp SSE server; a finish_reason
     "abort" sent by vLLM itself is handled as in v5 (A1's sentinel is A1_ABORT = "a1_abort")
  C  A1 off (default and --abort-at 0) vs the v5 snapshot on the same server: byte-identical requests, records,
     submission and log
  D  A3 merge on a synthetic submission, modes recorded by finish(), end to end through main() at --route-votes 5
  E  v5 regression: v5_offline_check.py against v6 and against the v5 snapshot (results must be identical)
  F  storage insurance: the cell 1 / cell 10 code taken from the built notebook, run with temp dirs under Git Bash
     (fake nvidia-smi for the all-4-GPUs trigger and the 900 s timer, 8 parallel cp largest first, kills, failures)
  G  the built notebook vs the v5 snapshot notebook; effective client args and vLLM command in both modes;
     reproducible rebuild from the current sources with MAX_BATCHED unset / 8192 / 0
  R  the v6 commit read-out (v6_commit_readout.py) via test_readout.py
  Z  nothing under test was modified by the suite

2026-10-27 (v8 prep): section G checks the SHIPPED notebook (hybrid_nb_b/ = version 7 = v6 built with MAX_BATCHED=0)
against its own sources, work_2026-10-27/v7_snapshot/ (12 G checks expected v6's 8192 and failed since version 7).
Sections A-E keep testing the live qwen_phase.py, which is v8 now (--harness off == version 7); hybrid_nb/ holds the
v8 build (work_2026-10-27/v8_tests/test_v8_build.py).

Run:  python v6_tests/v6_offline_suite.py [--only ABCDEFGRZ] [--keep-tmp]
Env:  V6_SUITE_TMP = parent directory for temp files (default: the system temp dir)
Exit code 0 iff every check passes.
"""
import argparse, ast, asyncio, builtins, bz2, contextlib, difflib, glob as globmod, hashlib, importlib.util, io, json
import math, os, pickle, re, shutil, signal, socket, subprocess, sys, tempfile, textwrap, threading, time, traceback

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
HY = ROOT + "/work_2026-10-07/hybrid"
W23 = ROOT + "/work_2026-10-23"
QP6 = HY + "/qwen_phase.py"
BUILD = HY + "/build_hybrid.py"
QP5 = W23 + "/v5_snapshot/qwen_phase.py"
NB6 = HY + "/hybrid_nb_b/arc-agi2-hybrid-v4.ipynb"
NB6A = HY + "/hybrid_nb/arc-agi2-hybrid-v4.ipynb"
META6 = HY + "/hybrid_nb_b/kernel-metadata.json"
NB5 = W23 + "/v5_snapshot/hybrid_nb_b_v5/arc-agi2-hybrid-v4.ipynb"
META5 = W23 + "/v5_snapshot/hybrid_nb_b_v5/kernel-metadata.json"
V3PUSH = ROOT + "/work_2026-10-07/v3_push"
TOKDIR = W23 + "/qwen38_tokenizer"
EVAL2 = ROOT + "/kaggle/combined/arc-agi_evaluation2_challenges.json"
TRAIN2 = ROOT + "/kaggle/combined/arc-agi_training2_challenges.json"
G2C = ROOT + "/work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl"
GRID_EXTRACT = W23 + "/research2/trace_mining/grid_extract.py"
TRACE_MINING = W23 + "/research2/trace_mining/trace_mining.py"
ABORT_EXACT = W23 + "/research2/addendum_checks/abort_inputs_exact.json"
V5CHECK = W23 + "/v5_offline_check.py"
V7 = ROOT + "/work_2026-10-27/v7_snapshot"  # the sources of the shipped hybrid_nb_b/ (version 7)
SHIPPED_QP, SHIPPED_BUILD, SHIPPED_MB = V7 + "/qwen_phase.py", V7 + "/build_hybrid.py", 0
SHIPPED_MBF = "--max-num-batched-tokens %d" % SHIPPED_MB if SHIPPED_MB else ""

CLI = argparse.ArgumentParser()
CLI.add_argument("--only", default="ABCDEFGRZ")
CLI.add_argument("--keep-tmp", action="store_true")
OPT = CLI.parse_args()
TMP = tempfile.mkdtemp(prefix="v6suite_", dir=os.environ.get("V6_SUITE_TMP") or None).replace("\\", "/")
T_START = time.time()
END = str(int(time.time()) + 3 * 3600)  # one --end-time for every main() run, so all requests are comparable

# ------------------------------------------------------------------ reporting
RESULTS = []


def check(sec, name, ok, detail=""):
    ok = bool(ok)
    RESULTS.append((sec, name, ok, detail))
    print(f"[{sec}] {'PASS' if ok else 'FAIL'} {name}" + (f" :: {detail}" if detail else ""), flush=True)
    return ok


def info(sec, msg):
    print(f"[{sec}] INFO {msg}", flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


WATCHED = [QP6, BUILD, NB6, NB6A, META6, HY + "/hybrid_nb/kernel-metadata.json", GRID_EXTRACT] + sorted(
    p for p in globmod.glob(W23 + "/v5_snapshot/**/*", recursive=True) + globmod.glob(V7 + "/**/*", recursive=True)
    if os.path.isfile(p))
H0 = {p: sha(p) for p in WATCHED}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


qp = load(QP6, "qp_v6")
v5 = load(QP5, "qp_v5")
qs = load(SHIPPED_QP, "qp_shipped")  # section G: the qwen_phase.py inside the shipped notebook
GE = load(GRID_EXTRACT, "grid_extract_orig")
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(TOKDIR)
EV2 = json.load(open(EVAL2))
TRN2 = json.load(open(TRAIN2))
TR = [json.loads(l) for l in open(G2C, encoding="utf-8")]
EX = {d["key"]: d for d in json.load(open(ABORT_EXACT))}
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
BASH = shutil.which("bash")

# ------------------------------------------------------------------ section E runs in the background (2 x ~80 s)
E_OUT = {}


def _run_v5_checks():
    try:
        s = open(V5CHECK, encoding="utf-8").read()
        old = 'ROOT + "/work_2026-10-07/hybrid/qwen_phase.py"'
        E_OUT["replace_count"] = s.count(old)
        p5 = TMP + "/v5_offline_check_on_v5_snapshot.py"
        open(p5, "w", encoding="utf-8").write(s.replace(old, 'ROOT + "/work_2026-10-23/v5_snapshot/qwen_phase.py"'))
        for tag, path in (("v6", V5CHECK), ("v5", p5)):
            t0 = time.time()
            r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=1200)
            E_OUT[tag] = (r.returncode, r.stdout, r.stderr[-2000:], time.time() - t0)
    except Exception:
        E_OUT["error"] = traceback.format_exc()


E_THREAD = None
if "E" in OPT.only:
    E_THREAD = threading.Thread(target=_run_v5_checks, daemon=True)
    E_THREAD.start()

# ------------------------------------------------------------------ helpers shared by the sections
class _ArgsCaptured(Exception):
    pass


def parse_real_args(mod, argv):
    """The Namespace mod.main()'s own argparse produces for argv (main() is stopped right after parse_args)."""
    orig = argparse.ArgumentParser.parse_args
    box = {}

    def grab(self, args=None, namespace=None):
        box["ns"] = orig(self, args, namespace)
        raise _ArgsCaptured

    argparse.ArgumentParser.parse_args = grab
    old = sys.argv
    sys.argv = ["qwen_phase.py"] + [str(x) for x in argv]
    try:
        mod.main()
    except _ArgsCaptured:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
        sys.argv = old
    return box["ns"]


def runner_args(mod, argv, url="http://fake"):
    a = parse_real_args(mod, ["--end-time", END] + list(argv))
    a.url = url
    a.sweep_at = a.end_time - a.sweep_margin
    a.admit_until = a.sweep_at - a.admit_margin
    return a


PROSE = "Looking at the examples again, the shapes seem to slide toward the wall of the same color. "
ANSWER = "[[3, 3], [3, 3]]"
ANSWER_G = [[3, 3], [3, 3]]
_PC, _TS = {}, {}


def ntok(s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def prose(n):
    """Digit-free filler of at least n tokens (BPE merges across sentence boundaries, so grow until it fits)."""
    if n not in _PC:
        k = n // ntok(PROSE) + 2
        while ntok(PROSE * k) < n:
            k += max(1, k // 10)
        _PC[n] = PROSE * k
    return _PC[n]


def tok_strings(text):
    """Per-token strings whose concatenation is exactly text (what a server streams token by token)."""
    if text not in _TS:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        ts = [tok.decode([i]) for i in ids]
        assert "".join(ts) == text, "token strings do not rebuild the text"
        _TS[text] = ts
    return _TS[text]


def width_prow(key):
    t, i = key.rsplit("_", 1)
    exp, _ = qp.expected_shape(EV2[t], int(i))
    return (exp[1] if exp else None), qp.prompt_rows(EV2[t])


def fresh_row(W, prow, salt=0):
    for s in range(1000):
        row = [(s + salt + 3 * j + (j * j) % 7) % 10 for j in range(W)]
        if tuple(row) not in prow and len(set(row)) > 1:
            return row
    raise RuntimeError("no fresh row")


def make_text(key, beh):
    W, prow = width_prow(key)
    Wk = W or 5
    row = json.dumps(fresh_row(Wk, prow))
    b = beh.replace("_nousage", "")
    if b == "noprogress":
        return prose(5000)
    if b == "progress_natural":
        return prose(200) + "\n" + row + "\n" + prose(500) + "\n</think>\n\n" + ANSWER
    if b in ("progress_tocap", "onerow_tocap"):
        return prose(200) + "\n" + row + "\n" + prose(5000)
    if b == "tworows_tocap":
        r2 = fresh_row(Wk, prow, salt=5)
        assert json.dumps(r2) != row
        return prose(200) + "\n" + row + "\n" + json.dumps(r2) + "\n" + prose(5000)
    if b == "closed_long":
        return prose(100) + "\n</think>\n\n" + prose(800) + "\n" + ANSWER
    if b == "natural_early":
        return prose(150) + "\n</think>\n\n" + ANSWER
    if b == "wrongwidth":
        assert W and W >= 4
        return prose(200) + "\n" + json.dumps(fresh_row(W - 2, prow)) + "\n" + prose(5000)
    if b == "anywidth_tocap":
        return prose(200) + "\nOutput row 0: " + " ".join(map(str, fresh_row(5, prow))) + "\n" + prose(5000)
    raise KeyError(beh)


# ------------------------------------------------------------------ instrumented fake aiohttp session (in-process)
class FakeResp:
    """Stand-in for the aiohttp response context: vLLM-like /v1/completions SSE, records how it was consumed."""

    def __init__(self, sess, url, body):
        self.sess, self.url, self.body = sess, url, body
        self.raw = json.dumps(body).encode()  # aiohttp's json= serialiser is json.dumps
        self.closed = self.exited = False
        self.events = self.tokens_out = 0
        p = body["prompt"]
        self.base = max((q for q in sess.scripts if p.startswith(q)), key=len, default=None)
        self.stage2 = self.base is not None and len(p) > len(self.base)
        self.status = 200 if self.base is not None else 404
        sess.calls.append(self)

    async def text(self):
        return "unknown prompt"

    def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        self.exited = True
        return False

    @property
    def content(self):
        return self._gen()

    async def _gen(self):
        s = self.sess
        if self.stage2:
            ts = tok_strings(s.answer)
            if s.hang_stage2 > 0:
                s.hang_stage2 -= 1
                s.stage2_seen.set()
                await asyncio.sleep(3600)
        else:
            ts = tok_strings(s.scripts[self.base])
        mt = self.body["max_tokens"]
        total = min(len(ts), mt)
        fin_last = "stop" if len(ts) <= mt else "length"
        if s.server_abort_at and not self.stage2 and total > s.server_abort_at:  # vLLM's own FinishReason.ABORT
            total, fin_last = s.server_abort_at, "abort"
        cont = s.usage == "continuous" and bool(self.body["stream_options"].get("continuous_usage_stats"))
        for a in range(0, total, s.k):
            b = min(total, a + s.k)
            ev = {"id": "cmpl-0", "object": "text_completion", "model": "qwen38",
                  "choices": [{"index": 0, "text": "".join(ts[a:b]), "logprobs": None,
                               "finish_reason": fin_last if b == total else None}]}
            if cont:
                ev["usage"] = {"prompt_tokens": 50, "completion_tokens": b, "total_tokens": 50 + b}
            self.events += 1
            self.tokens_out = b
            yield b"data: " + json.dumps(ev).encode() + b"\n"
            yield b"\n"
            await asyncio.sleep(0)
        if s.usage in ("continuous", "final"):
            yield b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": total,
                                                                     "total_tokens": 50 + total}}).encode() + b"\n"
            yield b"\n"
        yield b"data: [DONE]\n"


class FakeSession:
    def __init__(self, usage="continuous", k=3):
        self.scripts, self.usage, self.k, self.answer = {}, usage, k, ANSWER
        self.calls, self.hang_stage2, self.stage2_seen = [], 0, None
        self.server_abort_at = 0  # > 0: stage-1 streams end there with finish_reason "abort" (sent by the server)

    def post(self, url, json):  # noqa: A002 (aiohttp's keyword)
        return FakeResp(self, url, json)


def count_runner():
    class CR(qp.Runner):
        async def stream(self, prompt, max_tokens, st, watch=None):
            if watch is not None:
                inner = watch

                def watch(t, _st=st, _p=prompt):
                    self.wcalls.setdefault(_p, []).append(_st["tokens"])
                    return inner(t)
            return await super().stream(prompt, max_tokens, st, watch)
    return CR


class _Captured(Exception):
    pass


class CapRunner(qp.Runner):
    async def stream(self, prompt, max_tokens, st, watch=None):
        self.captured = watch
        raise _Captured


def get_watch(tasks, key, abort_at=600, min_rows=1):
    """The exact watch closure solve() builds for key (captured at the stream() call)."""
    a = runner_args(qp, ["--abort-at", str(abort_at), "--abort-min-rows", str(min_rows)])
    run = CapRunner(a, tok, tasks, {}, None)
    run.captured = "not reached"
    asyncio.run(run.solve(key, 0))
    return run.captured, run


# ------------------------------------------------------------------ real local aiohttp SSE server
from aiohttp import web  # noqa: E402


class RealSSE:
    def __init__(self):
        self.ts, self.prompts, self.nousage, self.log = {}, {}, set(), []
        self.answer_ts = tok_strings(ANSWER)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.ready = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()
        if not self.ready.wait(30):
            raise RuntimeError("fake vLLM server did not start")

    def _serve(self):
        async def run():
            app = web.Application(client_max_size=64 * 2 ** 20)
            app.router.add_post("/v1/completions", self.handle)
            r = web.AppRunner(app, access_log=None)
            await r.setup()
            await web.TCPSite(r, "127.0.0.1", self.port).start()
            self.ready.set()
            while True:
                await asyncio.sleep(3600)
        asyncio.run(run())

    def configure(self, spec, prompts):
        self.prompts = {k: prompts[k] for k in spec}
        self.ts = {k: tok_strings(make_text(k, b)) for k, (b, v) in spec.items()}
        self.nousage = {k for k, (b, v) in spec.items() if b.endswith("_nousage")}
        self.log = []

    async def handle(self, request):
        raw = await request.read()
        body = json.loads(raw)
        p = body.get("prompt", "")
        key = next((k for k, q in self.prompts.items() if p.startswith(q)), None)
        stage2 = key is not None and len(p) > len(self.prompts[key])
        ent = {"key": key, "stage2": stage2, "raw": raw, "max_tokens": body.get("max_tokens"), "sent": 0,
               "disconnected": False, "completed": False, "tail": p[-300:]}
        self.log.append(ent)
        if key is None:
            return web.Response(status=404, text="unknown prompt")
        ts = self.answer_ts if stage2 else self.ts[key]
        so = body.get("stream_options") or {}
        cont = bool(so.get("continuous_usage_stats")) and key not in self.nousage
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        mt = body["max_tokens"]
        total = min(len(ts), mt)
        fin_last = "stop" if len(ts) <= mt else "length"
        try:
            for j, a in enumerate(range(0, total, 3)):
                b = min(total, a + 3)
                ev = {"id": "cmpl-1", "object": "text_completion", "created": 0, "model": "qwen38",
                      "choices": [{"index": 0, "text": "".join(ts[a:b]), "logprobs": None,
                                   "finish_reason": fin_last if b == total else None}]}
                if cont:
                    ev["usage"] = {"prompt_tokens": 100, "completion_tokens": b, "total_tokens": 100 + b}
                await resp.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                ent["sent"] = b
                if j % 4 == 3:
                    await asyncio.sleep(0.001)
            if so.get("include_usage"):
                await resp.write(b"data: " + json.dumps({"choices": [], "usage": {
                    "prompt_tokens": 100, "completion_tokens": total, "total_tokens": 100 + total}}).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            ent["completed"] = True
        except (ConnectionError, OSError, RuntimeError, asyncio.CancelledError) as e:
            ent["disconnected"] = True
            ent["exc"] = type(e).__name__
        return resp


_SRV = []
_PROMPTS = {}


def server():
    if not _SRV:
        _SRV.append(RealSSE())
    return _SRV[0]


def templated(key):
    if key not in _PROMPTS:
        r = qp.Runner(runner_args(qp, []), tok, EV2, {}, None)
        _PROMPTS[key] = r.prompt(key)
    return _PROMPTS[key]


def run_main(mod, spec, extra, tag):
    """The real mod.main() (--no-server) against the local SSE server, on a synthetic NVARC submission."""
    srv = server()
    td = TMP + "/main_" + tag
    shutil.rmtree(td, ignore_errors=True)
    os.makedirs(td + "/dumps")
    tids = sorted({k.rsplit("_", 1)[0] for k in spec})
    tasks = {t: EV2[t] for t in tids}
    wjson(td + "/tasks.json", tasks)
    wjson(td + "/submission.json", {t: [{"attempt_1": [[0]], "attempt_2": [[7]]} for _ in tasks[t]["test"]] for t in tids})
    for k, (b, v) in spec.items():
        if v > 0:
            with bz2.BZ2File(td + f"/dumps/{k}.pkl.bz2", "w") as f:
                pickle.dump([{"solution": [[5]]}] * v, f)
    open(td + "/server.log", "w").close()
    srv.configure(spec, {k: templated(k) for k in spec})
    argv = ["--end-time", END, "--submission", td + "/submission.json", "--tasks", td + "/tasks.json",
            "--dumps", td + "/dumps", "--model-dir", TOKDIR, "--no-server", "--url", srv.url,
            "--records", td + "/records.jsonl", "--server-log", td + "/server.log", "--min-start", "0",
            "--concurrency", "8", "--think-cap", "1500"] + list(extra)
    old = sys.argv
    sys.argv = ["qwen_phase.py"] + argv
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    recs = {}
    if os.path.exists(td + "/records.jsonl"):
        recs = {r["key"]: r for r in map(json.loads, open(td + "/records.jsonl"))}
    return {"out": buf.getvalue().replace(td, "<TD>"), "recs": recs, "sub": json.load(open(td + "/submission.json")),
            "log": list(srv.log)}


def wjson(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def att(sub, key):
    t, i = key.rsplit("_", 1)
    return sub[t][int(i)]


def final_line(out):
    L = [l for l in out.splitlines() if "final merge" in l]
    return L[-1] if L else ""


# A1-on scenario used in B (real server) and C (A1 off, same traces): key -> (behaviour, NVARC votes)
SPEC_R1 = {"28a6681f_0": ("noprogress", 1), "dbff022c_0": ("noprogress", 0), "eee78d87_0": ("progress_natural", 2),
           "3dc255db_0": ("closed_long", 0), "97d7923e_0": ("noprogress_nousage", 0),
           "e8686506_0": ("anywidth_tocap", 0), "7b5033c1_0": ("natural_early", 1), "136b0064_0": ("wrongwidth", 0)}
R1_ABORTED = {"28a6681f_0", "dbff022c_0", "97d7923e_0", "136b0064_0"}
SHARED = {}


# ================================================================== A: the A1 rule
def fdefs(path):
    return {n.name: ast.dump(n) for n in ast.parse(open(path, encoding="utf-8").read()).body
            if isinstance(n, ast.FunctionDef)}


def tm_expected_shape():
    tree = ast.parse(open(TRACE_MINING, encoding="utf-8").read())
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "shape"
                                                                         for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "expected_shape")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), TRACE_MINING, "exec"), ns)
    return ns["expected_shape"]


def safe(f, *a):
    try:
        return ("ok", f(*a))
    except Exception as e:
        return ("exc", type(e).__name__)


def sim_prow(task):
    T = lambda g: tuple(map(tuple, g))  # noqa: E731
    pg = set()
    for p in task["train"]:
        pg.add(T(p["input"]))
        pg.add(T(p["output"]))
    for p in task["test"]:
        pg.add(T(p["input"]))
    return {row for g in pg for row in g}


def sim_new_rows(text, W, prow):
    """trace_mining_exact.py's construction (original parse_row_line, text before the first </think>)."""
    te = text.find("</think>")
    out = set()
    for ln in text[:te if te >= 0 else len(text)].split("\n"):
        pr = GE.parse_row_line(ln)
        if pr and tuple(pr[2]) not in prow and len(pr[2]) >= 2 and (W is None or len(pr[2]) == W):
            out.add(tuple(pr[2]))
    return out


# grid_extract.py's patterns as simulated (before the 2026-10-24 possessive rewrite): the frozen rule's reference
ORIG_PATTERNS = {"TRAIL_JUNK": r"(\s*(\([^()]*\)|<-.*|\u2190.*|#.*|//.*|\.\.\.|[.;,])\s*)+$",
                 "LABEL_LIKE": r"^\W{0,3}(?:[A-Za-z][A-Za-z']*\s*){0,3}\d{0,2}\s*(?:\([^()]*\))?\s*[:=\-|\[\]>]*\s*$",
                 "LABEL_HEAD": r"^\W{0,3}((?:[A-Za-z][A-Za-z']*\s*){1,3})?(\d{1,2})\b"}
ORIG_RE = {k: re.compile(v) for k, v in ORIG_PATTERNS.items()}


def orig_parse_row_line():
    """qwen_phase.parse_row_line's code run against the original (backtracking) patterns."""
    g = dict(qp.__dict__)
    g.update(ORIG_RE)
    import types
    return types.FunctionType(qp.parse_row_line.__code__, g, "orig_parse_row_line")


def fuzz_lines(n, seed=7, max_atoms=10):
    """Newline-free strings from junk / label / row atoms (short enough for the original patterns to finish)."""
    import random
    rng = random.Random(seed)
    atoms = [" ", "  ", "\t", ".", "...", "..", ";", ",", "(1,2)", "(", ")", "(a)", "#x", "# c", "//c", "<-", "<- x",
             "\u2190 y", "1", "2 3", "12", "[1, 2]", "[0,0,3]", "]", "[", "x", "a", "Ab", "x'", "'", "Row 3:", "row",
             "Output row 3:", "Step 2 (left):", "-", "|", "/", "<", ">", ":", "=", "!", "_", "*", "\u2192", "->"]
    return ["".join(rng.choice(atoms) for _ in range(rng.randint(0, max_atoms))) for _ in range(n)]


EDGE_LINES = ["\u2192 [1, 2, 3]", "[0, 0] \u21d2 [4, 4]", "a \u27f6 1 2 3", "row 4: 1 2 3 \u2190 changed", "x" * 401,
              "1" * 31, "1" * 30, "Row 12: 3,3,3", "[[1, 2], [3, 4]]", "  [5, 6, 7],", "Grid:", "", "   ",
              "Step 3 (left): 1 1 2", "1 2 3 # note", "4 5 6 // c", "7 8 9 ...", "So cell (2,3) becomes 4 5 6",
              "I count 4 5", "Row1: 0 4 4 0 -> 8 7 7 8", "r2: 4,0,0,0,4 -> 8 7 7 7 8", "[1, 2, 10]", "[1,2,3]]",
              "Output: [[1, 2, 3]]", "(1, 2, 3)", "12 34 56", "row 7 = [0, 0, 0];", "Row 3 (top): [1, 1]",
              "[ 1 , 2 , 3 ]", "a b c d 1 2", "- 1 2 3", "* [4, 4, 4]", "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"]


def section_A():
    S = "A"
    # ---- A1: vendored helpers identical to the research originals
    for nm in ("INNER_LIST", "TRAIL_JUNK", "PAYLOAD_END", "LABEL_LIKE", "LABEL_HEAD"):
        a, b = getattr(qp, nm), getattr(GE, nm)
        check(S, f"A1 regex {nm} identical to grid_extract.{nm}", a.pattern == b.pattern and a.flags == b.flags)
    check(S, "A1 ARROWS identical to grid_extract.ARROWS", tuple(qp.ARROWS) == tuple(GE.ARROWS))
    f6, fg, ft = fdefs(QP6), fdefs(GRID_EXTRACT), fdefs(TRACE_MINING)
    for fn in ("_cells", "parse_row_line"):
        check(S, f"A1 {fn} has the same AST as grid_extract.{fn}", f6.get(fn) is not None and f6.get(fn) == fg.get(fn))
    check(S, "A1 expected_shape has the same AST as trace_mining.expected_shape",
          f6.get("expected_shape") is not None and f6["expected_shape"] == ft.get("expected_shape"))
    lines = [ln for r in TR for ln in r["stage1_text"].split("\n")] + EDGE_LINES
    bad = [ln for ln in lines if qp.parse_row_line(ln) != GE.parse_row_line(ln)]
    check(S, "A1 parse_row_line returns what the original returns on every G2c line and edge case", not bad,
          f"{len(lines)} lines, {len(bad)} disagree" + (f"; first {bad[0][:80]!r}" if bad else ""))
    # ---- A1b: the possessive patterns behave exactly like the simulated (backtracking) originals
    check(S, "A1b TRAIL_JUNK / LABEL_LIKE / LABEL_HEAD are the possessive rewrites (not the originals)",
          all(getattr(qp, k).pattern != v and "+" in getattr(qp, k).pattern for k, v in ORIG_PATTERNS.items()))
    opr = orig_parse_row_line()
    corpus = [ln for ln in lines if len(ln.strip()) <= 400]
    fz = fuzz_lines(200000)
    sig = lambda m: None if m is None else (m.span(), m.groups())  # noqa: E731
    t0 = time.time()
    dj = [s for s in corpus + fz if qp.TRAIL_JUNK.sub("", s.strip()) != ORIG_RE["TRAIL_JUNK"].sub("", s.strip())]
    dl = [s for s in corpus + fz if sig(qp.LABEL_LIKE.match(s.strip())) != sig(ORIG_RE["LABEL_LIKE"].match(s.strip()))]
    dh = [s for s in corpus + fz if sig(qp.LABEL_HEAD.match(s.strip())) != sig(ORIG_RE["LABEL_HEAD"].match(s.strip()))]
    dp = [s for s in corpus + fz if qp.parse_row_line(s) != opr(s)]
    check(S, "A1b same results as the original patterns on every G2c line + 200K fuzz lines (sub / match spans + groups / "
             "parse_row_line)", not (dj or dl or dh or dp),
          f"{len(corpus)} corpus + {len(fz)} fuzz; differ: TRAIL_JUNK {len(dj)}, LABEL_LIKE {len(dl)}, LABEL_HEAD {len(dh)}, "
          f"parse_row_line {len(dp)} {(dj + dl + dh + dp)[:2]}; {time.time() - t0:.1f}s")
    # ---- A1c: no catastrophic backtracking (watch() runs on the event loop, and re holds the GIL)
    ADV = {"bordered 24-dot row": "| " + ". " * 24 + "|", "bordered 30-dot row": "| " + ". " * 30 + "|",
           "200 dots then a digit": ". " * 199 + "3", "100 '...' then x": "... " * 99 + "x",
           "60 coordinates then x": ", ".join(f"({i},{i})" for i in range(60)) + " x",
           "dot-notation row": "14:" + " ." * 28 + " X . X .", "380-letter run before a row": "R" * 380 + "!x [1, 2]",
           "word chain before a row": "Row" * 120 + " [1, 2]", "whitespace runs": " " * 190 + "(a)" + " " * 190 + "x",
           "digits then x": "1 " * 199 + "x", "comma digits then x": "1," * 199 + "x"}
    tm = {}
    for nm, s in ADV.items():
        t1 = time.perf_counter()
        qp.parse_row_line(s)
        tm[nm] = 1000 * (time.perf_counter() - t1)
    check(S, "A1c parse_row_line on adversarial lines: every one under 50 ms (the original took 10 s on the 24-dot row)",
          max(tm.values()) < 50, ", ".join(f"{k} {v:.2f}" for k, v in tm.items()) + " ms")
    t1 = time.perf_counter()
    opr("| " + ". " * 14 + "|")
    t_old = 1000 * (time.perf_counter() - t1)
    t1 = time.perf_counter()
    qp.parse_row_line("| " + ". " * 14 + "|")
    t_new = 1000 * (time.perf_counter() - t1)
    check(S, "A1c (sanity) the timing test can see the bug: the original takes >20x longer on a 14-dot bordered row",
          t_old > 20 * max(t_new, 0.01), f"original {t_old:.1f} ms, possessive {t_new:.3f} ms")
    W24 = None
    worst = "\n".join(("| " + ". " * 24 + "|", "R" * 380 + "!x [1, 2]", ". " * 199 + "3")[i % 3] for i in range(300)) + "\n"
    t1 = time.perf_counter()
    new_rows_n = len(qp.new_rows(worst, W24, set()))
    t_w = time.perf_counter() - t1
    longest = max(TR, key=lambda r: len(r["stage1_text"]))
    t1 = time.perf_counter()
    qp.new_rows(longest["stage1_text"], None, set())
    t_l = time.perf_counter() - t1
    check(S, "A1c new_rows (one watch() call): 300 adversarial lines < 1 s, the longest G2c trace < 1 s",
          t_w < 1 and t_l < 1, f"adversarial {t_w * 1000:.0f} ms ({new_rows_n} rows), {longest['key']} "
          f"({len(longest['stage1_text'])} chars) {t_l * 1000:.0f} ms")
    tes = tm_expected_shape()
    n, badk = 0, []
    for name, D in (("eval2", EV2), ("training2", TRN2)):
        for t, task in D.items():
            for i in range(len(task["test"])):
                n += 1
                if safe(qp.expected_shape, task, i) != safe(tes, task, i):
                    badk.append((name, t, i))
    check(S, "A1 expected_shape agrees with trace_mining.expected_shape", not badk,
          f"{n} test outputs (eval2 + training2), {len(badk)} disagree {badk[:3]}")
    badp = [t for D in (EV2, TRN2) for t, task in D.items() if qp.prompt_rows(task) != sim_prow(task)]
    check(S, "A1 prompt_rows == the simulation's prompt-row set (train in/out + every test input)", not badp,
          f"{len(EV2) + len(TRN2)} tasks, {len(badp)} differ")

    # ---- A2: handcrafted tasks and texts
    TA = {"train": [{"input": [[0, 0, 0], [0, 1, 0], [0, 0, 0]], "output": [[1, 1, 1], [1, 0, 1], [1, 1, 1]]},
                    {"input": [[2, 0, 0], [0, 0, 0], [0, 0, 0]], "output": [[0, 2, 2], [2, 2, 2], [2, 2, 2]]}],
          "test": [{"input": [[0, 0, 0], [0, 0, 3], [0, 0, 0]]}, {"input": [[4, 4, 0], [0, 0, 0], [0, 0, 0]]}]}
    TCn = {"train": [{"input": [[0] * 3] * 3, "output": [[1, 2]]}, {"input": [[0] * 5] * 4, "output": [[3, 4]]}],
           "test": [{"input": [[0] * 6] * 6}]}
    TRt = {"train": [{"input": [[0] * 3] * 2, "output": [[0] * 6] * 4}, {"input": [[0] * 2] * 3, "output": [[0] * 4] * 6}],
           "test": [{"input": [[0] * 3] * 3}]}
    TU = {"train": [{"input": [[0] * 2] * 2, "output": [[1]]}, {"input": [[0] * 3] * 3, "output": [[1] * 5] * 2}],
          "test": [{"input": [[0] * 4] * 4}]}
    TO = {"train": [{"input": [[0] * 2] * 2, "output": [[0] * 20] * 20}, {"input": [[0] * 3] * 3, "output": [[0] * 30] * 30}],
          "test": [{"input": [[0] * 4] * 4}]}
    es = [("same-as-input", qp.expected_shape(TA, 0), ((3, 3), "same-as-input")),
          ("same-as-input, 2nd test", qp.expected_shape(TA, 1), ((3, 3), "same-as-input")),
          ("constant", qp.expected_shape(TCn, 0), ((1, 2), "constant")),
          ("ratio", qp.expected_shape(TRt, 0), ((6, 6), "ratio")),
          ("unknown", qp.expected_shape(TU, 0), (None, "unknown")),
          ("ratio beyond 30 -> unknown", qp.expected_shape(TO, 0), (None, "unknown"))]
    for nm, got, want in es:
        check(S, f"A2 expected_shape {nm}", got == want, f"{got}")
    P = qp.prompt_rows(TA)
    want_p = {(0, 0, 0), (0, 1, 0), (2, 0, 0), (1, 1, 1), (1, 0, 1), (0, 2, 2), (2, 2, 2), (0, 0, 3), (4, 4, 0)}
    check(S, "A2 prompt_rows = rows of train inputs/outputs and of BOTH test inputs", P == want_p, f"{sorted(P)}")
    cases = [("JSON row", "Try:\n[1, 2, 3]\n", 3, {(1, 2, 3)}),
             ("labelled row", "Row 1: 4 5 6\n", 3, {(4, 5, 6)}),
             ("arrow: right-hand side counts", "row2: 0,0,3 -> 7 7 7\n", 3, {(7, 7, 7)}),
             ("unicode arrow between lists", "[0, 0, 3] \u2192 [5, 5, 5]\n", 3, {(5, 5, 5)}),
             ("compact digits", "789\n", 3, {(7, 8, 9)}),
             ("label + list", "Output row 3: [2, 2, 1]\n", 3, {(2, 2, 1)}),
             ("prompt rows excluded (train in, train out, the OTHER test input)", "[0, 1, 0]\n[1, 0, 1]\n[4, 4, 0]\n", 3, set()),
             ("expected width filter", "[1, 2, 3, 4]\n[5, 6]\n", 3, set()),
             ("unknown width: any width >= 2 counts", "[1, 2, 3, 4]\n[5, 6]\n[8]\n", None, {(1, 2, 3, 4), (5, 6)}),
             ("single cells never count", "[5]\n7\n", None, set()),
             ("distinct rows: duplicates count once", "[1, 2, 3]\n[1, 2, 3]\nRow 0: 1 2 3\n", 3, {(1, 2, 3)}),
             ("rows after </think> ignored", "think\n</think>\n[9, 9, 9]\n", 3, set()),
             ("incomplete last line ignored", "think\n[9, 8, 7]", 3, set()),
             ("...and counted once its newline arrives", "think\n[9, 8, 7]\n", 3, {(9, 8, 7)}),
             ("prose with numbers ignored", "The answer has 3 rows and 3 columns.\nSo cell (2,3) becomes 4 5 6\n", 3, set()),
             ("trailing comment stripped", "[6, 5, 4]  # changed\n", 3, {(6, 5, 4)}),
             ("no newline at all", "[1, 2, 3]", 3, set())]
    for nm, text, W, want in cases:
        got = qp.new_rows(text, W, P)
        sim = sim_new_rows(text[:text.rfind("\n") + 1], W, P)
        check(S, f"A2 new_rows: {nm}", got == want and got == sim, f"got {sorted(got)}, simulation {sorted(sim)}")
    tasks = {"ta": TA, "tu": TU, "bad": {"train": [{"input": [[1]], "output": []}], "test": [{"input": [[1]]}]}}
    w, _ = get_watch(tasks, "ta_0")
    dec = [("prose only -> abort", "just prose\nmore prose\n", False), ("one new row -> keep", "x\n[1, 2, 3]\n", True),
           ("only a wrong-width row -> abort", "x\n[1, 2, 3, 4]\n", False),
           ("only prompt rows -> abort", "x\n[0, 1, 0]\n[2, 2, 2]\n", False),
           ("</think> already written -> keep", "x\n</think>\nanswer", True),
           ("row line not finished yet -> abort", "x\n[1, 2, 3]", False)]
    ok = callable(w)
    for nm, text, want in dec:
        ok &= callable(w) and w(text) is want
        check(S, f"A2 solve()'s watch: {nm}", callable(w) and w(text) is want)
    wu, _ = get_watch(tasks, "tu_0")
    check(S, "A2 solve()'s watch, unknown shape: a 5-wide row keeps, single cells abort",
          callable(wu) and wu("x\n[1, 2, 3, 4, 5]\n") is True and wu("x\n[3]\n[4]\n") is False)
    w2, _ = get_watch(tasks, "ta_0", min_rows=2)
    check(S, "A2 --abort-min-rows 2: one new row aborts, two distinct rows keep",
          callable(w2) and w2("x\n[1, 2, 3]\n[1, 2, 3]\n") is False and w2("x\n[1, 2, 3]\n[3, 2, 1]\n") is True)
    w0, r0 = get_watch(tasks, "ta_0", abort_at=0)
    check(S, "A2 --abort-at 0: solve() passes no watch", w0 is None)
    wb, rb = get_watch(tasks, "bad_0")
    check(S, "A2 a task whose shape rule raises: watch silently off, solve() still streams",
          wb is None and len(rb.records) == 1 and "_Captured" in rb.records[0].get("error", ""))

    # ---- A3: the 48 G2c traces at exact token positions
    t0 = time.time()
    watches = {r["key"]: get_watch(EV2, r["key"])[0] for r in TR}
    res, cnt_mis_run, cnt_mis_nat, dec_mis, flips, dec_text_mis, n_dec = {}, [], [], [], [], 0, 0
    for r in TR:
        k = r["key"]
        t, i = k.rsplit("_", 1)
        text, n = r["stage1_text"], r["stage1_tokens"]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, starts = enc["input_ids"], [o[0] for o in enc["offset_mapping"]]
        W, prow = width_prow(k)
        cut = lambda c: text[:starts[c]] if c < len(ids) else text  # noqa: E731 (the text of the first c tokens)
        for c0 in (6144, 24576, 32768, 40960):
            ct = cut(c0)
            running = n > c0  # the live stream reaches c0 tokens still going
            ab = running and not watches[k](ct)
            nn = len(qp.new_rows(ct, W, prow))
            res[(k, c0)] = (running, ab, nn)
            if running:
                if (not watches[k](cut(c0 + 2))) != ab:  # MTP chunks: the check may see up to 2 more tokens
                    flips.append((k, c0))
                if c0 == 32768:
                    n_dec += 1
                    dec_text_mis += tok.decode(ids[:c0]) != ct
            if c0 != 6144:
                e = EX[k][f"c{c0}"]
                sim_ab = e["kind"] != "nat" and e["newrows"] < 1
                if sim_ab != ab:
                    dec_mis.append((k, c0, ab, sim_ab))
                if nn != e["newrows"]:
                    (cnt_mis_run if running else cnt_mis_nat).append((k, c0, nn, e["newrows"]))
    n_run = sum(1 for (k, c0), v in res.items() if c0 != 6144 and v[0])
    check(S, "A3 new-row counts == the simulation's on every (trace, cutoff) pair where the trace is still running",
          not cnt_mis_run, f"{n_run} running pairs at 24K/32K/40K, {len(cnt_mis_run)} differ {cnt_mis_run[:3]}")
    info(S, f"A3 finished-trace pairs (rule not applied): {144 - n_run}, count differences {len(cnt_mis_nat)} {cnt_mis_nat[:4]}")
    check(S, "A3 abort decisions == abort_inputs_exact.json on all 48 x 3 pairs", not dec_mis, f"{dec_mis[:5]}")
    info(S, f"A3 decision flips if the check sees 2 more tokens (MTP chunking): {len(flips)} {flips[:5]}; "
            f"decode(ids[:32768]) != offset cut on {dec_text_mis}/{n_dec} traces")
    keys = [r["key"] for r in TR]
    base_s = sum(EX[k]["ok60"] for k in keys)
    base_t = sum(EX[k]["t60"] for k in keys)

    def tally(c0):
        ab = [k for k in keys if res[(k, c0)][1]]
        s = sum((EX[k][f"c{c0}"]["ok"] if k in ab else EX[k]["ok60"]) for k in keys)
        tt = sum((EX[k][f"c{c0}"]["t"] if k in ab else EX[k]["t60"]) for k in keys)
        lost = sorted(k for k in ab if EX[k]["ok60"] and not EX[k][f"c{c0}"]["ok"])
        s6 = sum(((EX[k][f"c{c0}"]["ok"] if EX[k]["votes"] == 0 else False) if k in ab else EX[k]["ok60"]) for k in keys)
        return ab, s, tt, lost, s6
    ab24, s24, _, lost24, _ = tally(24576)
    ab32, s32, t32, lost32, s6_32 = tally(32768)
    ab40, s40, _, lost40, _ = tally(40960)
    check(S, "A3 24K: fires on 23 traces, loses 80a900e0_0 and eee78d87_0 (addendum 2g)",
          len(ab24) == 23 and lost24 == ["80a900e0_0", "eee78d87_0"], f"{len(ab24)} aborts, lost {lost24}")
    check(S, "A3 32K (frozen rule): fires on 20 traces, solves 14 vs 15, loses only 80a900e0_0",
          len(ab32) == 20 and s32 == 14 and base_s == 15 and lost32 == ["80a900e0_0"],
          f"{len(ab32)} aborts, solves {s32} vs {base_s}, lost {lost32}")
    check(S, "A3 32K tokens 2.050M vs 2.617M (-21.7%)",
          round(t32 / 1e6, 3) == 2.050 and round(base_t / 1e6, 3) == 2.617 and abs(100 * (1 - t32 / base_t) - 21.7) < 0.05,
          f"{t32 / 1e6:.3f}M vs {base_t / 1e6:.3f}M = -{100 * (1 - t32 / base_t):.2f}%")
    check(S, "A3 40K: fires on 20 traces, loses only 80a900e0_0", len(ab40) == 20 and lost40 == ["80a900e0_0"],
          f"{len(ab40)} aborts, lost {lost40}")
    low = [k for k in keys if 1 <= EX[k]["votes"] <= 3]
    blank = [k for k in keys if EX[k]["votes"] == 0]
    hi = [k for k in keys if EX[k]["votes"] >= 4]
    lowab, blab = [k for k in low if k in ab32], [k for k in blank if k in ab32]
    check(S, "A3 32K low-vote tier (votes 1-3, n 21): 9 aborts, none would have solved by 60K",
          len(low) == 21 and len(lowab) == 9 and not any(EX[k]["ok60"] for k in lowab),
          f"n {len(low)}, aborts {len(lowab)}, solved-anyway {sum(EX[k]['ok60'] for k in lowab)}")
    check(S, "A3 32K NVARC-blank tier (n 22): 11 aborts, 1 would have solved (80a900e0_0)",
          len(blank) == 22 and len(blab) == 11 and [k for k in blab if EX[k]["ok60"]] == ["80a900e0_0"],
          f"n {len(blank)}, aborts {len(blab)}, solved-anyway {[k for k in blab if EX[k]['ok60']]}")
    check(S, "A3 32K votes >= 4 tier: no aborts", not [k for k in hi if k in ab32], f"n {len(hi)}")
    check(S, "A3 32K with v6's on-abort actions (votes>=1 keep NVARC, blank = commit at the abort point): 14 solves",
          s6_32 == 14, f"{s6_32}")
    ab6 = [k for k in keys if res[(k, 6144)][1]]
    nat_early = [r["key"] for r in TR if r["mode"] == "natural" and r["correct"] and r["stage1_tokens"] <= 17681]
    info(S, f"A3 commit-mode setting --abort-at 6144 on G2c: {sum(1 for k in keys if res[(k, 6144)][0])}/48 still "
            f"running at 6144, {len(ab6)} aborted; natural solves within the ~17.7K commit cap: {nat_early}, of which "
            f"aborted at 6144: {[k for k in nat_early if k in ab6]}")
    try:  # the v5 commit's 24 routed outputs (all NVARC-blank), as far as G2c has their traces
        v5c = [json.loads(l)["key"] for l in open(W23 + "/v4b_v5_commit/qwen_records.jsonl")]
        both = [k for k in v5c if (k, 6144) in res]
        info(S, f"A3 v5-commit outputs with a G2c trace: {len(both)}/{len(v5c)}; at --abort-at 6144 they would be "
                f"{ {k: ('aborted' if res[(k, 6144)][1] else 'kept') for k in both} }")
    except Exception as e:
        info(S, f"A3 v5 commit records not read: {e!r}")
    info(S, f"A3 took {time.time() - t0:.1f}s")


# ================================================================== B: stream() + watch, solve(), real server
async def stream_once(text, usage, abort_at=600, max_tokens=1500, k=3, verdict=False, raises=False, use_watch=True):
    sess = FakeSession(usage=usage, k=k)
    sess.scripts = {"PROMPT>": text}
    run = qp.Runner(runner_args(qp, ["--abort-at", str(abort_at)]), tok, {}, {}, sess)
    st = {"text": "", "tokens": 0}
    calls = []

    def w(t):
        calls.append({"tokens": st["tokens"], "sent": sess.calls[-1].tokens_out, "same_text": t == st["text"]})
        if raises:
            raise ValueError("boom")
        return verdict
    fin = await run.stream("PROMPT>", max_tokens, st, w if use_watch else None)
    return fin, st, calls, sess.calls[-1]


async def solve_scen(spec, extra, usage="continuous", k=3, hang_stage2=0, cancel_after_stage2=False):
    tids = {key.rsplit("_", 1)[0] for key in spec}
    tasks = {t: EV2[t] for t in tids}
    votes = {key: v for key, (b, v) in spec.items()}
    sess = FakeSession(usage=usage, k=k)
    sess.hang_stage2 = hang_stage2
    sess.stage2_seen = asyncio.Event()
    run = count_runner()(runner_args(qp, ["--think-cap", "1500"] + list(extra)), tok, tasks, votes, sess)
    run.wcalls = {}
    P = {key: run.prompt(key) for key in spec}
    sess.scripts = {P[key]: make_text(key, b) for key, (b, v) in spec.items()}
    if cancel_after_stage2:
        (key,) = spec
        task = asyncio.create_task(run.solve(key, 0))
        await asyncio.wait_for(sess.stage2_seen.wait(), 60)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        snap = {"inflight": key in run.inflight, "records": len(run.records), "n_abort": run.n_abort,
                "mode": run.inflight.get(key, (None, None, {}))[2].get("mode")}
        await run.sweep()
        return run, sess, P, snap
    await asyncio.gather(*(run.solve(key, 0) for key in spec))
    return run, sess, P, None


def calls_of(sess, P, key, stage2):
    return [c for c in sess.calls if c.base == P[key] and c.stage2 == stage2]


def section_B():
    S = "B"
    NP = prose(5000)
    ts = tok_strings(NP)
    cpt = len(NP) / len(ts)
    # ---- stream()-level
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous"))
    check(S, "B1 per-chunk usage, no progress: stream() returns A1_ABORT ('a1_abort', not vLLM's 'abort')",
          fin == qp.A1_ABORT == "a1_abort", f"{fin}")
    check(S, "B1 watch asked exactly once, at the first chunk with >= --abort-at tokens (600 of 3-token chunks)",
          len(calls) == 1 and calls[0]["tokens"] == 600 and calls[0]["sent"] == 600 and calls[0]["same_text"], f"{calls}")
    check(S, "B1 HTTP context closed: response.close() called, async-with exited, nothing read past the abort chunk",
          r.closed and r.exited and r.tokens_out == 600 and r.events == 200, f"closed {r.closed} exited {r.exited} "
          f"read {r.tokens_out} tokens / {r.events} events")
    check(S, "B1 st holds exactly the first 600 tokens", st["tokens"] == 600 and st["text"] == "".join(ts[:600]))
    check(S, "B1 the request asks for continuous usage stats",
          r.body["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}, f"{r.body['stream_options']}")
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous", k=7))
    check(S, "B1b 7-token chunks: checked once at 602 (first chunk >= 600)", fin == qp.A1_ABORT and len(calls) == 1
          and calls[0]["tokens"] == 602 and r.tokens_out == 602, f"{calls}")
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous", verdict=True))
    check(S, "B2 progress: watch asked once at 600, stream runs to the cap untouched", fin == "length" and len(calls) == 1
          and calls[0]["tokens"] == 600 and r.tokens_out == 1500 and not r.closed and r.exited and st["tokens"] == 1500,
          f"fin {fin}, calls {calls}, read {r.tokens_out}")
    for usage in ("none", "final"):
        fin, st, calls, r = asyncio.run(stream_once(NP, usage))
        over = calls[0]["sent"] - 600 if calls else None
        bound = math.ceil(1024 / cpt) + 2 * 3
        check(S, f"B3 usage={usage} (server ignores continuous_usage_stats): local tokenizer count aborts once",
              fin == qp.A1_ABORT and len(calls) == 1 and calls[0]["tokens"] >= 600 and r.closed
              and st["tokens"] == ntok(st["text"]),
              f"fin {fin}, local count {calls[0]['tokens'] if calls else None}, true tokens at the check {calls[0]['sent'] if calls else None}")
        check(S, f"B3 usage={usage}: never early, late by at most one recount step", over is not None and 0 <= over <= bound,
              f"overshoot {over} tokens (bound {bound} = 1024 chars at {cpt:.2f} chars/token + 2 chunks)")
    dense = "0,1,2,3,4,5,6,7,8,9,\n" * 200
    fin, st, calls, r = asyncio.run(stream_once(dense, "none"))
    check(S, "B3b no usage, 1-char tokens (digit dump): the fallback still never fires before 600 real tokens",
          fin == qp.A1_ABORT and len(calls) == 1 and calls[0]["sent"] >= 600,
          f"fired at {calls[0]['sent'] if calls else None} real tokens ({len(dense) / ntok(dense):.2f} chars/token)")
    short = prose(200) + "\n</think>\n\n" + ANSWER
    fin, st, calls, r = asyncio.run(stream_once(short, "continuous"))
    check(S, "B4 a trace that finishes before --abort-at is never checked", fin == "stop" and not calls, f"{fin} {calls}")
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous", max_tokens=600))
    check(S, "B5 cap == --abort-at: the last chunk carries finish_reason, no check", fin == "length" and not calls)
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous", raises=True))
    check(S, "B6 a watch that raises counts as progress (trace kept)", fin == "length" and len(calls) == 1
          and not r.closed and r.tokens_out == 1500)
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous", abort_at=2000))
    check(S, "B7 --abort-at above the cap: never checked", fin == "length" and not calls)
    fin, st, calls, r = asyncio.run(stream_once(NP, "continuous", use_watch=False))
    sess5 = FakeSession()
    sess5.scripts = {"PROMPT>": NP}
    run5 = v5.Runner(runner_args(v5, []), tok, {}, {}, sess5)
    asyncio.run(run5.stream("PROMPT>", 1500, {"text": "", "tokens": 0}))
    check(S, "B8 no watch: stream_options is exactly v5's {'include_usage': True}",
          r.body["stream_options"] == {"include_usage": True})
    check(S, "B8 no watch: the request body bytes equal v5 stream()'s", r.raw == sess5.calls[-1].raw)
    b = r.body
    check(S, "B8 sampling unchanged: T 0.6, top_p 0.95, top_k 20, model qwen38, skip_special_tokens False, stream",
          (b["temperature"], b["top_p"], b["top_k"], b["model"], b["skip_special_tokens"], b["stream"])
          == (0.6, 0.95, 20, "qwen38", False, True))

    # ---- solve()-level (instrumented fake session)
    SP1 = {k: SPEC_R1[k] for k in ("28a6681f_0", "dbff022c_0", "eee78d87_0", "3dc255db_0", "136b0064_0", "e8686506_0",
                                   "7b5033c1_0")}
    run, sess, P, _ = asyncio.run(solve_scen(SP1, ["--abort-at", "600"]))
    R = {x["key"]: x for x in run.records}
    check(S, "B9 solve(): 7 records, no error fields, nothing left in flight, n_abort 3",
          len(R) == 7 and not any("error" in x for x in R.values()) and not run.inflight and run.n_abort == 3,
          f"records {len(R)}, errors {[x.get('error') for x in R.values() if 'error' in x]}, n_abort {run.n_abort}")
    k = "28a6681f_0"
    s1, s2 = calls_of(sess, P, k, False), calls_of(sess, P, k, True)
    check(S, "B9 votes 1, no progress: mode 'aborted', finish 'a1_abort', stage1 600, parsed False, checked once",
          R[k].get("mode") == "aborted" and R[k].get("finish") == qp.A1_ABORT and R[k].get("stage1") == 600
          and R[k].get("parsed") is False and run.wcalls.get(P[k]) == [600], f"{ {f: R[k].get(f) for f in ('mode', 'finish', 'stage1', 'parsed')} }")
    check(S, "B9 votes 1: stream closed, no stage-2 request, no Qwen answer (NVARC kept)",
          len(s1) == 1 and s1[0].closed and not s2 and k not in run.answers and "stage2" not in R[k])
    k = "dbff022c_0"
    s1, s2 = calls_of(sess, P, k, False), calls_of(sess, P, k, True)
    aborted_text = "".join(tok_strings(make_text(k, "noprogress"))[:600])
    check(S, "B9 votes 0, no progress: aborted, then ONE forced commit with --sweep-answer-cap 3072",
          R[k].get("mode") == "aborted" and s1 and s1[0].closed and len(s2) == 1 and s2[0].body["max_tokens"] == 3072,
          f"stage-2 max_tokens {[c.body['max_tokens'] for c in s2]}")
    check(S, "B9 votes 0: stage-2 prompt = prompt + the 600-token partial trace + FORCE_COMMIT",
          s2 and s2[0].body["prompt"] == P[k] + aborted_text + qp.FORCE_COMMIT)
    check(S, "B9 votes 0: answer parsed and kept, mode recorded 'aborted' for the merge",
          R[k].get("parsed") is True and run.answers.get(k) == ANSWER_G and run.modes.get(k) == "aborted"
          and R[k].get("stage2") == len(tok_strings(ANSWER)))
    k = "136b0064_0"
    check(S, "B9 ratio-shape task writing only rows of the wrong width: aborted + cheap commit",
          R[k].get("mode") == "aborted" and [c.body["max_tokens"] for c in calls_of(sess, P, k, True)] == [3072])
    k = "eee78d87_0"
    check(S, "B9 progress trace: checked once at 600, kept, natural finish, no stage 2",
          R[k].get("mode") == "natural" and run.wcalls.get(P[k]) == [600] and not calls_of(sess, P, k, True))
    k = "3dc255db_0"
    s1 = calls_of(sess, P, k, False)
    check(S, "B9 trace that closed </think> before the check: kept, read to the end",
          R[k].get("mode") == "natural" and run.wcalls.get(P[k]) == [600] and s1 and not s1[0].closed
          and s1[0].tokens_out == len(tok_strings(make_text(k, "closed_long"))))
    k = "e8686506_0"
    s2 = calls_of(sess, P, k, True)
    check(S, "B9 unknown-shape task with a 5-wide row: kept to the cap, normal forced commit (answer cap 6144)",
          R[k].get("mode") == "forced" and R[k].get("stage1") == 1500 and [c.body["max_tokens"] for c in s2] == [6144])
    k = "7b5033c1_0"
    check(S, "B9 natural finish before 600: never checked", R[k].get("mode") == "natural" and P[k] not in run.wcalls)
    td = TMP + "/b9"
    os.makedirs(td, exist_ok=True)
    subp = td + "/submission.json"
    wjson(subp, {t: [{"attempt_1": [[0]], "attempt_2": [[7]]}] for t in {x.rsplit("_", 1)[0] for x in SP1}})
    qp.merge(subp, run.answers, run.votes, run.modes)
    sub = json.load(open(subp))
    want = {"28a6681f_0": ([[0]], [[7]]), "dbff022c_0": (ANSWER_G, [[7]]), "eee78d87_0": ([[0]], ANSWER_G),
            "3dc255db_0": (ANSWER_G, [[7]]), "136b0064_0": (ANSWER_G, [[7]]), "e8686506_0": (ANSWER_G, [[7]]),
            "7b5033c1_0": ([[0]], ANSWER_G)}
    got = {x: (att(sub, x)["attempt_1"], att(sub, x)["attempt_2"]) for x in want}
    check(S, "B9 merged: votes>=1 abort leaves NVARC's attempts, blank aborts fill attempt_1", got == want,
          f"{ {x: g for x, g in got.items() if g != want[x]} }")
    run, sess, P, _ = asyncio.run(solve_scen({"dbff022c_0": ("noprogress", 0), "136b0064_0": ("wrongwidth", 0)},
                                             ["--abort-at", "600", "--no-abort-commit-blank"]))
    R = {x["key"]: x for x in run.records}
    check(S, "B10 --no-abort-commit-blank: blank aborts make no stage-2 request and give no answer",
          all(R[x].get("mode") == "aborted" and R[x].get("parsed") is False for x in R) and len(R) == 2
          and not any(c.stage2 for c in sess.calls) and not run.answers and run.n_abort == 2)
    run, sess, P, _ = asyncio.run(solve_scen({"28a6681f_0": ("onerow_tocap", 0), "dbff022c_0": ("tworows_tocap", 0)},
                                             ["--abort-at", "600", "--abort-min-rows", "2"]))
    R = {x["key"]: x for x in run.records}
    check(S, "B11 --abort-min-rows 2: one new row -> aborted, two distinct rows -> kept (forced at the cap)",
          R["28a6681f_0"].get("mode") == "aborted" and R["dbff022c_0"].get("mode") == "forced", f"{[(x, R[x].get('mode')) for x in R]}")
    run, sess, P, _ = asyncio.run(solve_scen({"28a6681f_0": ("onerow_tocap", 0), "dbff022c_0": ("tworows_tocap", 0)},
                                             ["--abort-at", "600"]))
    check(S, "B11b default --abort-min-rows 1: both kept", all(x.get("mode") == "forced" for x in run.records)
          and run.n_abort == 0)
    run, sess, P, _ = asyncio.run(solve_scen({"dbff022c_0": ("noprogress", 0), "eee78d87_0": ("progress_natural", 2)},
                                             ["--abort-at", "600"], usage="none"))
    R = {x["key"]: x for x in run.records}
    check(S, "B12 server without per-chunk usage: no-progress trace aborted on the local count, progress trace kept",
          R["dbff022c_0"].get("mode") == "aborted" and 600 <= R["dbff022c_0"].get("stage1", 0) < 1500
          and R["eee78d87_0"].get("mode") == "natural" and len(run.wcalls.get(P["eee78d87_0"], [])) == 1,
          f"aborted at local count {R['dbff022c_0'].get('stage1')}")
    run, sess, P, snap = asyncio.run(solve_scen({"dbff022c_0": ("noprogress", 0)}, ["--abort-at", "600"],
                                                hang_stage2=1, cancel_after_stage2=True))
    R = {x["key"]: x for x in run.records}
    s2 = calls_of(sess, P, "dbff022c_0", True)
    check(S, "B13 deadline cancel during a blank abort's forced commit: the output stays in flight (mode 'aborted')",
          snap["inflight"] and snap["records"] == 0 and snap["n_abort"] == 1 and snap["mode"] == "aborted", f"{snap}")
    check(S, "B13 ...and sweep() commits it from the partial trace (mode 'swept', answer kept, n_abort still 1)",
          R.get("dbff022c_0", {}).get("mode") == "swept" and run.answers.get("dbff022c_0") == ANSWER_G
          and len(s2) == 2 and s2[1].body["max_tokens"] == 3072 and run.n_abort == 1
          and s2[1].body["prompt"] == s2[0].body["prompt"],  # sweep() leaves inflight as is (v5 too): not checked
          f"mode {R.get('dbff022c_0', {}).get('mode')}, answer {run.answers.get('dbff022c_0')}, stage-2 requests "
          f"{[c.body['max_tokens'] for c in s2]}, n_abort {run.n_abort}, records {len(run.records)}")

    # ---- the real main() against a real local aiohttp SSE server
    r1 = run_main(qp, SPEC_R1, ["--abort-at", "600"], "b_r1")
    SHARED["r1"] = r1
    R, L, sub = r1["recs"], r1["log"], r1["sub"]
    st1 = lambda k: [e for e in L if e["key"] == k and not e["stage2"]]  # noqa: E731
    st2 = lambda k: [e for e in L if e["key"] == k and e["stage2"]]  # noqa: E731
    check(S, "B14 main(): 8 records, no error fields", len(R) == 8 and not any("error" in x for x in R.values()),
          f"{len(R)} records {[x.get('error') for x in R.values() if 'error' in x]}")
    check(S, "B14 main(): stage-1 bodies ask for continuous usage, stage-2 bodies do not",
          all(json.loads(e["raw"])["stream_options"] == {"include_usage": True, "continuous_usage_stats": True}
              for e in L if not e["stage2"])
          and all(json.loads(e["raw"])["stream_options"] == {"include_usage": True} for e in L if e["stage2"]))
    ab = {k for k, x in R.items() if x.get("mode") == "aborted"}
    check(S, "B14 main(): exactly the 4 no-progress outputs are aborted", ab == R1_ABORTED, f"{sorted(ab)}")
    dis = {k: (st1(k)[0]["disconnected"], st1(k)[0]["completed"], st1(k)[0]["sent"]) for k in R1_ABORTED if st1(k)}
    check(S, "B14 main(): the server sees each aborted request disconnect long before the 1500-token cap",
          len(dis) == 4 and all(d and not c and 600 <= s < 1500 for d, c, s in dis.values()), f"{dis}")
    check(S, "B14 main(): votes-1 abort -> no stage 2, NVARC's attempts untouched",
          not st2("28a6681f_0") and att(sub, "28a6681f_0") == {"attempt_1": [[0]], "attempt_2": [[7]]})
    blanks = ("dbff022c_0", "97d7923e_0", "136b0064_0")
    check(S, "B14 main(): blank aborts -> one forced commit each with max_tokens 3072, answer in attempt_1",
          all([e["max_tokens"] for e in st2(k)] == [3072] and st2(k)[0]["tail"].endswith(qp.FORCE_COMMIT)
              and att(sub, k)["attempt_1"] == ANSWER_G for k in blanks),
          f"{ {k: [e['max_tokens'] for e in st2(k)] for k in blanks} }")
    check(S, "B14 main(): server ignoring continuous usage -> local count abort (97d7923e_0)",
          R["97d7923e_0"].get("mode") == "aborted" and 600 <= R["97d7923e_0"].get("stage1", 0) < 1500,
          f"stage1 {R['97d7923e_0'].get('stage1')}")
    kept = [k for k in SPEC_R1 if k not in R1_ABORTED]
    check(S, "B14 main(): every kept trace was streamed to its end",
          all(st1(k) and st1(k)[0]["completed"] for k in kept))
    check(S, "B14 main(): final log line reports 'aborted 4'", "aborted 4;" in final_line(r1["out"]), final_line(r1["out"]))

    # ---- B15: a finish_reason "abort" sent by vLLM itself is not A1's abort (v5 handling, A1 on or off)
    async def srv_abort(mod, key, beh, votes, extra, at):
        t = key.rsplit("_", 1)[0]
        sess = FakeSession()
        sess.server_abort_at = at
        run = mod.Runner(runner_args(mod, ["--think-cap", "1500"] + extra), tok, {t: EV2[t]}, {key: votes}, sess)
        P = run.prompt(key)
        sess.scripts = {P: make_text(key, beh)}
        await run.solve(key, 0)
        return run, sess
    clean = lambda r: {f: v for f, v in r.records[0].items() if f not in ("t0", "seconds")}  # noqa: E731
    for key, beh, votes, extra, at in (("dbff022c_0", "noprogress", 0, [], 300),
                                       ("dbff022c_0", "noprogress", 0, ["--abort-at", "600"], 300),
                                       ("28a6681f_0", "noprogress", 1, ["--abort-at", "600"], 300),
                                       ("eee78d87_0", "progress_tocap", 2, ["--abort-at", "300"], 900)):
        r6, s6 = asyncio.run(srv_abort(qp, key, beh, votes, extra, at))
        r5, s5 = asyncio.run(srv_abort(v5, key, beh, votes, [], at))
        check(S, f"B15 server-sent finish_reason 'abort' ({key}, votes {votes}, {' '.join(extra) or 'A1 off'}, at {at}): "
                 f"handled as in v5 (mode natural, n_abort 0, no stage 2, same record and answers)",
              clean(r6) == clean(r5) and clean(r6).get("mode") == "natural" and clean(r6).get("finish") == "abort"
              and r6.n_abort == 0 and not any(c.stage2 for c in s6.calls) and r6.answers == r5.answers,
              f"v6 {clean(r6)}; v5 {clean(r5)}; n_abort {r6.n_abort}")
    old = qp.A1_ABORT
    qp.A1_ABORT = "abort"  # the pre-review sentinel: B15 must be able to see the collision
    try:
        rb, sb = asyncio.run(srv_abort(qp, "dbff022c_0", "noprogress", 0, [], 300))
    finally:
        qp.A1_ABORT = old
    check(S, "B15 (sanity) with the old sentinel 'abort' the same stream WAS taken for an A1 abort, even with A1 off",
          clean(rb).get("mode") == "aborted" and rb.n_abort == 1 and any(c.stage2 for c in sb.calls), f"{clean(rb)}")


# ================================================================== C: A1 off == v5
def norm_log(out):
    L = []
    for l in out.splitlines():
        l = re.sub(r"^\d\d:\d\d:\d\d \[qwen \+[\d.]+m\] ", "", l)
        l = re.sub(r"\d+ min left", "N min left", l)
        l = re.sub(r"in [\d.]+ min = \d+ tok/s", "in T", l)
        L.append(l.replace(", aborted 0;", ";"))
    return L


def strip_recs(R):
    return {k: {f: v for f, v in x.items() if f != "seconds"} for k, x in R.items()}


def section_C():
    S = "C"
    v5r = run_main(v5, SPEC_R1, [], "c_v5")
    runs = [("default", run_main(qp, SPEC_R1, [], "c_v6")), ("--abort-at 0", run_main(qp, SPEC_R1, ["--abort-at", "0"], "c_v6z"))]
    bodies = lambda r: sorted((e["key"], e["stage2"], e["raw"]) for e in r["log"])  # noqa: E731
    for lab, r in runs:
        check(S, f"C1 [{lab}] no request asks for continuous usage",
              all(json.loads(e["raw"])["stream_options"] == {"include_usage": True} for e in r["log"]))
        check(S, f"C2 [{lab}] request bodies byte-identical to v5's", bodies(r) == bodies(v5r),
              f"{len(r['log'])} vs {len(v5r['log'])} requests")
        check(S, f"C3 [{lab}] records identical to v5's (except seconds)", strip_recs(r["recs"]) == strip_recs(v5r["recs"]))
        check(S, f"C4 [{lab}] submission identical to v5's", r["sub"] == v5r["sub"])
        check(S, f"C5 [{lab}] stdout identical to v5's apart from timestamps/timing and ', aborted 0'",
              norm_log(r["out"]) == norm_log(v5r["out"]),
              "; ".join(f"{a!r} != {b!r}" for a, b in zip(norm_log(r["out"]), norm_log(v5r["out"])) if a != b)[:400])
        check(S, f"C6 [{lab}] no aborted record, final line 'aborted 0'",
              not any(x.get("mode") == "aborted" for x in r["recs"].values()) and "aborted 0;" in final_line(r["out"]))
    R = runs[0][1]["recs"]
    check(S, "C7 A1 off: no-progress traces run to the 1500 cap and are force-committed as in v5",
          all(R[k].get("mode") == "forced" and R[k].get("stage1") == 1500 for k in R1_ABORTED),
          f"{[(k, R[k].get('mode'), R[k].get('stage1')) for k in R1_ABORTED]}")
    r1 = SHARED.get("r1") or run_main(qp, SPEC_R1, ["--abort-at", "600"], "c_r1")
    kept = [k for k in SPEC_R1 if k not in R1_ABORTED]
    def s1body(r, k):
        b = [json.loads(e["raw"]) for e in r["log"] if e["key"] == k and not e["stage2"]][0]
        b.pop("stream_options")
        return b
    check(S, "C8 A1 on vs off, traces that are not aborted: same stage-1 request apart from stream_options",
          all(s1body(r1, k) == s1body(runs[0][1], k) for k in kept))
    check(S, "C8 A1 on vs off, traces that are not aborted: same records (except seconds) and same attempts",
          all(strip_recs(r1["recs"])[k] == strip_recs(R)[k] and att(r1["sub"], k) == att(runs[0][1]["sub"], k) for k in kept))


# ================================================================== D: A3 merge
def section_D():
    S = "D"
    A_, N1, N2, Z = ANSWER_G, [[1]], [[2]], [[0]]
    cases = [("v0nat_0", 0, "natural", A_, A_, Z), ("v0ab_0", 0, "aborted", A_, A_, Z), ("v0forced_0", 0, "forced", A_, A_, Z),
             ("v0swept_0", 0, "swept", A_, A_, Z), ("v1forced_0", 1, "forced", A_, N1, A_),
             ("v2cont_0", 2, "continued", A_, N1, A_), ("v2swept_0", 2, "swept", A_, N1, A_), ("v2nat_0", 2, "natural", A_, N1, A_),
             ("v3forced_0", 3, "forced", A_, N1, N2), ("v3nat_0", 3, "natural", A_, N1, A_),
             ("v3cont_0", 3, "continued", A_, N1, N2), ("v3swept_0", 3, "swept", A_, N1, N2), ("v3ab_0", 3, "aborted", A_, N1, N2),
             ("v3nomode_0", 3, None, A_, N1, N2), ("v4nat_0", 4, "natural", A_, N1, A_), ("v4forced_0", 4, "forced", A_, N1, N2),
             ("v9forced_0", 9, "forced", A_, N1, N2), ("v3natsame_0", 3, "natural", N1, N1, N2), ("v1same_0", 1, "forced", N1, N1, N2),
             ("v2a2same_0", 2, "natural", N2, N1, N2), ("tm_0", 3, "forced", A_, N1, N2), ("tm_1", 1, "forced", A_, N1, A_),
             ("v1bad_0", 1, "natural", [[10]], N1, N2)]
    td = TMP + "/merge"
    os.makedirs(td, exist_ok=True)

    def fresh():
        sub = {}
        for k, v, m, g, a1, a2 in cases:
            t, i = k.rsplit("_", 1)
            sub.setdefault(t, [])
            while len(sub[t]) <= int(i):
                sub[t].append(None)
            sub[t][int(i)] = {"attempt_1": Z, "attempt_2": Z} if v == 0 else {"attempt_1": N1, "attempt_2": N2}
        p = td + "/submission.json"
        wjson(p, sub)
        return p
    answers = {k: g for k, v, m, g, a1, a2 in cases}
    answers.update({"nosuch_0": A_, "v1forced_5": A_})  # not in the submission / index out of range: skipped
    votes = {k: v for k, v, m, g, a1, a2 in cases}
    votes["v1forced_5"] = 1
    modes = {k: m for k, v, m, g, a1, a2 in cases if m is not None}
    p = fresh()
    ch = qp.merge(p, answers, votes, modes)
    sub = json.load(open(p))
    bad = [(k, att(sub, k)) for k, v, m, g, a1, a2 in cases if att(sub, k) != {"attempt_1": a1, "attempt_2": a2}]
    check(S, "D1 v6 merge with modes: every attempt as specified", not bad, f"{bad[:4]}")
    check(S, "D1 changed count 11 and no .qtmp left", ch == 11 and not os.path.exists(p + ".qtmp"), f"changed {ch}")
    g = lambda k: att(sub, k)  # noqa: E731
    check(S, "D2 votes 3 + forced (also continued / swept / aborted / no mode): attempt_2 kept",
          all(g(k)["attempt_2"] == N2 for k in ("v3forced_0", "v3cont_0", "v3swept_0", "v3ab_0", "v3nomode_0", "tm_0")))
    check(S, "D2 votes 3 + natural: attempt_2 replaced; votes 4 natural replaced, votes 4/9 forced kept",
          g("v3nat_0")["attempt_2"] == A_ and g("v4nat_0")["attempt_2"] == A_ and g("v4forced_0")["attempt_2"] == N2
          and g("v9forced_0")["attempt_2"] == N2)
    check(S, "D2 votes 0: Qwen's grid goes to attempt_1 whatever the mode",
          all(g(k) == {"attempt_1": A_, "attempt_2": Z} for k in ("v0nat_0", "v0ab_0", "v0forced_0", "v0swept_0")))
    p5 = fresh()
    ch5 = v5.merge(p5, answers, votes)
    sub5 = json.load(open(p5))
    low = [k for k, v, m, gg, a1, a2 in cases if v < 3]
    check(S, "D3 votes 0-2: identical to v5's merge", all(att(sub5, k) == att(sub, k) for k in low))
    check(S, "D3 v5 by contrast replaces every 3+-vote attempt_2 (the A3 difference is only there)",
          all(att(sub5, k)["attempt_2"] == A_ for k in ("v3forced_0", "v3cont_0", "v3swept_0", "v3ab_0", "v3nomode_0",
                                                         "v4forced_0", "v9forced_0", "tm_0")) and ch5 == 19, f"v5 changed {ch5}")
    p0 = fresh()
    ch0 = qp.merge(p0, answers, votes)
    sub0 = json.load(open(p0))
    check(S, "D4 merge() without modes: all 3+-vote attempt_2 kept, the rest as v5",
          all(att(sub0, k)["attempt_2"] == N2 for k, v, *_ in cases if v >= 3)
          and all(att(sub0, k) == att(sub5, k) for k in low) and ch0 == 9, f"changed {ch0}")
    run = qp.Runner(runner_args(qp, []), tok, {}, {}, None)
    for k, m, text in (("a_0", "natural", "x</think>\n\n[[1, 2]]"), ("b_0", "forced", "x" + qp.FORCE_COMMIT + "[[4]]"),
                       ("c_0", "continued", "x</think>[[5]]"), ("d_0", "swept", "no grid"), ("e_0", "aborted", "x</think>[[6]]")):
        run.finish(k, text, {"key": k, "mode": m, "t0": time.time()})
    check(S, "D5 finish() records the mode of every finished output (parsed or not)",
          run.modes == {"a_0": "natural", "b_0": "forced", "c_0": "continued", "d_0": "swept", "e_0": "aborted"}
          and set(run.answers) == {"a_0", "b_0", "c_0", "e_0"}, f"{run.modes}")
    # end to end through main() (A1 off, --route-votes 5 so that 3- and 4-vote outputs reach Qwen)
    spec = {"28a6681f_0": ("progress_tocap", 3), "dbff022c_0": ("progress_natural", 3), "eee78d87_0": ("progress_natural", 4),
            "3dc255db_0": ("progress_tocap", 4), "7b5033c1_0": ("progress_tocap", 2), "e8686506_0": ("anywidth_tocap", 0)}
    r6 = run_main(qp, spec, ["--route-votes", "5"], "d_v6")
    r5 = run_main(v5, spec, ["--route-votes", "5"], "d_v5")
    want = {"28a6681f_0": [[7]], "dbff022c_0": A_, "eee78d87_0": A_, "3dc255db_0": [[7]], "7b5033c1_0": A_}
    modes6 = {k: x.get("mode") for k, x in r6["recs"].items()}
    check(S, "D6 main() end to end: 3/4-vote forced -> attempt_2 kept; 3/4-vote natural and 2-vote forced -> replaced; "
             "blank -> attempt_1", all(att(r6["sub"], k)["attempt_2"] == w for k, w in want.items())
          and att(r6["sub"], "e8686506_0")["attempt_1"] == A_ and len(r6["recs"]) == 6, f"modes {modes6}")
    check(S, "D6 same run on v5 replaces both forced 3/4-vote attempt_2 (only difference)",
          att(r5["sub"], "28a6681f_0")["attempt_2"] == A_ and att(r5["sub"], "3dc255db_0")["attempt_2"] == A_
          and all(att(r5["sub"], k) == att(r6["sub"], k) for k in spec if k not in ("28a6681f_0", "3dc255db_0")))


# ================================================================== E: v5 regression
def section_E():
    S = "E"
    if E_THREAD:
        E_THREAD.join(1500)
    if "error" in E_OUT or "v6" not in E_OUT or "v5" not in E_OUT:
        check(S, "E0 v5_offline_check.py ran", False, E_OUT.get("error", "timeout")[-800:])
        return
    check(S, "E0 the v5-snapshot copy of the check points at v5_snapshot/qwen_phase.py", E_OUT["replace_count"] == 1)
    rc6, out6, err6, s6 = E_OUT["v6"]
    rc5, out5, err5, s5 = E_OUT["v5"]
    print(textwrap.indent(out6.rstrip(), "    v6| "))
    check(S, "E1 v5_offline_check.py on v6 exits 0", rc6 == 0, err6[-300:])
    m = re.search(r"\[2\] v5: (\d+)/(\d+) outputs get the full 61440 cap; worst stage-2 room = (-?\d+) tokens", out6)
    check(S, "E2 161/167 outputs get the full 61440 cap; worst stage-2 room >= 6144",
          m and m.group(1) == "161" and m.group(2) == "167" and int(m.group(3)) >= 6144, m.group(0) if m else out6[-300:])
    acc = re.findall(r"\[3\] commit\(.*accepted=(\w+), answer tokens (\d+)", out6)
    check(S, "E3 the real commit() path: all 4 stage-2 requests accepted by the length-checking fake server",
          len(acc) == 4 and all(a == "True" and int(n) > 0 for a, n in acc), f"{acc}")
    check(S, "E4 an over-length request raises HTTP 400 (v5 fix kept)",
          "raises HTTP 400 instead of returning '': True" in out6)
    m4 = re.search(r"\[4\] .* min (-?\d+), max (-?\d+)", out6)
    check(S, "E5 re-tokenization drift on the 48 G2c traces within [-2, 0]",
          m4 and int(m4.group(1)) >= -2 and int(m4.group(2)) <= 0, m4.group(0) if m4 else "")
    check(S, "E6 output identical to the same check run against the v5 snapshot", rc5 == 0 and out6 == out5,
          "; ".join(f"{a} != {b}" for a, b in zip(out6.splitlines(), out5.splitlines()) if a != b)[:400])
    info(S, f"v6 run {s6:.0f}s, v5 run {s5:.0f}s")


# ================================================================== F: storage insurance (cells 1 and 10)
class _PathProxy:
    def __init__(self, bad):
        self._bad = bad

    def getsize(self, p):
        if p.replace("\\", "/").endswith(self._bad):
            raise PermissionError("denied: " + p)
        return os.path.getsize(p)

    def __getattr__(self, n):
        return getattr(os.path, n)


class _OsProxy:
    def __init__(self, bad):
        self.path = _PathProxy(bad)

    def __getattr__(self, n):
        return getattr(os, n)


class _GlobBoom:
    @staticmethod
    def glob(*a, **k):
        raise OSError("glob exploded")


def section_F():
    S = "F"
    if not BASH:
        check(S, "F0 Git Bash available", False)
        return
    nb = json.load(open(NB6, encoding="utf-8"))
    c1, c10 = src(nb["cells"][1]), src(nb["cells"][10])
    B1 = c1[c1.index("# v6 storage insurance"):]
    i0, i1 = c10.index('    _mdir = ""'), c10.index('    get_ipython().system(f"env -u PYTHONPATH')
    B10 = textwrap.dedent(c10[i0:i1])
    check(S, "F0 static: start on NVARC-on-4-GPUs (+60 s) or at 900 s, idle-IO / nice-19 parallel copy (8, largest "
             "first) in its own session, output silenced",
          B1.count("$SECONDS -lt 900 ]") == 1 and "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits" in B1
          and "\\'$1 > 6000\\' | wc -l)\" -ge 4 ]; then why=gpu; sleep 60; break; fi; sleep 10; done" in B1
          and 'P="ionice -c3 -t nice -n 19"' in B1 and 'P="nice -n 19"' in B1
          and "start_new_session=True" in B1 and "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL" in B1
          and "sort -rn" in B1 and "$P xargs -d" in B1 and "-P 8 -n 1 cp -L --parents -t /tmp/qwen" in B1
          and "set -o pipefail" in B1 and "shlex.quote(_qsrc)" in B1)
    KILLS, GROUP_KILLS = [], []
    live = []

    def fake_killpg(pid, sig):
        """Windows stand-in for os.killpg: records the call, then kills the MSYS process group of that Windows pid
        (what killpg does on Linux: bash, nice/ionice and cp share the group), then taskkill /T as a backstop."""
        KILLS.append((pid, sig))
        r = subprocess.run([BASH, "-c", "ps"], capture_output=True, text=True)
        pg = None
        for ln in r.stdout.splitlines()[1:]:
            f = ln.split()
            if f and not f[0].isdigit():
                f = f[1:]
            if len(f) >= 4 and f[3] == str(pid):
                pg = f[2]
        if pg:
            subprocess.run([BASH, "-c", f"kill -9 -- -{pg}"], capture_output=True)
        GROUP_KILLS.append(pg)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    had_killpg, old_killpg = hasattr(os, "killpg"), getattr(os, "killpg", None)
    had_sigkill = hasattr(signal, "SIGKILL")
    os.killpg = fake_killpg
    if not had_sigkill:
        signal.SIGKILL = 9
    old_path = os.environ.get("PATH", "")

    def subst(code, reps):
        for a, b in reps:
            if a not in code:
                raise AssertionError(f"pattern not in the notebook code: {a!r}")
            code = code.replace(a, b)
        return code

    def env(name, model=True, decoy=True):
        T = f"{TMP}/storage/{name}"
        shutil.rmtree(T, ignore_errors=True)
        os.makedirs(T + "/tmpq")
        os.makedirs(T + "/input/bundle/wheels312")
        if decoy:  # NVARC's own model dir also has layers-0 but no chat template; sorts first
            os.makedirs(T + "/input/a_decoy/qwen3_4b")
            open(T + "/input/a_decoy/qwen3_4b/layers-0.safetensors", "wb").write(b"d" * 1000)
        if model:
            m = T + "/input/models/qwen3-8 fp8/hf-fp8/1"  # a space: exercises shlex.quote
            os.makedirs(m + "/sub")
            for f, n in (("layers-0.safetensors", 300000), ("layers-1.safetensors", 200001), ("config.json", 1500),
                         ("chat_template.jinja", 4000), ("tokenizer.json", 50000), ("sub/extra.bin", 1234)):
                open(m + "/" + f, "wb").write(os.urandom(n))
        return T

    def fake_smi(T, mib):
        """A stand-in nvidia-smi printing one memory.used line per GPU (MiB); None = no such command."""
        if mib is None:
            return T + "/bin/nvidia_smi_missing_v6suite"
        os.makedirs(T + "/bin", exist_ok=True)
        p = T + "/bin/fake_nvidia_smi"
        with open(p, "w", newline="\n") as f:
            f.write("#!/bin/sh\n" + "".join(f"echo {m}\n" for m in mib))
        return p

    def c1code(T, limit=900, gpus=(8000, 8000, 8000, 8000), settle=0, poll=1, cp="cp"):
        """Cell 1's block with temp paths, a fake nvidia-smi, and shorter waits (limit/settle/poll in seconds)."""
        return subst(B1, [('"/kaggle/input/**/layers-0.safetensors"', json.dumps(T + "/input/**/layers-0.safetensors")),
                          ("$SECONDS -lt 900 ]", f"$SECONDS -lt {limit} ]"), ("timeout 20 nvidia-smi", "timeout 20 " + fake_smi(T, gpus)),
                          ("why=gpu; sleep 60;", f"why=gpu; sleep {settle};"), ("fi; sleep 10; done", f"fi; sleep {poll}; done"),
                          ("/tmp/qwen", T + "/tmpq/qwen"), ('["bash", "-c", _sh]', '[_BASH, "-c", _sh]'),
                          ("-n 1 cp -L --parents", f"-n 1 {cp} -L --parents")])

    def c10code(T, mounts=None):
        return subst(B10, [("/tmp/qwen", T + "/tmpq/qwen"),
                           ('open("/proc/mounts")', f'open({json.dumps(mounts or T + "/no_proc_mounts")})')])

    def G(T, **kw):
        g = {"__builtins__": builtins, "os": os, "glob": globmod, "subprocess": subprocess, "time": time, "json": json,
             "_BASH": BASH, "_W": T + "/input/bundle/wheels312"}
        g.update(kw)
        return g

    def run(code, g):
        buf = io.StringIO()
        exc = None
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<notebook cell>", "exec"), g)
        except BaseException as e:  # noqa: BLE001 (the property under test is that nothing escapes)
            exc = e
        return buf.getvalue(), exc

    def wait_for(f, timeout=60):
        t = time.time()
        while time.time() - t < timeout:
            if f():
                return True
            time.sleep(0.1)
        return False

    def logtxt(T):
        p = T + "/tmpq/qwen_copy.log"
        return open(p).read() if os.path.exists(p) else ""

    def dead(p, timeout=10):
        return wait_for(lambda: p.poll() is not None, timeout)

    try:
        # F1/F2 complete copy (NVARC "on all 4 GPUs" -> trigger gpu, 1 s settle)
        T = env("complete")
        g = G(T)
        out1, e1 = run(c1code(T, settle=1), g)
        if g.get("_qcopy") is not None:
            live.append(g["_qcopy"])
        want_src = qp.find_model(T + "/input/**/layers-0.safetensors")
        check(S, "F1 cell 1 picks the dir qwen_phase.find_model picks (skips the decoy without chat_template.jinja)",
              e1 is None and g.get("_qsrc") == want_src and want_src and "qwen3-8 fp8" in want_src, f"{g.get('_qsrc')} / {e1!r}")
        check(S, "F1 cell 1 started the background copy", g.get("_qcopy") is not None
              and "starts once NVARC is on all 4 GPUs (at the latest in 15 min)" in out1, out1.strip())
        finished = wait_for(lambda: "rc" in logtxt(T).split(), 60)
        L = logtxt(T).splitlines()
        check(S, "F2 copy log: 'start <epoch> gpu nice -n 19' (Git Bash has no ionice) then 'end <epoch> rc 0'",
              finished and len(L) == 2 and re.fullmatch(r"start \d+\.\d+ gpu nice -n 19", L[0]) and re.fullmatch(r"end \d+\.\d+ rc 0", L[1]),
              f"{L}")
        st0 = float(L[0].split()[1]) - g["_qt1"] if L else -1
        check(S, "F2 the copy starts after the settle wait that follows the GPU trigger (1 s here, 60 s in the notebook)",
              1.0 <= st0 < 10, f"started {st0:.2f} s after cell 1")
        drive = "/".join(T.split("/")[:2])
        mounts = T + "/mounts"
        open(mounts, "w").write(f"overlay / overlay rw,relatime 0 0\n10.0.0.2:/models {drive} nfs4 rw,relatime 0 0\n")
        dead(g["_qcopy"])
        out, e = run(c10code(T, mounts), g)
        same = all(open(want_src + "/" + f, "rb").read() == open(T + "/tmpq/qwen/" + f, "rb").read()
                   for f in ("layers-0.safetensors", "layers-1.safetensors", "sub/extra.bin", "config.json", "chat_template.jinja"))
        check(S, "F2 complete copy -> --model-dir <the copy>, nested dir + every file byte-identical",
              e is None and g.get("_mdir") == f"--model-dir {T}/tmpq/qwen" and same, f"_mdir {g.get('_mdir')!r}, exception {e!r}")
        check(S, "F2 the [storage] line: state, trigger + start offset, GiB, 6 files, 0 mismatches, seconds, MB/s, mount types",
              re.search(r"\[storage\] copy finished rc 0 \(start: gpu, \d+ s after cell 1\): [\d.]+ of [\d.]+ GiB, 6 files, "
                        r"0 size mismatches, \d+ s, \d+ MB/s; "
                        r"source .+: nfs4 10\.0\.0\.2:/models on " + re.escape(drive) + r"; /tmp: overlay overlay on /; "
                        r"vLLM bundle: nfs4 .+ -> " + re.escape(T + "/tmpq/qwen"), out) is not None and not KILLS, out.strip()[:400])
        # F3 size mismatch / F4 missing file
        open(T + "/tmpq/qwen/layers-1.safetensors", "ab").write(b"x")
        out, e = run(c10code(T, mounts), g)
        check(S, "F3 one file a byte too long -> original dir, '1 size mismatches', nothing to kill",
              e is None and g.get("_mdir") == "" and "1 size mismatches" in out and "-> original dir" in out and not KILLS, out.strip()[:200])
        open(T + "/tmpq/qwen/layers-1.safetensors", "wb").write(open(want_src + "/layers-1.safetensors", "rb").read())
        os.remove(T + "/tmpq/qwen/sub/extra.bin")
        out, e = run(c10code(T, mounts), g)
        check(S, "F4 a file missing from the copy -> original dir", e is None and g.get("_mdir") == "" and "1 size mismatches" in out)
        # F5 ionice branch (fake ionice on PATH)
        T = env("ionice")
        fb = T + "/bin"
        os.makedirs(fb, exist_ok=True)
        with open(fb + "/ionice", "w", newline="\n") as f:
            f.write(f'#!/bin/sh\necho "$*" >> "{T}/ionice_calls.txt"\n'
                    'while [ $# -gt 0 ]; do case "$1" in -c*|-t) shift ;; *) break ;; esac; done\nexec "$@"\n')
        os.environ["PATH"] = fb.replace("/", "\\") + os.pathsep + old_path
        try:
            g = G(T)
            out1, e1 = run(c1code(T), g)
            live.append(g.get("_qcopy"))
            finished = wait_for(lambda: "rc" in logtxt(T).split(), 60)
        finally:
            os.environ["PATH"] = old_path
        calls = open(T + "/ionice_calls.txt").read().splitlines() if os.path.exists(T + "/ionice_calls.txt") else []
        L = logtxt(T).splitlines()
        if g.get("_qcopy"):
            dead(g["_qcopy"])
        out, e = run(c10code(T), g)
        check(S, "F5 ionice available -> 'ionice -c3 -t nice -n 19 xargs ... cp -L --parents', copy completes and is used",
              finished and L and L[0].endswith("gpu ionice -c3 -t nice -n 19") and len(calls) == 2 and calls[0] == "-c3 -t true"
              and calls[1].startswith("-c3 -t nice -n 19 xargs -d ") and "-P 8 -n 1 cp -L --parents -t " in calls[1]
              and g.get("_mdir") == f"--model-dir {T}/tmpq/qwen", f"log {L}, ionice calls {calls}, _mdir {g.get('_mdir')!r}")
        # F6 still waiting for the trigger (GPUs not loaded, limit not reached)
        T = env("sleeping")
        g = G(T)
        run(c1code(T, limit=60, gpus=(100, 100, 100, 100)), g)
        p = g["_qcopy"]
        live.append(p)
        time.sleep(2)
        nk = len(KILLS)
        out, e = run(c10code(T), g)
        check(S, "F6 still waiting for the trigger -> 'killed before start', process group SIGKILLed, original dir",
              e is None and g.get("_mdir") == "" and "copy killed before start (start: -)" in out
              and KILLS[nk:] == [(p.pid, signal.SIGKILL)] and dead(p), f"{out.strip()[:160]} kills {KILLS[nk:]}")
        time.sleep(3)
        check(S, "F6 ...and the copy never starts", not os.path.exists(T + "/tmpq/qwen") and logtxt(T) == "")
        # F7 still copying (cp slowed down by a wrapper)
        T = env("copying")
        fb = T + "/bin"
        os.makedirs(fb, exist_ok=True)
        with open(fb + "/slowcp", "w", newline="\n") as f:
            f.write('#!/bin/sh\nsleep 5\nexec cp "$@"\n')
        g = G(T)
        run(c1code(T, cp=fb + "/slowcp"), g)
        p = g["_qcopy"]
        live.append(p)
        started = wait_for(lambda: logtxt(T).startswith("start"), 20)
        time.sleep(1)
        nk = len(KILLS)
        out, e = run(c10code(T), g)
        check(S, "F7 still copying -> 'killed while copying', process group SIGKILLed, original dir",
              started and e is None and g.get("_mdir") == "" and "copy killed while copying (start: gpu" in out
              and KILLS[nk:] == [(p.pid, signal.SIGKILL)] and dead(p), f"{out.strip()[:160]}")
        time.sleep(7)
        copied = [f for _, _, fs in os.walk(T + "/tmpq/qwen") for f in fs]
        check(S, "F7 ...and no cp goes on after the kill (bash, xargs and all 6 parallel cp are in the killed group)",
              "end" not in logtxt(T) and not copied and GROUP_KILLS and GROUP_KILLS[-1],
              f"log {logtxt(T)!r}, files copied after the kill {copied}, MSYS process groups killed {GROUP_KILLS}")
        # F8 cp missing
        T = env("nocp")
        g = G(T)
        run(c1code(T, cp="cp_missing_v6suite"), g)
        live.append(g["_qcopy"])
        wait_for(lambda: "rc" in logtxt(T).split(), 30)
        dead(g["_qcopy"])
        nk = len(KILLS)
        out, e = run(c10code(T), g)
        check(S, "F8 cp missing -> 'finished rc 127' (xargs), original dir, nothing to kill",
              e is None and g.get("_mdir") == "" and "copy finished rc 127" in out and len(KILLS) == nk, out.strip()[:160])
        # F15 the trigger needs ALL 4 GPUs above 6000 MiB; otherwise the timer starts the copy (2 s here, 900 s in the notebook)
        for lab, gp in (("3 of 4 GPUs loaded", (8000, 8000, 8000, 500)), ("2 GPUs only", (9000, 9000)),
                        ("no nvidia-smi", None), ("4 GPUs at exactly 6000 MiB", (6000, 6000, 6000, 6000))):
            T = env("timer")
            g = G(T)
            t_c1 = time.time()
            run(c1code(T, limit=2, gpus=gp, settle=30), g)
            live.append(g["_qcopy"])
            fin_ = wait_for(lambda: "rc" in logtxt(T).split(), 60)
            L = logtxt(T).splitlines()
            dead(g["_qcopy"])
            out, e = run(c10code(T), g)
            st0 = float(L[0].split()[1]) - t_c1 if L else -1
            check(S, f"F15 {lab} -> no GPU trigger, the timer starts the copy at the limit; copy used",
                  fin_ and L and re.fullmatch(r"start \d+\.\d+ timer nice -n 19", L[0]) and 0.9 <= st0 < 15  # bash SECONDS: whole seconds
                  and g.get("_mdir") == f"--model-dir {T}/tmpq/qwen" and "(start: timer, " in out, f"{L}, started +{st0:.1f}s")
        # F16 parallel copy, largest first, odd file names
        T = env("parallel")
        m = qp.find_model(T + "/input/**/layers-0.safetensors")
        sizes = {f"layers-{i}.safetensors": 1000 * (i + 1) for i in range(2, 12)}
        sizes.update({"with space.bin": 777, "deep/er/x.json": 55})
        for f, n in sizes.items():
            os.makedirs(os.path.dirname(m + "/" + f), exist_ok=True)
            open(m + "/" + f, "wb").write(os.urandom(n))
        fb = T + "/bin"
        os.makedirs(fb, exist_ok=True)
        with open(fb + "/logcp", "w", newline="\n") as f:  # args: -L --parents -t DEST FILE
            f.write(f'#!/bin/bash\necho "S $(date +%s.%N) ${{@: -1}}" >> "{T}/cp_calls.txt"\nsleep 1\ncp "$@"; rc=$?\n'
                    f'echo "E $(date +%s.%N) ${{@: -1}}" >> "{T}/cp_calls.txt"\nexit $rc\n')
        g = G(T)
        t_c1 = time.time()
        run(c1code(T, cp=fb + "/logcp"), g)
        live.append(g["_qcopy"])
        fin_ = wait_for(lambda: "rc" in logtxt(T).split(), 60)
        dead(g["_qcopy"])
        dur = time.time() - t_c1
        out, e = run(c10code(T), g)
        ev = [ln.split(" ", 2) for ln in open(T + "/cp_calls.txt").read().splitlines()] if os.path.exists(T + "/cp_calls.txt") else []
        starts = sorted((float(t), f) for k, t, f in ev if k == "S")
        ends = {f: float(t) for k, t, f in ev if k == "E"}
        conc = max((sum(1 for t2, f2 in starts if t2 <= t < ends.get(f2, 0)) for t, f in starts), default=0)
        allf = {os.path.relpath(os.path.join(r, f), m).replace("\\", "/") for r, _, fs in os.walk(m) for f in fs}
        bysize = sorted(allf, key=lambda f: -os.path.getsize(m + "/" + f))
        first8 = {f[2:] for _, f in starts[:8]}
        check(S, "F16 one cp per file, at most 8 at a time and several in parallel, the 8 largest files first",
              fin_ and len(starts) == len(allf) == 18 and 2 <= conc <= 8 and first8 == set(bysize[:8]) and dur < len(allf),
              f"{len(starts)} cp calls for {len(allf)} files, max concurrency {conc}, wall {dur:.1f}s, first 8 {sorted(first8)}")
        check(S, "F16 names with spaces and nested dirs copied byte for byte; the copy is used",
              all(open(m + "/" + f, "rb").read() == open(T + "/tmpq/qwen/" + f, "rb").read() for f in allf)
              and g.get("_mdir") == f"--model-dir {T}/tmpq/qwen" and "18 files, 0 size mismatches" in out, out.strip()[:200])
        # F17 one of the parallel cp fails -> nonzero rc (xargs 123) -> original dir
        T = env("onefail")
        with open(T + "/failcp", "w", newline="\n") as f:
            f.write('#!/bin/bash\ncase "${@: -1}" in *layers-1.safetensors) exit 1 ;; esac\nexec cp "$@"\n')
        g = G(T)
        run(c1code(T, cp=T + "/failcp"), g)
        live.append(g["_qcopy"])
        wait_for(lambda: "rc" in logtxt(T).split(), 60)
        dead(g["_qcopy"])
        out, e = run(c10code(T), g)
        check(S, "F17 one parallel cp fails -> 'finished rc 123', the other files still copied, original dir",
              e is None and g.get("_mdir") == "" and "copy finished rc 123" in out and "1 size mismatches" in out
              and os.path.exists(T + "/tmpq/qwen/layers-0.safetensors"), out.strip()[:200])
        # F9 malformed logs with a live copy -> exception path, still kills and falls back
        for lab, txt in (("no start line", "end 5.0 rc 0\n"), ("non-numeric start", "start x nice -n 19\nend 9 rc 0\n")):
            T = env("malformed")
            p = subprocess.Popen([BASH, "-c", "sleep 30"])
            live.append(p)
            open(T + "/tmpq/qwen_copy.log", "w").write(txt)
            g = G(T, _qsrc=qp.find_model(T + "/input/**/layers-0.safetensors"), _qcopy=p)
            nk = len(KILLS)
            out, e = run(c10code(T), g)
            check(S, f"F9 malformed log ({lab}) -> 'check failed', copy killed, original dir, nothing raised",
                  e is None and g.get("_mdir") == "" and "[storage] check failed" in out and KILLS[nk:] == [(p.pid, signal.SIGKILL)]
                  and dead(p), out.strip()[:160])
        # F10 a stat error while comparing sizes
        T = env("staterr")
        g = G(T, _qsrc=qp.find_model(T + "/input/**/layers-0.safetensors"), _qcopy=None, os=_OsProxy("layers-1.safetensors"))
        out, e = run(c10code(T), g)
        check(S, "F10 os.path.getsize raising -> 'check failed', original dir, nothing raised",
              e is None and g.get("_mdir") == "" and "[storage] check failed" in out, out.strip()[:160])
        # F11 cell 1 never set _qsrc (no weights) / F12 Popen failed / F13 glob raised
        T = env("noweights", model=False)
        g = G(T)
        out1, e1 = run(c1code(T), g)
        out, e = run(c10code(T), g)
        check(S, "F11 no Qwen weights: cell 1 says so, cell 10 'no copy', original dir",
              e1 is None and e is None and g.get("_qsrc") is None and g.get("_qcopy") is None
              and "no Qwen weights found" in out1 and "[storage] no copy" in out and g.get("_mdir") == "")
        T = env("nopopen")
        g = G(T, _BASH=T + "/no/such/bash.exe")
        out1, e1 = run(c1code(T), g)
        nk = len(KILLS)
        out, e = run(c10code(T), g)
        check(S, "F12 Popen fails in cell 1: printed, not raised; cell 10 -> 'killed before start' with nothing to kill",
              e1 is None and "storage insurance not started" in out1 and g.get("_qsrc") and g.get("_qcopy") is None
              and e is None and "copy killed before start" in out and len(KILLS) == nk and g.get("_mdir") == "", out1.strip()[:160])
        T = env("globerr")
        g = G(T, glob=_GlobBoom)
        out1, e1 = run(c1code(T), g)
        check(S, "F13 glob raising in cell 1: printed, not raised, no copy",
              e1 is None and "storage insurance not started" in out1 and g.get("_qsrc") is None and g.get("_qcopy") is None)
        g = G(T)  # cell 1 never ran (no _qsrc / _qcopy in the namespace at all)
        out, e = run(c10code(T), g)
        check(S, "F13b cell 10 with no cell-1 variables at all: 'no copy', original dir",
              e is None and "[storage] no copy" in out and g.get("_mdir") == "")
        # F14 the mount-type helper
        j0, j1 = B10.index("    def _mnt(p):"), B10.index("    _src = globals()")
        mnt_src = textwrap.dedent(B10[j0:j1])
        fm = TMP + "/storage/fake_mounts"
        open(fm, "w").write("overlay / overlay rw 0 0\ntmpfs /dev tmpfs rw 0 0\n/dev/sda1 /tmp ext4 rw 0 0\n"
                            "10.0.0.2:/models /kaggle/input nfs4 rw 0 0\nfuse-x /kaggle/input/qwen38-vllm0271-py312 fuse rw 0 0\n"
                            "/dev/sdb /kaggle/inputx ext4 rw 0 0\nshort\n\n")
        ns = {"subprocess": subprocess}
        exec(subst(mnt_src, [('open("/proc/mounts")', f"open({json.dumps(fm)})")]), ns)
        mnt = ns["_mnt"]
        cases = [("/kaggle/input/qwen3-8-27b-fp8-official/pytorch/hf-fp8/1", "nfs4 10.0.0.2:/models on /kaggle/input"),
                 ("/kaggle/input/qwen38-vllm0271-py312/wheels312", "fuse fuse-x on /kaggle/input/qwen38-vllm0271-py312"),
                 ("/tmp", "ext4 /dev/sda1 on /tmp"), ("/kaggle/inputx/a", "ext4 /dev/sdb on /kaggle/inputx"),
                 ("/kaggle/input", "nfs4 10.0.0.2:/models on /kaggle/input"), ("/opt/x", "overlay overlay on /")]
        got = [(pth, mnt(pth)) for pth, _ in cases]
        check(S, "F14 _mnt: longest mount-point prefix wins, no false prefix match (/kaggle/inputx)",
              all(gv == w for (pth, w), (_, gv) in zip(cases, got)), f"{[x for x in got if dict(cases)[x[0]] != x[1]]}")
        ns2 = {"subprocess": subprocess}
        exec(subst(mnt_src, [('open("/proc/mounts")', f"open({json.dumps(fm + '.missing')})")]), ns2)
        r_df = ns2["_mnt"]("/tmp")
        ns3 = {"subprocess": subprocess}
        exec(subst(mnt_src, [('open("/proc/mounts")', f"open({json.dumps(fm + '.missing')})"),
                             ('["df", "-T", p]', '["df_missing_v6suite", "-T", p]')]), ns3)
        r_none = ns3["_mnt"]("/tmp")
        check(S, "F14 no /proc/mounts -> df -T fallback; no df either -> '? (...)'; never raises",
              isinstance(r_df, str) and r_df and isinstance(r_none, str) and r_none.startswith("? ("), f"df: {r_df!r}; none: {r_none!r}")
    finally:
        os.environ["PATH"] = old_path
        for p in live:
            try:
                if p is not None and p.poll() is None:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            except Exception:
                pass
        if had_killpg:
            os.killpg = old_killpg
        else:
            del os.killpg
        if not had_sigkill:
            del signal.SIGKILL


# ================================================================== G: the built notebook
def extras(c10):
    mr = re.search(r'qwen_end, qwen_extra = global_end_time - 600, "([^"]*)"', c10)
    mc = re.search(r'qwen_extra = min\(global_end_time - 600, time\.time\(\) \+ 40 \* 60\), "([^"]*)"', c10)
    return (mr.group(1) if mr else None), (mc.group(1) if mc else None)


def neutral(code):
    out = []
    for ln in code.split("\n"):
        s = ln.lstrip()
        out.append(ln[:len(ln) - len(s)] + "pass" if s.startswith(("!", "%")) else ln)
    return "\n".join(out)


def server_cmd(mod, args):
    box = {}

    class FakePopen:
        def __init__(self, cmd, **kw):
            box["cmd"], box["env"] = cmd, kw.get("env")
            self.pid = 0
    orig = mod.subprocess.Popen
    mod.subprocess.Popen = FakePopen
    try:
        mod.start_server(args)
    finally:
        mod.subprocess.Popen = orig
    return box["cmd"], box["env"]


def section_G():
    S = "G"
    nb6b, nb6a, nb5b = open(NB6, "rb").read(), open(NB6A, "rb").read(), open(NB5, "rb").read()
    check(S, "G1 hybrid_nb_b/ notebook == the version-7 snapshot (hybrid_nb/ holds the v8 build since 2026-10-27)",
          nb6b == open(V7 + "/hybrid_nb_b_v7/arc-agi2-hybrid-v4.ipynb", "rb").read(), f"sha256 {hashlib.sha256(nb6b).hexdigest()[:16]}")
    m6, m5 = json.load(open(META6)), json.load(open(META5))
    check(S, "G1 hybrid_nb_b/kernel-metadata.json identical to v5's (slug -v4b, docker pin, sources)",
          m6 == m5 and m6["id"] == "eeshsaxena/arc-agi2-hybrid-v4b" and m6["docker_image"].endswith("e868")
          and m6["code_file"] == "arc-agi2-hybrid-v4.ipynb", m6["id"])
    n6, n5 = json.loads(nb6b), json.loads(nb5b)
    c6, c5 = n6["cells"], n5["cells"]
    check(S, "G2 same cell count and notebook-level metadata", len(c6) == len(c5) == 11 and n6["metadata"] == n5["metadata"]
          and (n6["nbformat"], n6["nbformat_minor"]) == (n5["nbformat"], n5["nbformat_minor"]))
    diff = [i for i in range(len(c5)) if c6[i] != c5[i]]
    check(S, "G2 only cells 1, 9 and 10 differ from the v5 snapshot", diff == [1, 9, 10], f"{diff}")
    check(S, "G2 ...and only in their source", all({k: v for k, v in c6[i].items() if k != "source"}
                                                   == {k: v for k, v in c5[i].items() if k != "source"} for i in diff))
    s1_6, s1_5 = src(c6[1]), src(c5[1])
    tail = s1_6[len(s1_5):]
    check(S, "G3 cell 1 = v5's cell 1 + only the appended storage-insurance block",
          s1_6.startswith(s1_5) and tail.startswith("\n\n# v6 storage insurance") and "T_SWITCH_MIN = 420" in s1_5)
    qp6, qp5 = open(SHIPPED_QP, encoding="utf-8").read(), open(QP5, encoding="utf-8").read()
    check(S, "G4 cell 9 == '%%writefile qwen_phase.py' + the shipped (version 7) qwen_phase.py, byte for byte",
          src(c6[9]) == "%%writefile qwen_phase.py\n" + qp6)
    check(S, "G4 (snapshot sanity) v5 cell 9 == the v5 snapshot's qwen_phase.py", src(c5[9]) == "%%writefile qwen_phase.py\n" + qp5)
    removed = [l for l in difflib.ndiff(qp5.splitlines(), qp6.splitlines()) if l.startswith("- ")]
    want_rm = [r"def merge\(sub_path, answers, votes\):", r"equals attempt_1\), attempt_1 where NVARC had none",
               r"async def stream\(self, prompt, max_tokens, st\):", r'"stream_options": \{"include_usage": True\}\}',
               r"fin = await self\.stream\(prompt, cap, st\)$", r"ch = merge\(args\.submission, run\.answers, votes\)$",
               r"ch = merge\(args\.submission, run\.answers, votes\) if run\.answers else 0",
               r'f"admitted \{qi\}/\{len\(queue\)\}; \{toks\} completion tokens']
    check(S, "G4 qwen_phase.py: the only v5 lines removed/changed are the 8 intended ones",
          len(removed) == 8 and all(any(re.search(w, l) for w in want_rm) for l in removed), f"{len(removed)}: {removed[:3]}")
    d6 = {n.name: ast.dump(n) for n in ast.walk(ast.parse(qp6)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    d5 = {n.name: ast.dump(n) for n in ast.walk(ast.parse(qp5)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    changed = sorted(k for k in d5 if d6.get(k) != d5[k])
    added = sorted(set(d6) - set(d5))
    check(S, "G4 functions changed vs v5: merge, __init__, stream, finish, solve, main_async, main (A1/A3/flags only)",
          changed == sorted(["merge", "__init__", "stream", "finish", "solve", "main_async", "main"])
          and added == sorted(["_cells", "parse_row_line", "shape", "expected_shape", "prompt_rows", "new_rows"]),
          f"changed {changed}, added {added}")
    check(S, "G4 prompt text, forced-commit text and grid regex unchanged",
          (qp.PROMPT_HEAD, qp.FORCE_COMMIT, qp.GRID_RE.pattern) == (v5.PROMPT_HEAD, v5.FORCE_COMMIT, v5.GRID_RE.pattern))
    sq = ast.unparse(ast.parse(qp6))
    check(S, "G4b A1's stream() result is the private sentinel A1_ABORT, never a vLLM finish_reason; no bare 'abort' test left",
          qp.A1_ABORT not in ("stop", "length", "abort", "error", "repetition") and "return A1_ABORT" in qp6
          and "fin == A1_ABORT" in qp6 and "'abort'" not in sq, qp.A1_ABORT)
    s10_6, s10_5 = src(c6[10]), src(c5[10])
    a5, a6 = s10_5.split("\n"), s10_6.split("\n")
    rm, ad = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a5, b=a6, autojunk=False).get_opcodes():
        if op != "equal":
            rm += a5[i1:i2]
            ad += a6[j1:j2]
    i0, i1 = s10_6.index('    _mdir = ""'), s10_6.index('    get_ipython().system(f"env -u PYTHONPATH')
    blk = s10_6[i0:i1].rstrip("\n")
    ad_txt = "\n".join(ad)
    rest = ad_txt.replace(blk, "<STORAGE>").split("\n")
    want_rest = (['        qwen_end, qwen_extra = global_end_time - 600, "%s"' % SHIPPED_MBF] if SHIPPED_MB else []) + [
                 "    else:  # commit run: 40-min smoke test that also measures Kaggle's tok/s, on 24 outputs (v6: + A1 mechanics)",
                 '        qwen_end, qwen_extra = min(global_end_time - 600, time.time() + 40 * 60), "--max-outputs 24 --min-start 600 '
                 '--admit-margin 300 --probe --sweep-margin 480 --abort-at 6144 %s"' % SHIPPED_MBF,
                 "<STORAGE>",
                 '    get_ipython().system(f"env -u PYTHONPATH /tmp/qenv/bin/python qwen_phase.py --end-time {qwen_end} {qwen_extra} {_mdir}")']
    n_rm = 4 if SHIPPED_MB else 3  # version 7's rerun extra is v5's (empty)
    check(S, f"G5 cell 10 diff vs v5: {n_rm} lines changed (qwen_extra, 1 comment, the launch line) + the storage block",
          len(rm) == n_rm and rest == want_rest and s10_6.index('    _mdir = ""') > s10_6.index("/tmp/qenv_ok"),
          f"removed {len(rm)}, rest {rest}")
    ex_r, ex_c = extras(s10_6)
    v5r, v5c = extras(s10_5)
    check(S, f"G6 rerun qwen_extra is exactly {SHIPPED_MBF!r} (no --abort-at)",
          ex_r == SHIPPED_MBF and "--abort-at" not in ex_r, repr(ex_r))
    check(S, f"G6 commit qwen_extra = v5's (with --probe) + --sweep-margin 480 --abort-at 6144 {SHIPPED_MBF}",
          ex_c.split() == v5c.split() + ["--sweep-margin", "480", "--abort-at", "6144"] + SHIPPED_MBF.split()
          and "--probe" in ex_c.split(), repr(ex_c))
    fixed = dict(think_cap=61440, max_model_len=81920, route_votes=3, concurrency=24, nspec=2, effort="xhigh",
                 answer_cap=6144, sweep_answer_cap=3072, gpu_mem=0.94, admit_margin=None, abort_min_rows=1,
                 no_abort_commit_blank=False)
    mbd = {"max_num_batched_tokens": (0, SHIPPED_MB)} if SHIPPED_MB else {}
    for mode, e6, e5, intended in (("rerun", ex_r, v5r, dict(mbd)),
                                   ("commit", ex_c, v5c, dict(mbd, sweep_margin=(720.0, 480.0)))):
        for mdir in ([], ["--model-dir", "/tmp/qwen"]):
            a6 = vars(parse_real_args(qs, ["--end-time", "1e10"] + e6.split() + mdir))
            a5 = vars(parse_real_args(v5, ["--end-time", "1e10"] + e5.split() + mdir))
            dif = {k: (a5[k], a6[k]) for k in a5 if a5[k] != a6.get(k)}
            new = {k: a6[k] for k in a6 if k not in a5}
            want_new = {"abort_at": 6144 if mode == "commit" else 0, "abort_min_rows": 1, "no_abort_commit_blank": False}
            fx = {k: a6[k] for k in fixed if fixed[k] is not None}
            check(S, f"G7 {mode} effective client args{' + --model-dir /tmp/qwen' if mdir else ''}: differ from v5 only in "
                     f"{sorted(intended)}; new flags {want_new}",
                  dif == intended and new == want_new and fx == {k: v for k, v in fixed.items() if v is not None}
                  and a6["model_dir"] == ("/tmp/qwen" if mdir else None), f"diff {dif}, new {new}")
            if mode == "commit":
                check(S, f"G7 commit: --probe on, 24 outputs, admit margin 300, min start 600{' (+model dir)' if mdir else ''}",
                      a6["probe"] and a6["max_outputs"] == 24 and a6["admit_margin"] == 300 and a6["min_start"] == 600)
            else:
                check(S, f"G7 rerun: A1 OFF (abort_at 0), sweep margin 720, admit margin 1200, no probe{' (+model dir)' if mdir else ''}",
                      a6["abort_at"] == 0 and a6["sweep_margin"] == 720 and a6["admit_margin"] == 1200 and not a6["probe"])
    for mode, e6, e5 in (("rerun", ex_r, v5r), ("commit", ex_c, v5c)):
        a6 = parse_real_args(qs, ["--end-time", "1e10", "--model-dir", "/m", "--server-log", TMP + "/srv6.log"] + e6.split())
        a5 = parse_real_args(v5, ["--end-time", "1e10", "--model-dir", "/m", "--server-log", TMP + "/srv5.log"] + e5.split())
        cmd6, env6 = server_cmd(qs, a6)
        cmd5, env5 = server_cmd(v5, a5)
        a6.max_num_batched_tokens = 0
        cmd0, _ = server_cmd(qs, a6)
        check(S, f"G8 {mode} vLLM command = v5's + {SHIPPED_MBF!r}, same env; with 0 it equals v5's",
              cmd6 == cmd5 + SHIPPED_MBF.split() and env6 == env5 and cmd0 == cmd5,
              " ".join(cmd6[2:])[:300])
    bad = []
    for i, c in enumerate(c6):
        if c["cell_type"] != "code":
            continue
        s = src(c)
        body = s.split("\n", 1)[1] if s.startswith("%%writefile") else neutral(s)
        try:
            compile(body, f"cell{i}", "exec")
        except SyntaxError as e:
            bad.append((i, repr(e)))
    check(S, "G9 every code cell compiles (magics neutralised, %%writefile bodies as Python)", not bad, f"{bad}")
    t1 = ast.parse(tail)
    t10 = ast.parse(textwrap.dedent(blk))
    no_assert = not any(isinstance(n, ast.Assert) for t in (t1, t10) for n in ast.walk(t))
    shape1 = [type(n).__name__ for n in t1.body] == ["Assign", "Try"] and \
        any(isinstance(h.type, ast.Name) and h.type.id == "Exception" for h in t1.body[1].handlers)
    shape10 = [type(n).__name__ for n in t10.body] == ["Assign", "Try"] and \
        any(isinstance(h.type, ast.Name) and h.type.id == "Exception" for h in t10.body[1].handlers)
    check(S, "G10 new notebook code: no asserts; cell 1 and cell 10 additions are one try/except Exception each",
          no_assert and shape1 and shape10, f"no_assert {no_assert}, cell1 {shape1}, cell10 {shape10}")
    check(S, "G11 cell 0 markdown unchanged from v5 (still the stale v4h text: '45K', 'fewer than 4 votes')",
          c6[0] == c5[0] and "45K" in src(c6[0]))
    # reproducible rebuild from the current sources in a scratch copy
    sd = TMP + "/rebuild"
    shutil.rmtree(sd, ignore_errors=True)
    os.makedirs(sd + "/hybrid")
    os.makedirs(sd + "/v3_push")
    for f in (SHIPPED_BUILD, SHIPPED_QP):  # the shipped notebook's own sources (version 7)
        shutil.copy(f, sd + "/hybrid/" + os.path.basename(f))
    for f in ("arc-agi2-nvarc-v3.ipynb", "kernel-metadata.json"):
        shutil.copy(V3PUSH + "/" + f, sd + "/v3_push/" + f)
    built = {}
    for mb in (None, "8192", "0"):
        e = dict(os.environ, T_SWITCH_MIN="420")
        e.pop("MAX_BATCHED", None)
        if mb is not None:
            e["MAX_BATCHED"] = mb
        r = subprocess.run([sys.executable, "build_hybrid.py"], cwd=sd + "/hybrid", env=e, capture_output=True, text=True)
        built[mb] = (r.returncode, open(sd + "/hybrid/hybrid_nb/arc-agi2-hybrid-v4.ipynb", "rb").read() if r.returncode == 0 else b"",
                     r.stdout.strip()[-200:] + r.stderr[-300:])
    sk = str(SHIPPED_MB) if SHIPPED_MB else "0"
    check(S, f"G12 rebuild from the shipped sources with T_SWITCH_MIN=420 MAX_BATCHED={SHIPPED_MB} reproduces the shipped "
             "notebook byte for byte", built[sk][0] == 0 and built[sk][1] == nb6b, built[sk][2])
    check(S, "G12 rebuild with MAX_BATCHED unset is the 8192 build (the builder's default)",
          built[None][0] == 0 and built[None][1] == built["8192"][1])
    if built["8192"][0] == 0:
        n8 = json.loads(built["8192"][1])
        r8, k8 = extras(src(n8["cells"][10]))
        check(S, "G12 MAX_BATCHED=8192: flag in both modes, the rest of the commit extra unchanged, only cell 10 differs "
                 "from the shipped (MAX_BATCHED=0) notebook",
              r8 == "--max-num-batched-tokens 8192"
              and k8.split() == v5c.split() + ["--sweep-margin", "480", "--abort-at", "6144", "--max-num-batched-tokens", "8192"]
              and [i for i in range(11) if n8["cells"][i] != c6[i]] == ([] if SHIPPED_MB == 8192 else [10]),
              f"rerun {r8!r}, commit {k8!r}")
    else:
        check(S, "G12 MAX_BATCHED=8192 build", False, built["8192"][2])


# ================================================================== R: the v6 commit read-out
def section_R():
    S = "R"
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_readout.py")],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print(textwrap.indent(r.stdout.rstrip(), "    R| "))
    n_pass = r.stdout.count("\nPASS ") + r.stdout.startswith("PASS ")
    check(S, "R1 v6_commit_readout.py: test_readout.py passes (real v4/v5 outputs + 14 synthetic v6 variants)",
          r.returncode == 0 and "RESULT ALL PASS" in r.stdout, f"{n_pass} checks passed; {r.stderr[-300:]}")


# ================================================================== Z: nothing under test was modified
def section_Z():
    S = "Z"
    H1 = {p: sha(p) for p in WATCHED}
    changed = [p for p in WATCHED if H0[p] != H1[p]]
    check(S, "Z1 sources, built notebooks and v5_snapshot unchanged by the suite", not changed,
          f"{len(WATCHED)} files hashed; changed {changed}")


SECTIONS = [("A", section_A), ("B", section_B), ("C", section_C), ("D", section_D), ("E", section_E), ("F", section_F),
            ("G", section_G), ("R", section_R), ("Z", section_Z)]
for name, fn in SECTIONS:
    if name not in OPT.only:
        continue
    t0 = time.time()
    try:
        fn()
    except Exception:
        check(name, f"section {name} ran to the end", False, traceback.format_exc()[-1500:])
    print(f"[{name}] section done in {time.time() - t0:.1f}s", flush=True)

print("=" * 100)
by = {}
for sec, name, ok, detail in RESULTS:
    by.setdefault(sec, [0, 0])[0 if ok else 1] += 1
for sec in sorted(by):
    print(f"section {sec}: {by[sec][0]} pass, {by[sec][1]} fail")
fails = [(s, n, d) for s, n, ok, d in RESULTS if not ok]
for s, n, d in fails:
    print(f"FAIL [{s}] {n} :: {d[:300]}")
print(f"TOTAL {len(RESULTS) - len(fails)}/{len(RESULTS)} checks passed in {time.time() - T_START:.0f}s; temp dir {TMP}"
      + (" (kept)" if OPT.keep_tmp else " (removed)"))
if not OPT.keep_tmp:
    shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if fails else 0)
