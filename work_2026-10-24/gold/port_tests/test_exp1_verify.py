"""Independent verification suite for the EXP-1 Mode R port (gold/duck_harness/port), written 2026-10-24 by the
verifier, separate from the implementer's test_port.py / mock_vllm_server.py.

  python gold/port_tests/test_exp1_verify.py                 (unittest, verbose; ~4-6 min on the laptop)
  python -m pytest -q gold/port_tests/test_exp1_verify.py
  python gold/port_tests/test_exp1_verify.py V06MockE2E      (one class)

What is independent here:
  * its own fake vLLM server (this file, `--serve`): /v1/completions (SSE + usage), /metrics, /health, /stats, /load
    (scenario JSON), exact token counts from the real tokenizer.json, vLLM's HTTP 400 on a context overflow, scripted
    HTTP errors (400 no-retry, 503 retry), mid-stream connection drops, over-long "length" traces;
  * its own scripted programs: lookup-table transforms built from the REAL eval2 solutions (correct by
    construction), with chosen wrong cells, test inputs on which they raise, wrong return types, syntax errors,
    missing `def transform`, unterminated fences, re-opened fences, two code blocks, padding to 17-30K tokens;
  * its own reference rules for H_deploy (plan 1.8 priors) and for the G1 verdict (plan 5 + critic D1/D2/C3.1-3.3),
    checked against exp1_score.py on synthetic results, including the exact threshold edges.
Containment gaps of the sandbox that cannot be fixed by the port (no filesystem isolation, soft socket block,
Windows has no process-group kill) are checked as such and printed with a [FINDING] tag.

CPU only. Network only on 127.0.0.1. Nothing under work_2026-10-07/hybrid or work_2026-10-23/v5_snapshot is written
(the v5 qwen_phase.py is only read, to compare the server flags and the request body).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures
import copy
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(GOLD, "..", ".."))
PORT = os.path.join(GOLD, "duck_harness", "port")
HARNESS = os.path.join(PORT, "arc_code_harness.py")
SCORER = os.path.join(PORT, "exp1_score.py")
RUNBOOK = os.path.join(PORT, "RUN_EXP1.md")
TOKD = os.path.join(ROOT, "work_2026-10-23", "qwen38_tokenizer")
TEMPLATE, TOKJSON = os.path.join(TOKD, "chat_template.jinja"), os.path.join(TOKD, "tokenizer.json")
REH = os.path.join(ROOT, "work_2026-10-07", "hybrid", "rehearsal")
CH, SOL, NVARC = (os.path.join(REH, f) for f in ("ev2_ch.json", "ev2_sol.json", "nvarc_submission.json"))
VOTES = os.path.join(ROOT, "work_2026-10-07", "qwen38", "route_feats_eval2.json")
TRACES = os.path.join(ROOT, "work_2026-10-07", "qwen38", "g2c_results", "g2c_traces.jsonl")
COMBINED_CH = os.path.join(ROOT, "kaggle", "combined", "arc-agi_evaluation2_challenges.json")
V5_QP = os.path.join(ROOT, "work_2026-10-23", "v5_snapshot", "qwen_phase.py")
BASELINE = os.path.join(PORT, "g2c_baseline_per_output.json")
TASKS43 = os.path.join(PORT, "meas_g2c_tasks.txt")
ORDERED = os.path.join(PORT, "meas_g2c_tasks_ordered.txt")
CODE_LIST = os.path.join(PORT, "meas_g2c_tasks_routed_code.txt")

sys.path.insert(0, PORT)
import arc_code_harness as H  # noqa: E402
import exp1_score as S  # noqa: E402

POSIX = os.name == "posix"
CTX = H.CTX_LIMIT                      # 81904
FC = H.FORCE_COMMIT_CODE
IDENTITY = "def transform(grid):\n    return [row[:] for row in grid]\n"
FINDINGS: list[str] = []


def finding(msg: str) -> None:
    FINDINGS.append(msg)
    print("\n[FINDING] " + msg, flush=True)


# ============================================================================ shared data (lazy)
_D: dict = {}


def data(name):
    if name not in _D:
        if name == "ch":
            _D[name] = json.load(open(CH, encoding="utf-8"))
        elif name == "sol":
            _D[name] = json.load(open(SOL, encoding="utf-8"))
        elif name == "nv":
            _D[name] = json.load(open(NVARC, encoding="utf-8"))
        elif name == "votes":
            _D[name] = {r["key"]: int(r["top_votes"]) for r in json.load(open(VOTES, encoding="utf-8"))}
        elif name == "base":
            _D[name] = json.load(open(BASELINE, encoding="utf-8"))
        elif name == "tk":
            _D[name] = H.Tokens(TOKJSON)
        elif name == "render":
            _D[name] = H.make_renderer(TEMPLATE)
        elif name == "t43":
            _D[name] = [x.strip() for x in open(TASKS43) if x.strip()]
        elif name == "ordered":
            _D[name] = [x.strip() for x in open(ORDERED) if x.strip()]
        elif name == "code":
            _D[name] = [x.strip() for x in open(CODE_LIST) if x.strip()]
    return _D[name]


def sha1s(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def sha1f(p: str) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def read_jsonl(p):
    return H.read_jsonl(p)


# ============================================================================ scripted programs
def grid_rows(g):
    return ["".join(str(v) for v in r) for r in g]


def lookup_program(task: dict, sols: list, wrong=(), fail_tests=(), marker: str = "", pad_lines: int = 0) -> str:
    """A transform that is right on every train and test input of `task` by construction (a lookup table of the
    real outputs), with optional wrong cells [(pair index, row, col)] (train pairs first, then test), test inputs on
    which it raises, a marker comment and padding comment lines (to make it long)."""
    ins = [p["input"] for p in task["train"]] + [p["input"] for p in task["test"]]
    outs = [copy.deepcopy(p["output"]) for p in task["train"]] + [copy.deepcopy(s) for s in sols]
    for k, r, c in wrong:
        outs[k][r][c] = (outs[k][r][c] + 1) % 10
    fail = sorted(len(task["train"]) + i for i in fail_tests)
    lines = ["# lookup program %s" % marker]
    lines += ["# padding line %05d keeps this program long for the context-clamp test" % i for i in range(pad_lines)]
    lines += ["_I = %s" % json.dumps([grid_rows(g) for g in ins]),
              "_O = %s" % json.dumps([grid_rows(g) for g in outs]),
              "_FAIL = %s" % json.dumps(fail),
              "",
              "def transform(grid):",
              "    key = [''.join(str(v) for v in row) for row in grid]",
              "    k = _I.index(key)",
              "    if k in _FAIL:",
              "        raise RuntimeError('layout not supported: %d' % k)",
              "    return [[int(ch) for ch in row] for row in _O[k]]"]
    return "\n".join(lines)


def natural(thought: str, code: str | None, answer_extra: str = "", close: bool = True) -> str:
    ans = ""
    if code is not None:
        ans = "```python\n" + code + ("\n```" if close else "\n")
    return thought + "\n</think>\n\n" + ans + answer_extra


def pad_to_tokens(task, sols, n_tokens, marker, wrong=((0, 0, 0),)):
    """Lookup program padded with comment lines to about n_tokens tokens."""
    tk = data("tk")
    base = lookup_program(task, sols, wrong=wrong, marker=marker)
    per = tk.count("# padding line 00001 keeps this program long for the context-clamp test\n")
    return lookup_program(task, sols, wrong=wrong, marker=marker,
                          pad_lines=max(0, (n_tokens - tk.count(base)) // per))


# ============================================================================ fake vLLM server (--serve)
class VMock:
    def __init__(self, a):
        from tokenizers import Tokenizer
        self.a = a
        self.tok = Tokenizer.from_file(a.tokenizer)
        self.ch = json.load(open(a.challenges, encoding="utf-8"))
        self.sol = json.load(open(a.solutions, encoding="utf-8")) if a.solutions else {}
        self.fp = {}
        for tid, t in self.ch.items():
            p = t["train"][0]
            self.fp[tid] = "### Example 1\nInput (%s):\n%s\nOutput (%s):\n%s" % (
                H.dims(p["input"]), H.grid_json(p["input"]), H.dims(p["output"]), H.grid_json(p["output"]))
        self.logf = open(a.log, "a", encoding="utf-8") if a.log else None
        self.load({})

    def load(self, sc):
        self.sc = sc
        self.calls = collections.Counter()
        self.attempts = collections.Counter()
        self.nreq = 0
        self.inflight = 0
        self.max_inflight = 0
        self.violations = 0
        self.max_total = 0
        self.gen_tokens = 0
        self.prompt_tokens_total = 0
        self.summ = []

    def count(self, s):
        return len(self.tok.encode(s, add_special_tokens=False).ids)

    def classify(self, prompt):
        best = None
        for tid, f in self.fp.items():
            i = prompt.find(f)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, tid)
        task = best[1] if best else "?"
        if prompt.endswith(H.FORCE_COMMIT_CODE):
            return task, "force"
        k = prompt.rfind("<|im_start|>assistant\n")
        return task, ("continue" if k >= 0 and "</think>" in prompt[k:] else "think")

    def default_item(self, task, kind):
        d = (self.sc.get("default") or {}).get(kind, "oracle")
        have = task in self.ch and task in self.sol
        if d == "oracle" and not have:
            d = "identity"
        if kind == "think":
            if d == "oracle":
                return {"text": natural("default oracle", lookup_program(self.ch[task], self.sol[task], marker="oracle"))}
            if d == "identity":
                return {"text": natural("identity", IDENTITY)}
            if d == "nocode":
                return {"text": "I believe the answer grid is\n</think>\n\n[[0, 1], [1, 0]]"}
            if d == "filler":
                return {"filler": True}
            return {"text": "ok</think>\n\nfine"}
        if kind == "force":
            if d == "oracle":
                return {"text": lookup_program(self.ch[task], self.sol[task], marker="oracle-force") + "\n```"}
            if d == "syntax":
                return {"text": "def transform(grid)\n    return grid\n```"}
            return {"text": IDENTITY + "```"}
        return {"text": "\n```"}

    def record(self, rec):
        self.summ.append({k: v for k, v in rec.items() if k not in ("prompt", "text")})
        if self.logf is not None:
            self.logf.write(json.dumps(rec) + "\n")
            self.logf.flush()

    async def completions(self, request):
        from aiohttp import web
        body = await request.json()
        prompt, mt = body.get("prompt", ""), int(body.get("max_tokens", 16))
        n_prompt = self.count(prompt)
        rid = self.nreq
        self.nreq += 1
        task, kind = self.classify(prompt)
        rec = {"id": rid, "t_recv": time.time(), "task": task, "kind": kind, "prompt_sha1": sha1s(prompt),
               "prompt_tokens": n_prompt, "max_tokens": mt, "params": {k: v for k, v in body.items() if k != "prompt"}}
        if self.sc.get("log_prompts", True):
            rec["prompt"] = prompt
        self.max_total = max(self.max_total, n_prompt + mt)
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.sc.get("delay"):
                await asyncio.sleep(self.sc["delay"])
            if n_prompt + mt > self.a.max_model_len:
                self.violations += 1
                rec.update(status=400, error="context overflow", t_end=time.time())
                self.record(rec)
                return web.json_response({"object": "error", "type": "BadRequestError", "code": 400, "message": (
                    "This model's maximum context length is %d tokens. However, you requested %d tokens (%d in the "
                    "messages, %d in the completion)." % (self.a.max_model_len, n_prompt + mt, n_prompt, mt))},
                    status=400)
            key = (task, kind)
            n = self.calls[key]
            seq = ((self.sc.get("tasks") or {}).get(task) or {}).get(kind)
            item = dict(seq[min(n, len(seq) - 1)]) if seq else self.default_item(task, kind)
            akey = (task, kind, n)
            self.attempts[akey] += 1
            att = self.attempts[akey]
            rec.update(n=n, attempt=att)
            if "status" in item:                      # non-retryable scripted error: the slot is consumed
                self.calls[key] += 1
                rec.update(status=item["status"], t_end=time.time())
                self.record(rec)
                return web.json_response({"object": "error", "code": item["status"],
                                          "message": item.get("message", "scripted error")}, status=item["status"])
            if item.get("fail_status") and att <= item.get("fail_times", 1):
                rec.update(status=item["fail_status"], t_end=time.time())
                self.record(rec)
                return web.json_response({"object": "error", "message": "scripted transient"},
                                         status=item["fail_status"])
            drop = bool(item.get("drop")) and att <= item["drop"]
            if not drop:
                self.calls[key] += 1
            if item.get("filler"):
                text, n_comp, finish = " ok" * mt, mt, "length"
            else:
                text, finish = item["text"], item.get("finish", "stop")
                ids = self.tok.encode(text, add_special_tokens=False).ids
                n_comp = len(ids)
                if n_comp > mt:
                    text = self.tok.decode(ids[:mt], skip_special_tokens=False)
                    n_comp, finish = mt, "length"
            usage = {"prompt_tokens": n_prompt, "completion_tokens": n_comp, "total_tokens": n_prompt + n_comp}
            if not body.get("stream"):
                self.gen_tokens += n_comp
                self.prompt_tokens_total += n_prompt
                rec.update(status=200, text=text, completion_tokens=n_comp, finish=finish, t_end=time.time())
                self.record(rec)
                return web.json_response({"id": "cmpl-v", "object": "text_completion", "model": body.get("model"),
                                          "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                                          "usage": usage})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if drop:  # half the text, no finish_reason, then the connection dies
                half = text[: max(1, len(text) // 2)]
                await resp.write(("data: " + json.dumps({"choices": [{"index": 0, "text": half,
                                                                      "finish_reason": None}]}) + "\n\n").encode())
                rec.update(status="drop", text=half, completion_tokens=self.count(half), finish=None,
                           t_end=time.time())
                self.record(rec)
                request.transport.close()
                return resp
            pieces = [text[i:i + 3000] for i in range(0, len(text), 3000)] or [""]
            for i, piece in enumerate(pieces):
                ch = {"index": 0, "text": piece, "logprobs": None,
                      "finish_reason": finish if i == len(pieces) - 1 else None}
                await resp.write(("data: " + json.dumps({"id": "cmpl-v", "object": "text_completion",
                                                         "choices": [ch]}) + "\n\n").encode())
            if (body.get("stream_options") or {}).get("include_usage"):
                await resp.write(("data: " + json.dumps({"id": "cmpl-v", "choices": [], "usage": usage})
                                  + "\n\n").encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            self.gen_tokens += n_comp
            self.prompt_tokens_total += n_prompt
            rec.update(status=200, text=text, completion_tokens=n_comp, finish=finish, t_end=time.time())
            self.record(rec)
            return resp
        finally:
            self.inflight -= 1

    async def metrics(self, request):
        from aiohttp import web
        lab = '{engine="0",model_name="qwen38"}'
        lines = ["# TYPE vllm:generation_tokens_total counter",
                 "vllm:generation_tokens_total%s %.1f" % (lab, self.gen_tokens),
                 "vllm:prompt_tokens_total%s %.1f" % (lab, self.prompt_tokens_total),
                 "vllm:num_requests_running%s %d" % (lab, self.inflight),
                 "vllm:num_requests_waiting%s 0" % lab,
                 "vllm:kv_cache_usage_perc%s 0.125" % lab,
                 "vllm:num_preemptions_total%s 0" % lab,
                 'vllm:time_to_first_token_seconds_bucket{engine="0",le="0.5",model_name="qwen38"} 4',
                 "vllm:time_to_first_token_seconds_created%s 1729700000.0" % lab,
                 "process_cpu_seconds_total 12.5"]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def stats(self, request):
        from aiohttp import web
        return web.json_response({"requests": self.nreq, "max_inflight": self.max_inflight,
                                  "violations": self.violations, "max_total": self.max_total, "summary": self.summ})

    async def do_load(self, request):
        from aiohttp import web
        self.load(await request.json())
        return web.json_response({"ok": True})


def serve_main(argv):
    from aiohttp import web
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--solutions")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--log")
    ap.add_argument("--max-model-len", type=int, default=81920)
    a = ap.parse_args(argv)
    m = VMock(a)
    app = web.Application(client_max_size=512 * 2 ** 20)
    app.router.add_post("/v1/completions", m.completions)
    app.router.add_get("/health", lambda r: web.Response(text="ok"))
    app.router.add_get("/metrics", m.metrics)
    app.router.add_get("/stats", m.stats)
    app.router.add_post("/load", m.do_load)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None, access_log=None)


# ============================================================================ test-side helpers
def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Mock:
    """The fake server as a subprocess; .load(scenario) resets it; .log_path holds one JSON line per request."""

    def __init__(self, workdir: str, name: str = "mock"):
        self.port = free_port()
        self.log_path = os.path.join(workdir, name + ".log.jsonl")
        self.out = open(os.path.join(workdir, name + ".stdout.txt"), "w")
        self.p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--serve", "--port", str(self.port),
                                   "--challenges", CH, "--solutions", SOL, "--tokenizer", TOKJSON,
                                   "--log", self.log_path], stdout=self.out, stderr=subprocess.STDOUT)
        for _ in range(300):
            try:
                urllib.request.urlopen(self.root + "/health", timeout=1).read()
                return
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError("mock died, see %s" % self.out.name)
                time.sleep(0.1)
        self.stop()
        raise RuntimeError("mock did not come up")

    @property
    def root(self):
        return "http://127.0.0.1:%d" % self.port

    @property
    def url(self):
        return self.root + "/v1"

    def load(self, sc: dict) -> None:
        req = urllib.request.Request(self.root + "/load", data=json.dumps(sc).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
        self.mark = len(read_jsonl(self.log_path))

    def stats(self) -> dict:
        return json.loads(urllib.request.urlopen(self.root + "/stats", timeout=30).read())

    def records(self) -> list:
        return read_jsonl(self.log_path)[getattr(self, "mark", 0):]

    def stop(self):
        try:
            self.p.kill()
            self.p.wait(10)
        except Exception:
            pass
        self.out.close()


def run_cli(args, env_extra=None, timeout=900, isolated=False) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.update(env_extra or {})
    return subprocess.run([sys.executable, *(["-I"] if isolated else []), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, timeout=timeout, cwd=ROOT)


def eval_args(mock: Mock, out: str, reqlog: str, *extra) -> list:
    return [HARNESS, "--eval", "--base-url", mock.url, "--template", TEMPLATE, "--challenges", CH,
            "--solutions", SOL, "--out", out, "--requests-log", reqlog, *extra]


def task_recs(path) -> dict:
    return {x["task"]: x for x in read_jsonl(path) if x.get("type") == "task"}


def score_ns(results, **kw) -> argparse.Namespace:
    d = dict(results=results if isinstance(results, list) else [results], challenges=CH, solutions=SOL,
             nvarc=NVARC, votes=VOTES, baseline=BASELINE, code_tasks=CODE_LIST, include_pilot=False,
             allow_partial=False, replay=None, metrics=None, full_load=20, boot=2000, seed=S.BOOT_SEED)
    d.update(kw)
    return argparse.Namespace(**d)


class _Tmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="verify_%s_" % cls.__name__)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


# ============================================================================ reference rules (from the plan)
A1_PRIOR = {0: 0.0, 1: 2 / 23, 2: 1 / 42, 3: 3 / 11}     # plan 1.8 table; votes >= 4: 18/39
A2_PRIOR = {0: 0.0, 1: 0.0, 2: 1 / 42, 3: 2 / 11}        # votes >= 4: 6/39


def ref_deploy(cands: list, idx: int, truth, a1, a2, votes: int) -> dict:
    """Plan 1.8 merge written from the table: NVARC tier priors, verified 0.41 (0.77 if >= 2 agreeing votes),
    halved when verified groups conflict, unverified 0.05 only for the top-ranked group with train score >= 0.97,
    noisy-OR for agreeing sources, the two highest P(correct) distinct grids survive."""
    groups: dict = {}
    for c in cands:
        g = (c["test_grids"] + [None] * 9)[idx]
        if g is None:
            continue
        e = groups.setdefault(json.dumps(g), {"g": g, "v": 0, "ver": False, "s": 0.0})
        e["v"] += 1
        e["ver"] = e["ver"] or bool(c["verified"])
        e["s"] = max(e["s"], c["score"])
    ranked = sorted(groups.values(), key=lambda e: (e["ver"], e["v"], e["s"]), reverse=True)
    p, order = {}, []

    def add(g, pr):
        if g is None:
            return
        k = json.dumps(g)
        if k not in p:
            p[k] = 0.0
            order.append(k)
        p[k] = 1 - (1 - p[k]) * (1 - pr)
    add(a1, A1_PRIOR.get(votes, 18 / 39))
    add(a2, A2_PRIOR.get(votes, 6 / 39))
    nver = sum(1 for e in ranked if e["ver"])
    for j, e in enumerate(ranked):
        if e["ver"]:
            pv = 0.77 if e["v"] >= 2 else 0.41
            add(e["g"], pv if nver == 1 else pv / 2)
        elif j == 0 and e["s"] >= 0.97:
            add(e["g"], 0.05)
    top = sorted(order, key=lambda k: p[k], reverse=True)[:2]
    tk_ = json.dumps(truth)
    return {"top1": bool(ranked) and json.dumps(ranked[0]["g"]) == tk_,
            "top2": any(json.dumps(e["g"]) == tk_ for e in ranked[:2]), "deploy": tk_ in top}


def ref_verdict(m: dict) -> tuple[str, bool]:
    """Plan section 5 as corrected by the critic: H = H_deploy (D1), MARGINAL code gate >= 6/25 at <= 1.6M (D2),
    HYBRID-GO needs the 80% bootstrap bound >= 1.0 (C3.1), v8 by the code bucket's rho_it1 (C3.2, C3.3).
    Interpretation choices (same as the implementer's, flagged in the report): GOLD-ALIVE is tested first and also
    needs 0 lost sandbox results; a case that is neither GO nor KILL falls to the MARGINAL rule."""
    al, cb = m["buckets"]["all"], m["buckets"]["code"]
    if not m["complete"] or al["outputs"] != 48 or al["tasks"] != 43:
        return "INCOMPLETE", None
    prec, lost = m["precision"], m["sandbox_crashes"]
    gold = (al["H_deploy_75k"] >= 27 and al["gen_75k"] <= 3.2e6 and prec is not None and prec >= 0.6 and lost == 0)
    go = (al["rho"] >= 1.25 and al["rho_lb80"] is not None and al["rho_lb80"] >= 1.0 and al["H_deploy"] >= 15
          and prec is not None and prec >= 0.5 and lost == 0)
    kill = al["rho"] < 1.0 or al["H_deploy"] <= 12
    marg = (any(m["buckets"][b]["rho"] >= 1.5 for b in ("code", "direct")) and cb["H_deploy"] >= 6
            and cb["gen"] <= 1.6e6)
    g1 = "GOLD-ALIVE" if gold else "HYBRID-GO" if go else "KILL" if kill else ("MARGINAL" if marg else "KILL")
    v8 = (cb["rho_it1"] >= 1.25 and cb["rho_it1_lb80"] is not None and cb["rho_it1_lb80"] >= 1.0 and lost == 0)
    return g1, v8


# ============================================================================ synthetic results for the scorer
class Synth:
    """Per-task result records in the harness's results schema, built per scored output."""

    def __init__(self):
        self.base = data("base")
        self.ch, self.sol, self.nv = data("ch"), data("sol"), data("nv")
        self.keys = sorted(self.base["outputs"])
        self.tasks = sorted({self.base["outputs"][k]["task"] for k in self.keys})
        self.code = set(data("code"))
        self.recs = {t: {"type": "task", "task": t, "n_test": len(self.ch[t]["test"]), "tokens": 0,
                         "prompt_tokens": 0, "errors": 0, "sandbox_crashes": 0, "iters": [], "candidates": []}
                     for t in self.tasks}

    def keys_of(self, t):
        return [k for k in self.keys if self.base["outputs"][k]["task"] == t]

    def bucket(self, k):
        return self.base["outputs"][k]["bucket"]

    def wrong(self, t, i):
        g = copy.deepcopy(self.sol[t][i])
        for r in range(len(g)):
            for c in range(len(g[0])):
                g2 = copy.deepcopy(g)
                g2[r][c] = (g2[r][c] + 1) % 10
                if g2 not in (self.nv[t][i]["attempt_1"], self.nv[t][i]["attempt_2"]):
                    return g2
        raise AssertionError("no wrong grid")

    def cost(self, t, per_iter):
        """per_iter: [(generated, prefill)] for iterations 1..n."""
        r = self.recs[t]
        r["iters"] = [{"iteration": i + 1, "tokens": g, "prefill": p} for i, (g, p) in enumerate(per_iter)]
        r["tokens"] = sum(g for g, _ in per_iter)
        r["prompt_tokens"] = sum(p for _, p in per_iter)

    def cand(self, t, grids: dict, verified=True, score=1.0, it=1, cum=None):
        n = len(self.ch[t]["test"])
        tg = [grids.get(i) for i in range(n)]   # outputs not chosen get no grid at all
        r = self.recs[t]
        if cum is None:
            cum = sum(x["tokens"] for x in r["iters"] if x["iteration"] <= it)
        r["candidates"].append({"source": "R%d" % it, "iteration": it, "score": score, "verified": verified,
                                "tokens": 1000, "cum_tokens": cum, "sandbox": "ok", "literals": 0,
                                "code": "def transform(g):\n    return g\n", "test_grids": tg})

    def outputs(self, cats: dict, it=1, cum=None):
        """cats: key -> 'right' | 'wrong' | 'none' (verified candidates; one per task)."""
        for t in self.tasks:
            ks = [k for k in self.keys_of(t) if cats.get(k, "none") != "none"]
            if not ks:
                continue
            grids = {}
            for k in ks:
                i = int(k.rsplit("_", 1)[1])
                grids[i] = self.sol[t][i] if cats[k] == "right" else self.wrong(t, i)
            self.cand(t, grids, True, 1.0, it, cum)

    def write(self, path, header=True):
        with open(path, "w", encoding="utf-8") as f:
            if header:
                f.write(json.dumps({"type": "header", "run": "synthetic"}) + "\n")
            for t in self.tasks:
                f.write(json.dumps(self.recs[t]) + "\n")
        return path


# ============================================================================ V01 self-test and CLI surface
class V01Selftest(unittest.TestCase):
    def test_selftest_isolated(self):
        r = run_cli([HARNESS, "--selftest"], isolated=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-3000:])
        self.assertIn("selftest OK", r.stdout)

    def test_help_lists_every_exp1_flag(self):
        r = run_cli([HARNESS, "--help"])
        need = ["--eval", "--replay", "--metrics", "--pilot", "--pilot-iters", "--gate", "--code-tasks", "--resume",
                "--requests-log", "--metrics-out", "--replay-caps", "--replay-out", "--max-model-len", "--caps",
                "--sandbox-test", "--task-list", "--tasks", "--concurrency", "--hours"]
        self.assertEqual(r.returncode, 0)
        for f in need:
            self.assertIn(f, r.stdout, f)


# ============================================================================ V02 sandbox containment
class V02Sandbox(_Tmp):
    """Model-written code in H.run_program_ex. total_s is small so the wall-clock kill is quick."""

    def run_prog(self, code, inputs, total_s=8.0, per_input_s=2.0):
        t = time.time()
        res, st = H.run_program_ex(code, inputs, per_input_s=per_input_s, total_s=total_s)
        return res, st, time.time() - t

    def test_python_infinite_loop(self):
        res, st, el = self.run_prog("def transform(g):\n    if g == [[1]]:\n        while True:\n            pass\n"
                                    "    return g\n", [[[1]], [[2]]], total_s=4.0, per_input_s=1.0)
        self.assertFalse(res[0]["ok"])
        self.assertIn("Timeout", res[0]["error"])
        self.assertLess(el, 4.0 + 6.0)
        if POSIX:   # SIGALRM per input: the next input still runs
            self.assertTrue(res[1]["ok"], res)
            self.assertEqual(st["kind"], "ok")
        else:       # Windows: no SIGALRM, the 4 s wall kill takes the whole call
            self.assertEqual(st["kind"], "timeout")
            self.assertFalse(res[1]["ok"])

    def test_c_level_hang_is_killed_by_the_wall_timeout(self):
        # catastrophic regex backtracking runs inside C: no Python-level alarm can interrupt it
        res, st, el = self.run_prog("import re\ndef transform(g):\n    re.match(r'(a+)+$', 'a' * 64 + 'b')\n"
                                    "    return g\n", [[[1]]], total_s=3.0, per_input_s=1.0)
        self.assertFalse(res[0]["ok"])
        self.assertIn("Timeout", res[0]["error"])
        if not POSIX:   # on Linux sre may honour SIGALRM; here only the wall kill exists
            self.assertEqual(st["kind"], "timeout")
        self.assertLess(el, 3.0 + 6.0)

    def test_load_time_infinite_loop(self):
        res, st, el = self.run_prog("while True:\n    pass\ndef transform(g):\n    return g\n", [[[1]], [[2]]],
                                    total_s=3.0, per_input_s=1.0)
        self.assertTrue(all(not r["ok"] and "Timeout" in r["error"] for r in res), res)
        self.assertIn(st["kind"], ("load_error", "timeout"))

    def test_memory_bombs_that_fail_fast(self):
        prog = ("import numpy as np\ndef transform(g):\n    k = g[0][0]\n    if k == 1:\n        x = bytearray(1 << 62)\n"
                "    if k == 2:\n        x = [0] * (10 ** 13)\n    if k == 3:\n        x = np.zeros((10 ** 6, 10 ** 6))\n"
                "    return g\n")
        res, st, _ = self.run_prog(prog, [[[1]], [[2]], [[3]], [[4]]])
        self.assertEqual(st["kind"], "ok", st)
        for r in res[:3]:
            self.assertFalse(r["ok"])
            self.assertTrue("MemoryError" in r["error"] or "OverflowError" in r["error"], r["error"])
        self.assertTrue(res[3]["ok"] and res[3]["grid"] == [[4]])

    @unittest.skipUnless(POSIX, "needs RLIMIT_AS (Linux box); a growing allocation here would really eat the RAM")
    def test_growing_memory_bomb_hits_rlimit_as(self):
        res, st, _ = self.run_prog("def transform(g):\n    xs = []\n    while True:\n        xs.append(bytearray(10 ** 8))\n",
                                   [[[1]]], total_s=30)
        self.assertFalse(res[0]["ok"])
        self.assertIn("MemoryError", res[0]["error"])

    def test_exceptions_including_baseexceptions(self):
        prog = ("import sys\nclass Boom(BaseException):\n    pass\ndef rec(n):\n    return rec(n + 1)\n"
                "def transform(g):\n    k = g[0][0]\n    if k == 1: raise ValueError('bad')\n"
                "    if k == 2: return 1 // 0\n    if k == 3: sys.exit(3)\n    if k == 4: raise KeyboardInterrupt\n"
                "    if k == 5: raise Boom('x')\n    if k == 6: return rec(0)\n    if k == 7: raise MemoryError\n"
                "    return g\n")
        res, st, _ = self.run_prog(prog, [[[k]] for k in range(1, 9)])
        self.assertEqual(st["kind"], "ok", st)
        want = ["ValueError", "ZeroDivisionError", "SystemExit", "KeyboardInterrupt", "Boom", "RecursionError",
                "MemoryError"]
        for r, w in zip(res, want):
            self.assertFalse(r["ok"])
            self.assertIn(w, r["error"])
        self.assertTrue(res[7]["ok"] and res[7]["grid"] == [[8]])
        self.assertNotIn("_drv_", "".join(r["error"] or "" for r in res))   # tracebacks show program frames only

    def test_module_level_exit_and_missing_transform(self):
        for code, word in (("import sys\nsys.exit(0)\n", "SystemExit"), ("x = 1\n", "transform"),
                           ("def transform(g)\n    return g\n", "SyntaxError")):
            res, st, _ = self.run_prog(code, [[[1]], [[2]]])
            self.assertEqual(st["kind"], "load_error", (code, st))
            self.assertTrue(all(word in r["error"] for r in res), res)

    def test_process_exit_mid_run_keeps_earlier_results(self):
        res, st, _ = self.run_prog("import os\ndef transform(g):\n    if g == [[2]]:\n        os._exit(7)\n"
                                   "    return g\n", [[[1]], [[2]], [[3]]])
        self.assertEqual(st["kind"], "program_crash")
        self.assertTrue(res[0]["ok"] and not res[1]["ok"] and not res[2]["ok"])

    def test_wrong_return_types(self):
        cases = [  # (expression returned, accepted grid or None)
            ("None", None), ("5", None), ("'12'", None), ("{'a': 1}", None), ("[]", None), ("[[]]", None),
            ("[[1, 2], [3]]", None), ("[[1.5]]", None), ("[[10]]", None), ("[[-1]]", None),
            ("[[0] * 31]", None), ("[[[1]]]", None), ("np.array([1, 2])", None), ("[['1']]", None),
            ("[[float('nan')]]", None), ("[[float('inf')]]", None), ("(x for x in [[1]])", None),
            ("np.array([[1, 2]], dtype=np.int64)", [[1, 2]]), ("np.array([[2.0]])", [[2]]),
            ("((1, 2), (3, 4))", [[1, 2], [3, 4]]), ("[[True]]", [[1]]), ("[[np.int8(3)]]", [[3]])]
        prog = "import numpy as np\nCASES = [%s]\ndef transform(g):\n    return eval(CASES[g[0][0]])\n" % ", ".join(
            repr(c) for c, _ in cases)
        res, st, _ = self.run_prog(prog, [[[i]] for i in range(len(cases))])
        self.assertEqual(st["kind"], "ok", st)
        for (expr, want), r in zip(cases, res):
            if want is None:
                self.assertFalse(r["ok"], (expr, r))
                self.assertTrue(r["error"], expr)
            else:
                self.assertTrue(r["ok"], (expr, r))
                self.assertEqual(r["grid"], want, expr)
        # through evaluate(): a wrong type is an ERROR in the feedback and never verifies
        task = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[2]]}]}
        c = H.evaluate("def transform(g):\n    return [[0.5]]\n", task)
        self.assertFalse(c.verified)
        self.assertIn("ints 0-9", c.feedback)

    def test_hanging_tolist_outside_the_per_input_alarm(self):
        # the output conversion runs after the per-input alarm is cleared: only the wall timeout catches this
        res, st, el = self.run_prog("class X:\n    def tolist(self):\n        while True:\n            pass\n"
                                    "def transform(g):\n    return X()\n", [[[1]]], total_s=3.0, per_input_s=1.0)
        self.assertFalse(res[0]["ok"])
        self.assertEqual(st["kind"], "timeout")

    def test_flood_of_output(self):
        res, st, _ = self.run_prog("import os, sys\ndef transform(g):\n    print('x' * 2000000)\n"
                                   "    sys.stderr.write('e' * 2000000)\n    os.write(1, b'y' * 1000000)\n    return g\n",
                                   [[[3]]])
        self.assertTrue(res[0]["ok"] and res[0]["grid"] == [[3]], (res, st))

    def test_fresh_temp_cwd_removed_and_no_train_outputs_visible(self):
        probe = os.path.join(self.tmp, "probe.json").replace("\\", "/")
        prog = ("import os, json\ndef transform(g):\n    files = sorted(os.listdir('.'))\n"
                "    req = [f for f in files if f.startswith('_req_')]\n    txt = open(req[0]).read() if req else ''\n"
                "    open('scratch.txt', 'w').write('x')\n"
                "    json.dump({'cwd': os.getcwd(), 'files': files, 'req': txt, 'env': sorted(os.environ)},"
                " open(%r, 'w'))\n    return g\n" % probe)
        task = {"train": [{"input": [[1, 1]], "output": [[7, 3]]}], "test": [{"input": [[2, 2]]}]}
        os.environ["ARC_VERIFY_FAKE_SECRET"] = "hf_secret_value"
        try:
            H.evaluate(prog, task)
            first = json.load(open(probe))
            H.evaluate(prog, task)
            second = json.load(open(probe))
        finally:
            os.environ.pop("ARC_VERIFY_FAKE_SECRET", None)
        self.assertNotEqual(first["cwd"], second["cwd"])
        self.assertFalse(os.path.exists(first["cwd"]) or os.path.exists(second["cwd"]))
        self.assertIn("[1, 1]", first["req"])
        self.assertNotIn("[7, 3]", first["req"])                  # the train output never enters the sandbox
        self.assertNotIn("output", json.loads(first["req"]))
        self.assertNotIn("ARC_VERIFY_FAKE_SECRET", first["env"])   # minimal environment, no secrets inherited

    def test_network_soft_block_and_its_bypasses(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(16)
        port = srv.getsockname()[1]
        hits = []

        def accept():
            srv.settimeout(0.5)
            t_end = time.time() + 20
            while time.time() < t_end:
                try:
                    c, _ = srv.accept()
                    hits.append(1)
                    c.close()
                except socket.timeout:
                    continue
                except OSError:
                    return
        th = threading.Thread(target=accept, daemon=True)
        th.start()
        prog = ("import socket, urllib.request, _socket, subprocess, sys\nP = %d\n"
                "def transform(g):\n    k = g[0][0]\n    try:\n"
                "        if k == 0:\n            socket.create_connection(('127.0.0.1', P), timeout=3)\n"
                "        elif k == 1:\n            urllib.request.urlopen('http://127.0.0.1:%%d/' %% P, timeout=3)\n"
                "        elif k == 2:\n            s = socket.socket(); s.settimeout(3); s.connect(('127.0.0.1', P))\n"
                "        elif k == 3:\n            s = _socket.socket(); s.settimeout(3); s.connect(('127.0.0.1', P))\n"
                "        elif k == 4:\n            r = subprocess.run([sys.executable, '-c', \"import socket; "
                "socket.create_connection(('127.0.0.1', %d), timeout=3)\"], timeout=8)\n"
                "            return [[1 if r.returncode == 0 else 2]]\n"
                "        return [[1]]\n    except Exception as e:\n        return [[2]]\n" % (port, port))
        res, st, _ = self.run_prog(prog, [[[k]] for k in range(5)], total_s=25, per_input_s=10)
        srv.close()
        got = [r["grid"][0][0] if r["ok"] else None for r in res]
        names = ["socket.create_connection", "urllib", "socket.socket().connect", "raw _socket", "child process"]
        self.assertEqual(got[:3], [2, 2, 2], dict(zip(names, got)))   # the soft block holds for the normal APIs
        escaped = [n for n, v in zip(names, got) if v == 1]
        info = H.sandbox_info()
        if escaped:
            finding("sandbox network: the soft socket block is bypassed by %s (reached a 127.0.0.1 listener; "
                    "sandbox network mode here: %r). Only `unshare -n/-rn` on the box closes this; on a Docker rental "
                    "without it, model code can reach localhost:8000 (the vLLM server) and the internet."
                    % (escaped, info["network"]))
        if info["prefix"]:
            self.assertEqual(escaped, [], "network namespace active but a connection got through")

    def test_writes_outside_temp_and_os_system(self):
        target = os.path.join(self.tmp, "outside_write.txt").replace("\\", "/")
        shell_target = os.path.join(self.tmp, "outside_shell.txt")
        shell_src = shell_target.replace("\\", "\\\\")     # escaped for the generated source
        prog = ("import os\ndef transform(g):\n    open(%r, 'w').write('model was here')\n"
                "    rc = os.system('echo shell > \"%s\"')\n    return [[0 if rc == 0 else 1]]\n" % (target, shell_src))
        res, st, _ = self.run_prog(prog, [[[1]]])
        self.assertEqual(st["kind"], "ok")
        wrote, shelled = os.path.exists(target), os.path.exists(shell_target)
        if wrote or shelled:
            finding("sandbox filesystem: model code can write outside its temp dir (absolute path write %s, "
                    "os.system shell write %s). No chroot / user separation; on the rental it runs as the same "
                    "user as the harness (often root), so /workspace/bench results and the request log are "
                    "writable by model code." % (wrote, shelled))
        self.assertTrue(res[0]["ok"])

    def test_spawned_children_after_the_call(self):
        pidf = os.path.join(self.tmp, "child.pid").replace("\\", "/")
        prog = ("import subprocess, sys\ndef transform(g):\n    p = subprocess.Popen([sys.executable, '-c', "
                "'import time; time.sleep(40)'])\n    open(%r, 'w').write(str(p.pid))\n    return g\n" % pidf)
        res, st, _ = self.run_prog(prog, [[[1]]])
        time.sleep(1.0)
        pid = int(open(pidf).read())
        alive = _pid_alive(pid)
        try:
            if POSIX:
                self.assertFalse(alive, "a child survived the process-group kill")
            elif alive:
                finding("sandbox processes (Windows only): a child spawned by model code survives the call "
                        "(_kill_group is a no-op on Windows). The box is Linux, where start_new_session + killpg "
                        "covers it, except for a grandchild that calls os.setsid() itself (not testable here).")
        finally:
            _pid_kill(pid)


def _pid_alive(pid: int) -> bool:
    if POSIX:
        try:
            with open("/proc/%d/status" % pid) as f:
                return "State:\tZ" not in f.read()
        except OSError:
            return False
    r = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True)
    return str(pid) in r.stdout


def _pid_kill(pid: int) -> None:
    try:
        if POSIX:
            os.kill(pid, 9)
        else:
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    except Exception:
        pass


# ============================================================================ V03 chain robustness (fake generators)
class V03ChainRobustness(unittest.TestCase):
    TASK = {"train": [{"input": [[1, 2]], "output": [[2, 1]]}, {"input": [[3, 4, 5]], "output": [[5, 4, 3]]}],
            "test": [{"input": [[6, 7]]}]}
    RIGHT = "def transform(g):\n    return [r[::-1] for r in g]\n"

    @staticmethod
    def render(msgs, tools=None, **kw):
        return "<|im_start|>user\n" + msgs[-1]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n"

    def chain(self, script, **kw):
        it = iter(script)
        seen = []

        async def gen(prompt, max_tokens, meta=None):
            seen.append(dict(meta or {}, max_tokens=max_tokens))
            x = next(it)
            if isinstance(x, BaseException):
                raise x
            return x
        o = asyncio.run(H.solve_refine("toy", self.TASK, gen, self.render, time.time() + 120, **kw))
        return o, seen

    def test_stage2_http_400_costs_only_that_iteration(self):
        o, seen = self.chain([H.GenResult("thinking " * 20, 50, "length"),
                              H.GenError("HTTP 400: This model's maximum context length is 81920", 0, 400),
                              H.GenResult("ok</think>\n\n```python\n" + self.RIGHT + "```", 30, "stop")])
        self.assertEqual([m["kind"] for m in seen], ["think", "force_commit", "think"])
        self.assertEqual(o.iters[0]["mode"], "forced-failed")
        self.assertIn("stage 2", o.iters[0]["error"])
        self.assertEqual(o.errors, 1)
        self.assertTrue(o.candidates and o.candidates[-1].verified and o.candidates[-1].iteration == 2)
        self.assertEqual(o.tokens, 80)

    def test_non_genError_exception_in_the_generator(self):
        o, _ = self.chain([KeyError("choices"), RuntimeError("boom"),
                           H.GenResult("ok</think>\n\n```python\n" + self.RIGHT + "```", 30, "stop")])
        self.assertEqual(o.errors, 2)
        self.assertTrue(o.candidates[-1].verified and o.candidates[-1].iteration == 3, o.log)

    def test_http_failure_with_partial_tokens_is_charged(self):
        # a dropped stream (no status) is an infra loss: charged, then the chain stops for --resume
        o, seen = self.chain([H.GenError("ConnectionError: dropped", partial_tokens=123)])
        self.assertEqual((o.tokens, o.iters[0]["tokens"], len(seen)), (123, 123, 1))
        self.assertEqual((o.stop_reason, o.incomplete), ("server", "server"))
        self.assertTrue(o.iters[0]["infra_lost"])
        # a 4xx is the request's own fault: charged, and the chain goes on
        o, _ = self.chain([H.GenError("HTTP 400: bad request", partial_tokens=123, status=400),
                           H.GenResult("ok</think>\n\n```python\n" + self.RIGHT + "```", 30, "stop")])
        self.assertEqual((o.tokens, o.iters[0]["tokens"]), (153, 123))
        self.assertTrue(o.candidates and o.candidates[-1].verified, o.log)

    def test_evaluator_exception_counts_as_sandbox_crash(self):
        async def bad_eval(code, task):
            raise OSError("fork failed")
        o, _ = self.chain([H.GenResult("a</think>\n\n```python\n" + self.RIGHT + "```", 10, "stop")] * 2,
                          evaluator=bad_eval, max_iters=2)
        self.assertEqual(o.sandbox_crashes, 2)
        self.assertEqual(len(o.iters), 2)
        self.assertEqual(o.candidates, [])

    def test_budget_and_deadline_stop_the_chain(self):
        o, seen = self.chain([H.GenResult("x</think>\n\n```python\n" + IDENTITY + "```", 9000, "stop")] * 4,
                             think_caps=(8192, 8192, 8192, 8192), budget=20000)
        self.assertLessEqual(len(seen), 3)
        self.assertIn("budget", o.log[-1])
        o2 = asyncio.run(H.solve_refine("toy", self.TASK, None, self.render, time.time() - 1))
        self.assertEqual(o2.iters, [])

    def test_extraction_variants(self):
        E = H.extract_code
        self.assertEqual(E("```python\ndef transform(g):\n    return 1\n```\n```python\ndef transform(g):\n"
                           "    return 2\n```"), "def transform(g):\n    return 2")          # last block wins
        self.assertIsNone(E("```python\ndef solve(g):\n    return g\n```"))                   # no def transform
        self.assertEqual(E("```py\ndef transform(g):\n    return g"), "def transform(g):\n    return g")  # open fence
        self.assertEqual(E("```\ndef transform(g):\n    return g\n```"), "def transform(g):\n    return g")
        self.assertIsNone(E("[[1, 2], [3, 4]]"))
        if E("```python3\ndef transform(g):\n    return g\n```") is None:
            finding("code extraction: a fence tagged ```python3 is not recognised (regex allows only python|py|"
                    "empty), so such an answer counts as 'no code block'. Minor; Qwen rarely writes python3.")
        self.assertEqual(H.split_think("a</think>b</think>c"), ("a</think>b", "c"))

    def test_stage2_clamp_when_the_trace_overflows_the_window(self):
        tk, render = data("tk"), data("render")
        task = data("ch")["981571dc"]
        prompt = render([{"role": "user", "content": H.refine_text(task, [])}])
        n = tk.count(prompt)
        seen = []
        for overflow in (-500, 0, 3000):   # trace that leaves 500 tokens, 0, or overshoots the window by 3000
            seen.clear()

            async def gen(p, max_tokens, meta=None, _o=overflow):
                seen.append((tk.count(p), max_tokens, meta["kind"]))
                if meta["kind"] == "think":
                    k = CTX - n + _o
                    return H.GenResult(" ok" * k, k, "length")
                return H.GenResult("def transform(g):\n    return g\n```", 12, "stop")
            r = asyncio.run(H.think_then_code(gen, prompt, 32768, tk=tk, prompt_tokens=n))
            p2, m2, kind = seen[1]
            self.assertEqual(kind, "force_commit")
            self.assertLessEqual(p2 + m2, CTX, overflow)
            self.assertGreaterEqual(m2, H.STAGE2_MIN_ROOM - 64, overflow)
            self.assertTrue(r.clamped)
            self.assertIsNotNone(H.extract_code(H.split_think(r.text)[1]))


# ============================================================================ V04 context clamp, real tokenizer
class V04ContextClamp(unittest.TestCase):
    LARGEST = None

    @classmethod
    def setUpClass(cls):
        cls.tk, cls.ch, cls.sol = data("tk"), data("ch"), data("sol")
        cls.render = staticmethod(data("render"))
        sizes = sorted(((cls.tk.count(H.refine_prompt(t, [], cls.render)), tid) for tid, t in cls.ch.items()),
                       reverse=True)
        cls.sizes = sizes
        cls.largest = [tid for _, tid in sizes[:6]]
        print("\n[clamp] largest iteration-1 prompts: %s" % sizes[:6])

    def priors(self, tid, kind, n):
        task, sol = self.ch[tid], self.sol[tid]
        out = []
        for k in range(n):
            if kind == "lookup15":   # a realistic hardcoder with ~15% wrong cells on every train output
                rnd = random.Random(k)
                wrong = [(i, r, c) for i, p in enumerate(task["train"]) for r in range(len(p["output"]))
                         for c in range(len(p["output"][0])) if rnd.random() < 0.15]
                code = lookup_program(task, sol, wrong=wrong, marker="P%d" % k)
            elif kind == "pad20k":
                code = pad_to_tokens(task, sol, 20000, "P%d" % k)
            elif kind == "error":
                code = "def transform(g):\n    raise ValueError('x' * 5000)\n"
            else:
                code = "def transform(g):\n    return [[1]]\n"
            c = H.evaluate(code, task)
            c.source, c.iteration = "R%d" % (k + 1), k + 1
            c.train_score = c.train_score + 0.01 * k
            out.append(c)
        return out

    def test_renderer_and_token_count_match_hf(self):
        from transformers import AutoTokenizer
        hf = AutoTokenizer.from_pretrained(TOKD, local_files_only=True)
        tid = self.largest[0]
        prior = self.priors(tid, "lookup15", 2)
        for content in (H.refine_text(self.ch[tid], []), H.refine_text(self.ch[tid], prior, 2, True),
                        H.refine_text(self.ch["7b5033c1"], self.priors("7b5033c1", "lookup15", 3), 3, False)):
            msgs = [{"role": "user", "content": content}]
            a = self.render(msgs)
            b = hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                       reasoning_effort="xhigh")
            self.assertEqual(a, b)
            self.assertEqual(self.tk.count(a), len(hf(a, add_special_tokens=False)["input_ids"]))
        self.assertTrue(a.endswith("<|im_start|>assistant\n<think>\n"))

    def test_clamp_invariants_on_the_largest_prompts(self):
        fc = self.tk.count(FC)
        worst, levels = (0, None), collections.Counter()
        for tid in self.largest:
            task = self.ch[tid]
            bare = self.tk.count(H.refine_prompt(task, [], self.render))
            for kind in ("lookup15", "pad20k", "error", "shape"):
                allp = self.priors(tid, kind, 3)
                for n in (1, 3):
                    prior = allp[:n]
                    for cap in (H.R_THINK_CAPS[1], H.R_THINK_CAPS[3]):
                        req = H.build_refine_request(task, prior, self.render, self.tk, cap)
                        self.assertEqual(req.prompt_tokens, self.tk.count(req.prompt))
                        total = req.prompt_tokens + req.cap + H.R_COMMIT_RESERVE + fc + H.RETOK_SLACK
                        self.assertLessEqual(total, CTX, (tid, kind, n, cap, req.level))
                        if req.cap < cap:   # the cap is cut only when even the bare problem does not fit
                            self.assertEqual(req.keep, 0)
                            self.assertGreater(bare + cap + H.R_COMMIT_RESERVE + fc + H.RETOK_SLACK, CTX)
                        if req.level > 0:   # the default level really did not fit
                            d = self.tk.count(H.refine_prompt(task, prior, self.render))
                            self.assertGreater(d + cap + H.R_COMMIT_RESERVE + fc + H.RETOK_SLACK, CTX)
                        self.assertLessEqual(req.prompt.count("<attempt_"), min(
                            n, H.R_KEEP_SOLUTIONS_LARGE if H.task_is_large(task) else H.R_KEEP_SOLUTIONS))
                        levels[(kind, req.level, req.keep)] += 1
                        if total > worst[0]:
                            worst = (total, (tid, kind, n, cap, req.prompt_tokens, req.level, req.keep))
        print("[clamp] worst prompt+cap+12288+fc+64 = %d at %s; (kind, level, kept) counts %s"
              % (worst[0], worst[1], dict(levels)))
        pad_full_drop = sum(v for (k, lvl, keep), v in levels.items() if k == "pad20k" and keep == 0)
        if pad_full_drop:
            finding("D5 clamp: with ~20K-token programs on the largest tasks, %d of %d requests keep the full "
                    "think cap by dropping ALL feedback (level 5, no earlier program shown); iterations 2-4 then "
                    "resample from scratch instead of refining." % (pad_full_drop,
                                                                     sum(v for (k, _, _), v in levels.items()
                                                                         if k == "pad20k")))

    def test_compact_format_is_wrong_rows_only(self):
        task = self.ch["e3721c99"]
        pred = copy.deepcopy(task["train"][0]["output"])
        truth = task["train"][0]["output"]
        for c in (3, 4, 5):
            pred[4][c] = (pred[4][c] + 1) % 10
        for c in range(10):
            pred[7][c] = (pred[7][c] + 1) % 10
        txt, score, ok = H.feedback([{"ok": True, "grid": pred, "error": None}], task["train"][:1], compact=True)
        rows = [ln for ln in txt.splitlines() if ln.startswith("row ")]
        self.assertEqual([ln.split(":")[0] for ln in rows], ["row 4", "row 7"])
        exp4 = "".join(str(p) if p == t else "[%d/%d]" % (p, t) for p, t in zip(pred[4], truth[4]))
        self.assertIn("row 4: " + exp4, txt)
        self.assertIn("row 7: yours %s | expected %s" % ("".join(map(str, pred[7])), "".join(map(str, truth[7]))), txt)
        self.assertIn("13 of 900 cells wrong", txt)
        self.assertAlmostEqual(score, 1 - 13 / 900)

    def test_httpgen_last_line_clamp_and_no_room(self):
        mock_dir = tempfile.mkdtemp(prefix="verify_clamp_")
        m = Mock(mock_dir)
        try:
            m.load({"tasks": {"?": {"think": [{"text": "ok</think>\n\nfine"}]}}})
            log = os.path.join(mock_dir, "req.jsonl")

            async def main():
                async with H.HttpGen(m.url, "qwen38", 4, log, self.tk) as gen:
                    r = await gen("hello there", 8, meta={"prompt_tokens": CTX - 100, "kind": "think"})
                    try:
                        await gen("hello there", 8, meta={"prompt_tokens": CTX + 5, "kind": "think"})
                        raised = None
                    except H.GenError as e:
                        raised = e
                    return r, raised
            r, raised = asyncio.run(main())
            recs = read_jsonl(log)
            self.assertTrue(recs[0]["clamped"] is False and recs[0]["max_tokens"] == 8)
            self.assertIsNotNone(raised)
            self.assertEqual(raised.status, 400)
            self.assertEqual(recs[1]["status"], "error")
            self.assertEqual(m.stats()["requests"], 1)     # the no-room request never reached the server

            async def main2():
                async with H.HttpGen(m.url, "qwen38", 4, log, self.tk) as gen:
                    return await gen("hello there", 6144, meta={"prompt_tokens": CTX - 1000, "kind": "think"})
            asyncio.run(main2())
            rec = read_jsonl(log)[-1]
            self.assertTrue(rec["clamped"])
            self.assertEqual(rec["max_tokens"], 1000)
            self.assertEqual(rec["max_tokens_requested"], 6144)
        finally:
            m.stop()
            shutil.rmtree(mock_dir, ignore_errors=True)


# ============================================================================ V04b context clamp end to end
class V04bClampPressureE2E(_Tmp):
    """Real caps on the two largest eval2 prompts with huge wrong programs every iteration; the mock rejects any
    request with prompt + max_tokens > 81920 like vLLM does."""

    def test_pressure_run(self):
        ch, sol = data("ch"), data("sol")
        a, b = "981571dc", "d8e07eb2"
        big = {k: pad_to_tokens(ch[a], sol[a], 17000, "A%d" % k, wrong=((0, 0, k), (1, 2, 3))) for k in range(1, 4)}
        huge = pad_to_tokens(ch[b], sol[b], 30000, "B1", wrong=((0, 1, 1),))
        sc = {"tasks": {
            a: {"think": [{"filler": True}, {"text": natural("t", big[2])}, {"text": natural("t", big[3])},
                          {"text": natural("t", lookup_program(ch[a], sol[a], marker="A4"))}],
                "force": [{"text": big[1] + "\n```"}]},
            b: {"think": [{"text": natural("t", huge)},
                          {"text": natural("t", lookup_program(ch[b], sol[b], wrong=((0, 0, 0),), marker="B2"))},
                          {"text": natural("t", lookup_program(ch[b], sol[b], wrong=((0, 0, 1),), marker="B3"))},
                          {"text": natural("t", lookup_program(ch[b], sol[b], marker="B4"))}]}}}
        m = Mock(self.tmp)
        try:
            m.load(sc)
            out, rl = os.path.join(self.tmp, "press.jsonl"), os.path.join(self.tmp, "press.req.jsonl")
            r = run_cli(eval_args(m, out, rl, "--tasks", "%s,%s" % (a, b), "--concurrency", "2"))
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            st, mrecs = m.stats(), m.records()
        finally:
            m.stop()
        recs = task_recs(out)
        self.assertEqual(st["violations"], 0)
        self.assertLessEqual(st["max_total"], CTX)
        for q in mrecs:
            if q["kind"] == "think":
                self.assertLessEqual(q["prompt_tokens"] + q["max_tokens"] + H.R_CODE_CAP, CTX, q["task"])
            self.assertLessEqual(q["prompt_tokens"] + q["max_tokens"], CTX)
        for t in (a, b):
            its = recs[t]["iters"]
            self.assertEqual(len(its), 4, (t, recs[t]["log"]))
            self.assertFalse([i for i in its if i.get("skipped") or i.get("error")], its)
            self.assertEqual([i["cap_eff"] for i in its], list(H.R_THINK_CAPS))
            self.assertTrue(recs[t]["candidates"][-1]["verified"], recs[t]["log"])
            print("[pressure] %s: levels %s kept %s prompt tokens %s" % (
                t, [i["feedback_level"] for i in its], [i["kept"] for i in its],
                [i["prompt_tokens_local"] for i in its]))
        self.assertEqual(recs[a]["iters"][0]["mode"], "forced")
        lv = [i["feedback_level"] for i in recs[b]["iters"][1:]]
        if lv == [5, 5, 5]:
            finding("D5 ladder: on %s the 30K-token iteration-1 program stays the best-scoring candidate, so every "
                    "feedback level with K >= 1 includes it and iterations 2-4 all run with NO feedback (level 5), "
                    "although equally scored ~12K-token programs exist that would fit. The ladder selects programs "
                    "by score only, never by size." % b)
        if not recs[a]["iters"][0].get("has_code"):
            finding("forced commit: a program whose `def transform` comes after a long table is cut by the "
                    "6144-token commit cap before the def appears, so the forced iteration yields no code at all "
                    "(%s iteration 1 here)." % a)


# ============================================================================ V05 scoring (D1, D2) and the G1 verdict
class V05Scoring(_Tmp):
    def test_d2_baseline_rebuilt_from_the_g2c_traces(self):
        code = set(data("code"))
        tot = collections.defaultdict(collections.Counter)
        per = {}
        for line in open(TRACES, encoding="utf-8"):
            r = json.loads(line)
            t = r["key"].rsplit("_", 1)[0]
            b = "code" if t in code else "direct"
            gen = r["stage1_tokens"] + r.get("stage2_tokens", 0)
            re_pre = r["prompt_tokens"] + r["stage1_tokens"] if r["mode"] != "natural" else 0
            det = gen + 0.17 * (r["prompt_tokens"] + re_pre)
            per[r["key"]] = det
            for k in ("all", b):
                tot[k]["outputs"] += 1
                tot[k]["correct"] += int(r["correct"])
                tot[k]["stage1"] += r["stage1_tokens"]
                tot[k]["gen"] += gen
                tot[k]["det"] += det
                tot[k]["reprefill"] += re_pre
                tot[k]["prompt"] += r["prompt_tokens"]
        self.assertEqual((tot["all"]["outputs"], tot["all"]["correct"], tot["all"]["gen"]), (48, 15, 2617358))
        self.assertEqual((tot["all"]["prompt"], tot["all"]["reprefill"]), (394318, 2250793))
        self.assertEqual((tot["code"]["outputs"], tot["code"]["correct"], tot["code"]["stage1"]), (25, 3, 1427202))
        self.assertEqual((tot["direct"]["outputs"], tot["direct"]["correct"], tot["direct"]["stage1"]),
                         (23, 12, 1132331))
        self.assertAlmostEqual(tot["all"]["det"], 3.07e6, delta=5e3)
        base = data("base")
        for k, d in per.items():
            self.assertAlmostEqual(base["outputs"][k]["det"], d, delta=0.01, msg=k)
            self.assertEqual(base["outputs"][k]["bucket"], "code" if k.rsplit("_", 1)[0] in code else "direct")
        for b in ("all", "code", "direct"):
            self.assertAlmostEqual(base["totals"][b]["det"], tot[b]["det"], delta=1.0)
        self.assertEqual(base["totals"]["code"]["tasks"], 21)
        self.assertEqual(base["totals"]["direct"]["tasks"], 22)

    def test_task_lists(self):
        t43, ordered, code = data("t43"), data("ordered"), data("code")
        self.assertEqual(sorted(t43), sorted(ordered))
        self.assertEqual(len(set(ordered)), 43)
        self.assertEqual(ordered[:21], [t for t in ordered if t in set(code)])
        self.assertEqual(set(ordered[:21]), set(code))
        ch = data("ch")
        mism = [(t, H.route_mode(ch[t])) for t in t43 if (H.route_mode(ch[t]) == "code") != (t in set(code))]
        if mism:
            finding("routing: task-level route_mode() disagrees with meas_g2c_tasks_routed_code.txt for %s (the "
                    "bucket file is per-output routing; scorer buckets follow the file, as the D2 numbers do)" % mism)

    def test_nvarc_wrong_on_all_48_and_rehearsal_indexing(self):
        sol, nv, base = data("sol"), data("nv"), data("base")
        for k in base["outputs"]:
            t, i = k.rsplit("_", 1)
            self.assertNotIn(sol[t][int(i)], (nv[t][int(i)]["attempt_1"], nv[t][int(i)]["attempt_2"]), k)
        ch = data("ch")
        for t in data("t43"):
            self.assertEqual(len(nv[t]), len(ch[t]["test"]), t)

    def test_d1_merge_matches_reference_on_random_candidate_sets(self):
        sol, nv, votes, base = data("sol"), data("nv"), data("votes"), data("base")
        rnd = random.Random(7)
        syn = Synth()
        n = mism = 0
        for rep in range(40):
            for k in base["outputs"]:
                t, i = k.rsplit("_", 1)
                i = int(i)
                truth, a1, a2 = sol[t][i], nv[t][i]["attempt_1"], nv[t][i]["attempt_2"]
                pool = [truth, a1, a2, syn.wrong(t, i)]
                cl = []
                for _ in range(rnd.randint(0, 4)):
                    g = rnd.choice(pool + [None])
                    cl.append({"test_grids": [g if j == i else None for j in range(len(nv[t]))],
                               "verified": rnd.random() < 0.4, "score": rnd.choice([0.5, 0.96, 0.97, 0.99, 1.0])})
                got = S.output_eval([H.cand_from_record(c) for c in cl], i, truth, nv[t][i], votes[k])
                ref = ref_deploy(cl, i, truth, a1, a2, votes[k])
                n += 1
                if (got["top1"], got["top2"], got["deploy"]) != (ref["top1"], ref["top2"], ref["deploy"]):
                    mism += 1
        self.assertEqual(mism, 0, "%d of %d random cases differ from the plan-1.8 reference" % (mism, n))

    def test_d1_hand_cases_by_tier(self):
        sol, nv, votes = data("sol"), data("nv"), data("votes")
        syn = Synth()

        def ev(key, cands, nvd=None):
            t, i = key.rsplit("_", 1)
            i = int(i)
            cl = [H.cand_from_record({"test_grids": [g if j == i else None for j in range(len(nv[t]))],
                                      "verified": v, "score": s}) for g, v, s in cands]
            return S.output_eval(cl, i, sol[t][i], nvd or nv[t][i], votes[key])

        def tr(key):
            t, i = key.rsplit("_", 1)
            return sol[t][int(i)]

        def wr(key):
            t, i = key.rsplit("_", 1)
            return syn.wrong(t, int(i))
        k4, k3, k2, k0 = "4c7dc4dd_0", "f931b4a8_1", "7b5033c1_0", "981571dc_0"
        self.assertEqual((votes[k4], votes[k3], votes[k2], votes[k0]), (4, 3, 2, 0))
        # one verified right program: always deployed (0.41 beats every tier but a1 at 4+, which keeps slot 1)
        for k in (k4, k3, k2, k0):
            self.assertTrue(ev(k, [(tr(k), True, 1.0)])["deploy"], k)
        # two conflicting verified programs, the right one ranked second (fewer votes)
        conf = lambda k: [(wr(k), True, 1.0), (wr(k), True, 1.0), (tr(k), True, 1.0)]  # noqa: E731
        self.assertFalse(ev(k4, conf(k4))["deploy"])     # a1 0.46, wrong 0.385 (agree) > right 0.205
        e2 = ev(k2, [(wr(k2), True, 1.0), (tr(k2), True, 1.0)])
        self.assertTrue(e2["deploy"] and not e2["top1"] and e2["top2"])  # votes 2: both halves (0.205) beat 0.024
        e3 = ev(k3, [(wr(k3), True, 1.0), (tr(k3), True, 1.0)])
        self.assertFalse(e3["deploy"])                    # votes 3: a1 0.273 keeps a slot, first verified the other
        # unverified right grid with score >= 0.97: deployed at votes 0-2 only (prior 0.05)
        for k, want in ((k0, True), (k2, True), (k3, False), (k4, False)):
            self.assertEqual(ev(k, [(tr(k), False, 0.99)])["deploy"], want, k)
        self.assertFalse(ev(k0, [(tr(k0), False, 0.96)])["deploy"])        # below 0.97: never
        e = ev(k0, [(wr(k0), False, 1.0), (wr(k0), False, 1.0), (tr(k0), False, 0.99)])
        self.assertTrue(e["top2"] and not e["deploy"])                     # H@2 counts it, v8 would not submit it
        self.assertFalse(ev(k0, [(wr(k0), True, 1.0), (tr(k0), False, 1.0)])["deploy"])  # verified wrong blocks it
        # a1 == a2 (NVARC has one distinct grid): the unverified 0.05 grid then gets slot 2 even at votes 4
        t, i = k4.rsplit("_", 1)
        dup = {"attempt_1": nv[t][int(i)]["attempt_1"], "attempt_2": nv[t][int(i)]["attempt_1"]}
        self.assertTrue(ev(k4, [(tr(k4), False, 0.99)], dup)["deploy"])

    def test_g1_verdict_exact_edges(self):
        def m(rho=1.4, lb=1.1, h=18, prec=0.6, h75=None, g75=2e6, lost=0, complete=True, outs=48,
              code=None, direct=None):
            al = {"tasks": 43, "outputs": outs, "rho": rho, "rho_lb80": lb, "H_deploy": h,
                  "H_deploy_75k": h if h75 is None else h75, "gen_75k": g75}
            cb = {"outputs": 25, "H_deploy": 3, "gen": 1.4e6, "rho": 1.0, "rho_it1": 1.0, "rho_it1_lb80": 0.5}
            cb.update(code or {})
            db = {"rho": 1.0}
            db.update(direct or {})
            return {"complete": complete, "buckets": {"all": al, "code": cb, "direct": db}, "precision": prec,
                    "sandbox_crashes": lost, "displacement_per_verified_output": None}
        V = lambda x: S.g1_verdict(x)["g1"]  # noqa: E731
        cases = [
            (dict(rho=1.25, lb=1.0, h=15, prec=0.5), "HYBRID-GO"),             # every GO bound exactly at the edge
            (dict(rho=1.25 - 1e-12, lb=1.0, h=15, prec=0.5), "KILL"),
            (dict(rho=1.25, lb=1.0 - 1e-12, h=15, prec=0.5), "KILL"),
            (dict(rho=1.25, lb=1.0, h=14, prec=0.5), "KILL"),
            (dict(rho=1.25, lb=1.0, h=15, prec=0.5 - 1e-12), "KILL"),
            (dict(rho=1.25, lb=1.0, h=15, prec=0.5, lost=1), "KILL"),
            (dict(rho=1.25, lb=1.0, h=15, prec=None), "KILL"),
            (dict(rho=1.0, lb=0.8, h=13, prec=0.6, code={"rho": 1.5, "H_deploy": 6, "gen": 1.6e6}), "MARGINAL"),
            (dict(rho=1.0 - 1e-12, lb=0.8, h=13, prec=0.6, code={"rho": 1.5, "H_deploy": 6, "gen": 1.6e6}), "KILL"),
            (dict(rho=1.1, lb=0.8, h=12, prec=0.6, code={"rho": 1.5, "H_deploy": 6, "gen": 1.6e6}), "KILL"),
            (dict(rho=1.1, lb=0.8, h=13, prec=0.6, code={"rho": 1.5 - 1e-12, "H_deploy": 6, "gen": 1.6e6}), "KILL"),
            (dict(rho=1.1, lb=0.8, h=13, prec=0.6, code={"rho": 1.2, "H_deploy": 6, "gen": 1.6e6},
                  direct={"rho": 1.5}), "MARGINAL"),
            (dict(rho=1.1, lb=0.8, h=13, prec=0.6, code={"rho": 1.6, "H_deploy": 5, "gen": 1.6e6}), "KILL"),
            (dict(rho=1.1, lb=0.8, h=13, prec=0.6, code={"rho": 1.6, "H_deploy": 6, "gen": 1.6e6 + 1}), "KILL"),
            (dict(rho=0.5, lb=0.3, h=27, prec=0.6, h75=27, g75=3.2e6), "GOLD-ALIVE"),
            (dict(rho=3, lb=2, h=27, prec=0.6, h75=26, g75=3.2e6), "HYBRID-GO"),
            (dict(rho=3, lb=2, h=27, prec=0.6, h75=27, g75=3.2e6 + 1), "HYBRID-GO"),
            (dict(rho=3, lb=2, h=27, prec=0.6 - 1e-12, h75=27, g75=3.2e6), "HYBRID-GO"),
            (dict(rho=3, lb=2, h=27, prec=0.6, h75=27, g75=3.2e6, lost=1), "KILL"),
            (dict(outs=47), "INCOMPLETE"), (dict(complete=False), "INCOMPLETE"),
        ]
        for kw, want in cases:
            x = m(**kw)
            self.assertEqual(V(x), want, kw)
            if want != "INCOMPLETE":
                self.assertEqual(ref_verdict(x)[0], want, kw)
        # v8 code route (C3.2, C3.3), with its exact edges
        for code, want in (({"rho_it1": 1.25, "rho_it1_lb80": 1.0}, True),
                           ({"rho_it1": 1.25 - 1e-12, "rho_it1_lb80": 1.0}, False),
                           ({"rho_it1": 1.25, "rho_it1_lb80": 1.0 - 1e-12}, False)):
            r = S.g1_verdict(m(rho=0.8, lb=0.5, h=10, code=code))
            self.assertEqual((r["g1"], r["v8_code_route"]), ("KILL", want), code)
            self.assertEqual(r["track"], "continue" if want else "stop")
        self.assertFalse(S.g1_verdict(m(rho=0.8, h=10, lost=1, code={"rho_it1": 2, "rho_it1_lb80": 2}))["v8_code_route"])
        # every check is machine-readable
        for c in S.g1_verdict(m())["checks"]:
            self.assertEqual(set(c), {"group", "check", "value", "op", "threshold", "pass"})
        # gold precedence: GOLD-ALIVE wins although rho < 1.0 (H counted within 75K; see report)
        if V(m(rho=0.5, lb=0.3, h=27, h75=27, g75=3.2e6)) == "GOLD-ALIVE":
            finding("G1 precedence: GOLD-ALIVE is tested before KILL, so H_deploy >= 27 within 75K/task wins even "
                    "with overall rho < 1.0 (possible when chains run far past 75K tokens or prefill is heavy). The "
                    "plan's table does not order the rows; confirm before EXP-1.")
        if V(m(rho=1.4, lb=1.1, h=14, prec=0.6, code={"rho": 1.6, "H_deploy": 6, "gen": 1.5e6})) == "MARGINAL":
            finding("G1 gap: rho >= 1.25 but H_deploy 13-14 (or precision < 0.5, lb80 < 1.0, a lost result) is "
                    "not covered by the plan's table (MARGINAL there is 1.0 <= rho < 1.25). The scorer applies the "
                    "MARGINAL bucket rule to it; confirm this reading before EXP-1.")

    def test_bootstrap_properties(self):
        rows = [(1, 10.0, 1, 20.0)] * 30            # identical rows: every resample gives the point estimate
        b = S.bootstrap(rows, 500, 1)
        self.assertAlmostEqual(b["lb80"], 2.0)
        self.assertAlmostEqual(b["lb90"], 2.0)
        rnd = random.Random(3)
        rows = [(rnd.randint(0, 2), rnd.uniform(1e4, 9e4), rnd.randint(0, 1), rnd.uniform(1e4, 9e4)) for _ in range(43)]
        b = S.bootstrap(rows, 4000, S.BOOT_SEED)
        self.assertLessEqual(b["lb90"], b["lb80"])
        self.assertLessEqual(b["lb80"], b["median"])
        self.assertLessEqual(b["median"], b["ub80"])
        self.assertEqual(b, S.bootstrap(rows, 4000, S.BOOT_SEED))
        point = S.rho_value(*(sum(r[j] for r in rows) for j in range(4)))
        self.assertLess(abs(b["median"] - point) / point, 0.15)

    # ---------------------------------------------------------------- scorer on synthetic results files
    def mirror(self, scale: float, adjust: int = 0) -> tuple[Synth, float]:
        """Harness verified-right exactly where G2c was right; task DET = G2c task DET / scale (no prefill)."""
        syn = Synth()
        base = data("base")
        for t in syn.tasks:
            bdet = sum(base["outputs"][k]["det"] for k in syn.keys_of(t))
            syn.cost(t, [(int(bdet / scale), 0)])
        t0 = syn.tasks[0]
        syn.cost(t0, [(syn.recs[t0]["tokens"] + adjust, 0)])
        syn.outputs({k: "right" for k in syn.keys if base["outputs"][k]["correct"]})
        D = sum(r["tokens"] for r in syn.recs.values())
        B = sum(base["outputs"][k]["det"] for k in syn.keys)
        return syn, (15 / D) / (15 / B)

    def score(self, syn, name, **kw):
        p = syn.write(os.path.join(self.tmp, name))
        s = S.score(score_ns(p, **kw))
        g1, v8 = ref_verdict(s)
        self.assertEqual(s["verdict"]["g1"], g1, (name, s["buckets"]["all"]))
        self.assertEqual(s["verdict"]["v8_code_route"], v8, name)
        return s

    def test_scorer_rho_edges_hybrid_go(self):
        syn, rho = self.mirror(1.25)
        self.assertGreaterEqual(rho, 1.25)
        s = self.score(syn, "go_edge_above.jsonl")
        al = s["buckets"]["all"]
        self.assertEqual((al["H_at1"], al["H_at2"], al["H_deploy"]), (15, 15, 15))
        self.assertAlmostEqual(al["rho"], rho, places=12)
        self.assertGreaterEqual(al["rho_lb80"], 1.0)
        self.assertEqual(s["precision"], 1.0)
        self.assertEqual(s["verdict"]["g1"], "HYBRID-GO")
        # bucket rho uses the bucket's own G2c baseline; rho_vs_overall_baseline uses 15/3.067M
        for b in ("code", "direct"):
            x = s["buckets"][b]
            self.assertAlmostEqual(x["rho"], (x["H_deploy"] / x["det"]) / (x["base_correct"] / x["base_det"]), places=9)
            self.assertAlmostEqual(x["rho_vs_overall_baseline"], (x["H_deploy"] / x["det"]) / (
                15 / data("base")["totals"]["all"]["det"]), places=6)
        self.assertEqual((s["buckets"]["code"]["outputs"], s["buckets"]["code"]["base_correct"]), (25, 3))
        self.assertEqual((s["buckets"]["direct"]["outputs"], s["buckets"]["direct"]["base_correct"]), (23, 12))
        need = 3  # a few tokens more and rho falls below 1.25
        while True:
            syn2, rho2 = self.mirror(1.25, need)
            if rho2 < 1.25:
                break
            need += 3
        s2 = self.score(syn2, "go_edge_below.jsonl")
        self.assertLess(s2["buckets"]["all"]["rho"], 1.25)
        self.assertNotEqual(s2["verdict"]["g1"], "HYBRID-GO")
        print("\n[score] GO edge: +%d tokens moves rho %.10f -> %.10f, verdict %s -> %s"
              % (need, rho, rho2, s["verdict"]["g1"], s2["verdict"]["g1"]))

    def test_scorer_kill_rho_edge(self):
        syn, rho = self.mirror(1.0)
        s = self.score(syn, "kill_above.jsonl")
        chk = {c["check"]: c["pass"] for c in s["verdict"]["checks"]}
        self.assertFalse(chk["rho < kill_rho"])
        need = 3
        while True:
            syn2, rho2 = self.mirror(1.0, need)
            if rho2 < 1.0:
                break
            need += 3
        s2 = self.score(syn2, "kill_below.jsonl")
        chk2 = {c["check"]: c["pass"] for c in s2["verdict"]["checks"]}
        self.assertTrue(chk2["rho < kill_rho"])
        self.assertEqual(s2["verdict"]["g1"], "KILL")

    def counts_scenario(self, n_code: int, n_direct: int, n_wrong: int = 0, tokens_per_task: int = 1000,
                        code_gen: int | None = None, lost: int = 0):
        syn = Synth()
        ck = [k for k in syn.keys if syn.bucket(k) == "code"]
        dk = [k for k in syn.keys if syn.bucket(k) == "direct"]
        cats = {k: "right" for k in ck[:n_code] + dk[:n_direct]}
        rest = [k for k in ck[n_code:] + dk[n_direct:]]
        for k in rest[:n_wrong]:
            cats[k] = "wrong"
        code_tasks = [t for t in syn.tasks if t in syn.code]
        for t in syn.tasks:
            syn.cost(t, [(tokens_per_task, 0)])
        if code_gen is not None:
            each = code_gen // len(code_tasks)
            for j, t in enumerate(code_tasks):
                syn.cost(t, [(each + (code_gen - each * len(code_tasks) if j == 0 else 0), 0)])
        syn.outputs(cats)
        if lost:
            syn.recs[syn.tasks[0]]["sandbox_crashes"] = lost
        return syn

    def test_scorer_h_edges(self):
        s = self.score(self.counts_scenario(6, 6), "h12.jsonl")
        self.assertEqual((s["buckets"]["all"]["H_deploy"], s["verdict"]["g1"]), (12, "KILL"))
        s = self.score(self.counts_scenario(6, 7), "h13.jsonl")
        self.assertEqual((s["buckets"]["all"]["H_deploy"], s["verdict"]["g1"]), (13, "MARGINAL"))
        self.assertEqual(sorted(s["verdict"]["ship_buckets"]), ["code", "direct"])
        s = self.score(self.counts_scenario(6, 8), "h14.jsonl")
        self.assertEqual((s["buckets"]["all"]["H_deploy"], s["verdict"]["g1"]), (14, "MARGINAL"))
        s = self.score(self.counts_scenario(6, 9), "h15.jsonl")
        self.assertEqual((s["buckets"]["all"]["H_deploy"], s["verdict"]["g1"]), (15, "HYBRID-GO"))
        s = self.score(self.counts_scenario(5, 8), "h13_code5.jsonl")
        self.assertEqual((s["buckets"]["code"]["H_deploy"], s["verdict"]["g1"]), (5, "KILL"))

    def test_scorer_precision_and_lost_gates(self):
        s = self.score(self.counts_scenario(6, 9, n_wrong=15), "prec50.jsonl")
        self.assertEqual((s["precision"], s["verdict"]["g1"]), (0.5, "HYBRID-GO"))
        s = self.score(self.counts_scenario(6, 9, n_wrong=16), "prec48.jsonl")
        self.assertLess(s["precision"], 0.5)
        self.assertNotEqual(s["verdict"]["g1"], "HYBRID-GO")
        s = self.score(self.counts_scenario(6, 9, lost=1), "lost.jsonl")
        self.assertNotEqual(s["verdict"]["g1"], "HYBRID-GO")
        self.assertFalse(s["verdict"]["v8_code_route"])

    def test_scorer_marginal_code_gate_at_1_6m(self):
        # overall rho in [1, 1.25): code 6/25 at exactly 1.6M generated, direct 9/23 at 1.2M
        def build(code_gen, n_code=6):
            syn = Synth()
            ck = [k for k in syn.keys if syn.bucket(k) == "code"]
            dk = [k for k in syn.keys if syn.bucket(k) == "direct"]
            ct = [t for t in syn.tasks if t in syn.code]
            dt = [t for t in syn.tasks if t not in syn.code]
            for j, t in enumerate(ct):
                e = code_gen // len(ct)
                syn.cost(t, [(e + (code_gen - e * len(ct) if j == 0 else 0), 0)])
            for j, t in enumerate(dt):
                e = 1_200_000 // len(dt)
                syn.cost(t, [(e + (1_200_000 - e * len(dt) if j == 0 else 0), 0)])
            syn.outputs({k: "right" for k in ck[:n_code] + dk[:9]})
            return syn
        s = self.score(build(1_600_000), "marg_edge.jsonl")
        x = s["buckets"]
        self.assertEqual((x["code"]["gen"], x["code"]["H_deploy"]), (1_600_000, 6))
        self.assertTrue(1.0 <= x["all"]["rho"] < 1.25, x["all"]["rho"])
        self.assertEqual((s["verdict"]["g1"], s["verdict"]["ship_buckets"]), ("MARGINAL", ["code"]))
        s = self.score(build(1_600_001), "marg_over.jsonl")
        self.assertEqual(s["verdict"]["g1"], "KILL")

    def test_scorer_gold_edges_75k(self):
        def build(last_gen=50_000, n_right=27, n_wrong=18, late=False):
            syn = Synth()
            for j, t in enumerate(syn.tasks):
                syn.cost(t, [(75_000 if j else last_gen, 0)])
            cats = {}
            for j, k in enumerate(syn.keys):
                cats[k] = "right" if j < n_right else "wrong" if j < n_right + n_wrong else "none"
            syn.outputs(cats, cum=75_000)
            if late:   # one right output's program was written at the 75,001st token of its task
                k = next(k for k in syn.keys[:n_right] if len(syn.keys_of(syn.base["outputs"][k]["task"])) == 1
                         and syn.base["outputs"][k]["task"] != syn.tasks[0])
                t = syn.base["outputs"][k]["task"]
                syn.cost(t, [(75_000, 0), (1, 0)])         # 75,001 tokens: gen_75k is unchanged
                for c in syn.recs[t]["candidates"]:
                    c["cum_tokens"], c["iteration"] = 75_001, 2
            return syn
        s = self.score(build(), "gold_edge.jsonl")
        al = s["buckets"]["all"]
        self.assertEqual((al["H_deploy_75k"], al["gen_75k"], s["precision"]), (27, 3_200_000, 0.6))
        self.assertEqual(s["verdict"]["g1"], "GOLD-ALIVE")
        s = self.score(build(50_001), "gold_tok.jsonl")
        self.assertEqual(s["buckets"]["all"]["gen_75k"], 3_200_001)
        self.assertEqual(s["verdict"]["g1"], "HYBRID-GO")
        s = self.score(build(late=True), "gold_late.jsonl")
        self.assertEqual((s["buckets"]["all"]["H_deploy"], s["buckets"]["all"]["H_deploy_75k"]), (27, 26))
        self.assertEqual(s["verdict"]["g1"], "HYBRID-GO")
        s = self.score(build(n_wrong=19), "gold_prec.jsonl")
        self.assertLess(s["precision"], 0.6)
        self.assertEqual(s["verdict"]["g1"], "HYBRID-GO")

    def test_scorer_iteration1_and_prefill_accounting(self):
        syn = Synth()
        for t in syn.tasks:
            syn.cost(t, [(20_000, 10_000), (30_000, 50_000)])
        keys = syn.keys
        syn.outputs({k: "right" for k in keys[:10]}, it=1)
        syn.outputs({k: "right" for k in keys[10:20]}, it=2)
        s = self.score(syn, "it1.jsonl")
        al = s["buckets"]["all"]
        self.assertEqual((al["H_deploy"], al["H_deploy_it1"]), (20, 10))
        self.assertEqual(al["gen"], 43 * 50_000)
        self.assertAlmostEqual(al["det"], 43 * (50_000 + 0.17 * 60_000))
        self.assertAlmostEqual(al["det_it1"], 43 * (20_000 + 0.17 * 10_000))
        B = sum(o["det"] for o in data("base")["outputs"].values())   # totals.all.det is rounded to 0.1
        self.assertAlmostEqual(al["rho"], (20 / al["det"]) / (15 / B), places=9)
        self.assertAlmostEqual(al["rho_it1"], (10 / al["det_it1"]) / (15 / B), places=9)

    def test_scorer_cli_refusals_and_pilot_records(self):
        syn = self.mirror(2.0)[0]
        p = syn.write(os.path.join(self.tmp, "cli.jsonl"))
        out = os.path.join(self.tmp, "cli.score.json")
        r = run_cli([SCORER, "--results", p, "--challenges", CH, "--solutions", SOL, "--nvarc", NVARC, "--votes",
                     VOTES, "--boot", "1000", "--out", out])
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("G1 VERDICT: HYBRID-GO", r.stdout)
        self.assertIn("pairing b6f77b65_0", r.stdout)
        self.assertEqual(json.load(open(out))["verdict"]["g1"], "HYBRID-GO")
        # the combined eval2 copy is refused (b6f77b65 has 2 tests there, 3 in the rehearsal copy)
        r = run_cli([SCORER, "--results", p, "--challenges", COMBINED_CH, "--solutions", SOL, "--nvarc", NVARC,
                     "--votes", VOTES, "--boot", "200", "--out", out])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("b6f77b65", r.stdout + r.stderr)
        # partial results: refused without the flag, INCOMPLETE with it
        part = Synth()
        part.tasks = part.tasks[:10]
        pp = part.write(os.path.join(self.tmp, "part.jsonl"))
        with self.assertRaises(SystemExit):
            S.score(score_ns(pp))
        self.assertEqual(S.score(score_ns(pp, allow_partial=True))["verdict"]["g1"], "INCOMPLETE")
        # pilot records are ignored unless --include-pilot
        for rec in syn.recs.values():
            rec["pilot"] = True
        pl = syn.write(os.path.join(self.tmp, "pilot.jsonl"))
        s = S.score(score_ns(pl, allow_partial=True))
        self.assertEqual((s["tasks_scored"], s["verdict"]["g1"]), (0, "INCOMPLETE"))
        self.assertEqual(S.score(score_ns(pl, include_pilot=True))["verdict"]["g1"], "HYBRID-GO")
        # header sha1 is not cross-checked by the scorer (only test counts are)
        hdr = os.path.join(self.tmp, "hdr.jsonl")
        lines = open(p, encoding="utf-8").read().splitlines()
        lines[0] = json.dumps({"type": "header", "challenges_sha1": "0" * 40})
        open(hdr, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        if S.score(score_ns(hdr))["verdict"]["g1"] == "HYBRID-GO":
            finding("scorer: the results header's challenges_sha1 is not compared with --challenges; only per-task "
                    "test counts are. On the 43 tasks that is enough (b6f77b65 is the only task that differs "
                    "between the two eval2 copies, and its count differs), so this is a hardening note only.")


# ============================================================================ V06 mock end to end on 3 real tasks
A_T, B_T, C_T = "291dc1e1", "e3721c99", "f931b4a8"


class V06MockE2E(_Tmp):
    """291dc1e1 (direct, small): wrong program -> HTTP 400 (no retry) -> two code blocks, the last right.
    e3721c99 (code, 30x30, 2 tests, large): wrong return type -> syntax error -> wrong cells -> right.
    f931b4a8 (direct, 2 tests): over-long trace -> forced commit with a re-opened fence, right on train but raising
    on test 2 -> stream dropped mid-way (retried) then an unterminated fence with the right program."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ch, sol = data("ch"), data("sol")
        cls.P = P = {}
        P["A1"] = lookup_program(ch[A_T], sol[A_T], wrong=[(0, 0, 0), (0, 1, 1), (2, 3, 2)], marker="A1")
        P["A3draft"] = "def transform(grid):\n    return grid  # A3 draft\n"
        P["A3"] = lookup_program(ch[A_T], sol[A_T], marker="A3")
        P["B1"] = "# B1 wrong type\ndef transform(grid):\n    return [[0.5 for _ in row] for row in grid]\n"
        P["B2"] = "# B2 SYNTAXMARK\ndef transform(grid)\n    return grid\n"
        P["B3"] = lookup_program(ch[B_T], sol[B_T], marker="B3",
                                 wrong=[(0, 4, 3), (0, 4, 4), (0, 4, 5), (0, 10, 0)] + [(1, 7, c) for c in range(10)])
        P["B4"] = lookup_program(ch[B_T], sol[B_T], marker="B4")
        P["C1"] = lookup_program(ch[C_T], sol[C_T], fail_tests=[1], marker="C1")
        P["C2"] = lookup_program(ch[C_T], sol[C_T], marker="C2")
        sc = {"tasks": {
            A_T: {"think": [{"text": natural("Blocks are stacked.", P["A1"])},
                            {"status": 400, "message": "This model's maximum context length is 81920 tokens."},
                            {"text": natural("Fix the cells.", None, "Draft:\n```python\n" + P["A3draft"]
                                             + "```\nFinal:\n```python\n" + P["A3"] + "\n```<|im_end|>")}]},
            B_T: {"think": [{"text": natural("Fill regions.", P["B1"])}, {"text": natural("Retry.", P["B2"])},
                            {"text": natural("Lookup.", P["B3"])}, {"text": natural("Exact.", P["B4"])}]},
            C_T: {"think": [{"filler": True}, {"drop": 1, "text": natural("Second try.", P["C2"], close=False)}],
                  "force": [{"text": "```python\n" + P["C1"] + "\n```"}]}}}
        cls.mock = Mock(cls.tmp)
        cls.mock.load(sc)
        cls.out = os.path.join(cls.tmp, "e2e.jsonl")
        cls.reqlog = os.path.join(cls.tmp, "e2e.requests.jsonl")
        cls.metrics = os.path.join(cls.tmp, "e2e.metrics.jsonl")
        cls.t0 = time.time()
        cls.r = run_cli(eval_args(cls.mock, cls.out, cls.reqlog, "--tasks", ",".join((A_T, B_T, C_T)),
                                  "--concurrency", "3", "--metrics-out", cls.metrics, "--metrics-interval", "0.5"),
                        env_extra={"ARC_SANDBOX_TOTAL_S": "8"})
        cls.elapsed = time.time() - cls.t0
        cls.mrecs = cls.mock.records()
        cls.mstats = cls.mock.stats()
        cls.mock.stop()
        cls.recs = task_recs(cls.out) if os.path.exists(cls.out) else {}
        cls.reqs = read_jsonl(cls.reqlog)

    def prompts(self, task, kind="think"):
        return [q["prompt"] for q in sorted(self.mrecs, key=lambda q: q["id"])
                if q["task"] == task and q["kind"] == kind and q["status"] == 200]

    def test_01_run_finished(self):
        self.assertEqual(self.r.returncode, 0, self.r.stdout[-3000:] + self.r.stderr[-3000:])
        self.assertEqual(sorted(self.recs), sorted((A_T, B_T, C_T)))
        self.assertEqual(self.mstats["violations"], 0)
        print("\n[e2e] eval wall %.1f s" % self.elapsed)

    def test_02_task_A_wrong_then_http400_then_right(self):
        a = self.recs[A_T]
        self.assertEqual([c["verified"] for c in a["candidates"]], [False, True])
        self.assertEqual([c["iteration"] for c in a["candidates"]], [1, 3])
        self.assertEqual(a["errors"], 1)
        self.assertIn("HTTP 400", a["iters"][1]["error"])
        self.assertEqual(a["top1_correct"], [True])
        self.assertEqual(a["candidates"][1]["code"], self.P["A3"].strip())      # the LAST code block was used
        self.assertEqual(a["candidates"][1]["test_grids"], data("sol")[A_T])
        att = [q for q in self.mrecs if q["task"] == A_T and q["status"] == 400]
        self.assertEqual(len(att), 1)                                           # a 400 is not retried
        # the iteration-3 prompt carries iteration 1's program and its exact full-grid diff
        p3 = self.prompts(A_T)[-1]
        self.assertIn("<attempt_1>\n```python\n" + self.P["A1"].strip() + "\n```", p3)
        self.assertNotIn("<attempt_2>", p3)
        tr = data("ch")[A_T]["train"]
        pred = copy.deepcopy(tr[0]["output"])
        pred[0][0], pred[1][1] = (pred[0][0] + 1) % 10, (pred[1][1] + 1) % 10
        rows = "\n".join(" ".join(str(p) if p == t else "%d/%d" % (p, t) for p, t in zip(pr, trr))
                         for pr, trr in zip(pred, tr[0]["output"]))
        n0 = len(pred) * len(pred[0])
        self.assertIn("Example 1: 2 of %d cells wrong (accuracy %.2f). Cells shown as prediction/expected where they "
                      "differ:\n```\n%s\n```" % (n0, 1 - 2 / n0, rows), p3)
        self.assertIn("Example 2: correct.", p3)
        n2 = len(tr[2]["output"]) * len(tr[2]["output"][0])
        score = (1 - 2 / n0 + 1 + 1 - 1 / n2 + 1) / 4
        self.assertIn("<score>%.2f</score>" % score, p3)
        self.assertAlmostEqual(a["candidates"][0]["score"], round(score, 4))

    def test_03_task_B_types_syntax_compact_K2(self):
        b = self.recs[B_T]
        self.assertEqual([it["sandbox"] for it in b["iters"]], ["ok", "load_error", "ok", "ok"])
        self.assertEqual([c["verified"] for c in b["candidates"]], [False, False, False, True])
        self.assertEqual(b["top2_correct"], [True, True])
        self.assertEqual(b["candidates"][-1]["test_grids"], data("sol")[B_T])
        self.assertTrue(all(it["compact"] for it in b["iters"][1:]))
        p = self.prompts(B_T)
        self.assertEqual(len(p), 4)
        self.assertIn("ints 0-9, got 0.5", p[1])
        self.assertIn("SyntaxError", p[2])
        p4 = p[3]
        self.assertEqual(p4.count("<attempt_"), 2)                             # K = 2 on a >400-cell task
        self.assertIn("# B1 wrong type", p4)
        self.assertIn("# lookup program B3", p4)
        self.assertNotIn("SYNTAXMARK", p4)                                       # the 3rd program was dropped
        self.assertLess(p4.index("# B1 wrong type"), p4.index("# lookup program B3"))   # worst to best
        tr = data("ch")[B_T]["train"]
        t0, t1 = tr[0]["output"], tr[1]["output"]
        r4 = list(t0[4])
        for c in (3, 4, 5):
            r4[c] = (r4[c] + 1) % 10
        exp4 = "".join(str(x) if x == y else "[%d/%d]" % (x, y) for x, y in zip(r4, t0[4]))
        self.assertIn("row 4: " + exp4, p4)
        y7 = [(v + 1) % 10 if c < 10 else v for c, v in enumerate(t1[7])]
        self.assertIn("row 7: yours %s | expected %s" % ("".join(map(str, y7)), "".join(map(str, t1[7]))), p4)
        blk = p4[p4.index("# lookup program B3"):]
        blk = blk[blk.index("<result>"):blk.index("</result>")]
        self.assertEqual(sorted(set(re.findall(r"^row (\d+):", blk, re.M))), ["10", "4", "7"])  # wrong rows only
        self.assertIn("<score>%.2f</score>" % (((1 - 4 / 900) + (1 - 10 / 900)) / 2), p4)

    def test_04_task_C_forced_testfail_drop_retry_openfence(self):
        c = self.recs[C_T]
        self.assertEqual(c["iters"][0]["mode"], "forced")
        self.assertTrue(c["iters"][0]["compiles"])
        c1, c2 = c["candidates"]
        self.assertFalse(c1["verified"])
        self.assertEqual(c1["score"], 1.0)
        self.assertIsNone(c1["test_grids"][1])
        self.assertTrue(c2["verified"])
        self.assertEqual(c2["test_grids"], data("sol")[C_T])
        self.assertEqual(c["errors"], 0)
        p2 = self.prompts(C_T)[-1]
        self.assertIn("FAILS on the test input(s)", p2)
        self.assertIn("layout not supported", p2)
        f = [q for q in self.mrecs if q["task"] == C_T and q["kind"] == "force"]
        self.assertEqual(len(f), 1)
        self.assertEqual(f[0]["max_tokens"], H.R_CODE_CAP)
        th = [q for q in self.mrecs if q["task"] == C_T and q["kind"] == "think"]
        self.assertEqual([q["status"] for q in th], [200, "drop", 200])
        self.assertEqual(th[0]["max_tokens"], H.R_THINK_CAPS[0] + H.R_CODE_CAP)
        self.assertTrue(f[0]["prompt"] == th[0]["prompt"] + th[0]["text"] + FC)   # stage 2 = prompt+trace+FC
        self.assertLessEqual(th[2]["t_recv"] - th[1]["t_end"], 30)
        self.assertGreaterEqual(th[2]["t_recv"] - th[1]["t_end"], H.HTTP_RETRY_BACKOFF_S[0] - 0.5)

    def test_05_d3_request_log_is_complete_and_exact(self):
        need = {"prompt_sha1", "text", "usage_prompt_tokens", "usage_completion_tokens", "finish_reason", "cap",
                "iteration", "task", "kind", "ts", "t_end", "seconds", "max_tokens", "status", "attempt",
                "prompt_tokens_local", "http_status", "error", "ttft", "run"}
        for q in self.reqs:
            self.assertTrue(need <= set(q), (need - set(q), q.get("kind")))
        # one log record per server-side request attempt, and they agree byte for byte
        self.assertEqual(len(self.reqs), len(self.mrecs))
        by_m = collections.defaultdict(list)
        for q in sorted(self.mrecs, key=lambda q: q["id"]):
            by_m[(q["prompt_sha1"], q["max_tokens"])].append(q)
        by_l = collections.defaultdict(list)
        for q in sorted(self.reqs, key=lambda q: q["ts"]):
            by_l[(q["prompt_sha1"], q["max_tokens"])].append(q)
        self.assertEqual(sorted(by_m), sorted(by_l))
        for k in by_m:
            for mq, lq in zip(by_m[k], by_l[k]):
                self.assertEqual(sha1s(mq["prompt"]), lq["prompt_sha1"])
                self.assertEqual(mq["prompt_tokens"], lq["prompt_tokens_local"])
                if mq["status"] == 200:
                    self.assertEqual(lq["status"], "ok")
                    self.assertEqual(lq["text"], mq["text"])
                    self.assertEqual(lq["usage_prompt_tokens"], mq["prompt_tokens"])
                    self.assertEqual(lq["usage_completion_tokens"], mq["completion_tokens"])
                    self.assertEqual(lq["finish_reason"], mq["finish"])
                    self.assertEqual(lq["usage_source"], "server")
                    self.assertIsNotNone(lq["ttft"])
                    self.assertLessEqual(lq["ttft"], lq["seconds"] + 1e-3)
                else:
                    self.assertEqual(lq["status"], "error")
                    self.assertTrue(lq["error"])
                self.assertLessEqual(lq["ts"], lq["t_end"])
                self.assertAlmostEqual(lq["seconds"], lq["t_end"] - lq["ts"], delta=0.01)
        e400 = [q for q in self.reqs if q.get("http_status") == 400]
        self.assertEqual(len(e400), 1)
        self.assertIn("maximum context length", e400[0]["error"])
        drop = [q for q in self.reqs if q["task"] == C_T and q["status"] == "error"]
        self.assertEqual([q["attempt"] for q in drop], [0])
        # cap / iteration / kind fields
        for q in self.reqs:
            if q["kind"] == "think":
                self.assertEqual(q["max_tokens"], q["cap"] + H.R_CODE_CAP)
                self.assertEqual(q["cap"], H.R_THINK_CAPS[q["iteration"] - 1])
            self.assertIn(q["kind"], ("think", "force_commit", "continue"))
        # task token totals = every attempt the client saw, the dropped (then retried) stream included
        for t, rec in self.recs.items():
            mine = [q for q in self.reqs if q.get("task") == t and not q.get("cached")
                    and q.get("status") in ("ok", "error")]
            gen_ = sum(int(q.get("usage_completion_tokens") or 0) for q in mine)
            pre = sum(int(q.get("usage_prompt_tokens") or q.get("prompt_tokens_local") or 0) for q in mine
                      if q["status"] == "ok" or q.get("ttft") is not None)
            served = sum(q["completion_tokens"] for q in self.mrecs if q["task"] == t and q["status"] == 200)
            self.assertEqual(rec["tokens"], gen_, t)
            self.assertEqual(rec["prompt_tokens"], pre, t)
            self.assertAlmostEqual(rec["det"], gen_ + 0.17 * pre, delta=0.1)
            self.assertEqual(rec["tokens"] - rec["wasted_tokens"], served, t)
        self.assertGreater(self.recs[C_T]["wasted_tokens"], 0)
        ok_c = [q for q in self.reqs if q["task"] == C_T and q["status"] == "ok" and q.get("wasted_tokens")]
        self.assertEqual(sum(q["wasted_tokens"] for q in ok_c), self.recs[C_T]["wasted_tokens"])
        self.assertEqual({r["stop_reason"] for r in self.recs.values()}, {"verified"})
        self.assertTrue(all(H.record_incomplete(r) is None for r in self.recs.values()))

    def test_06_request_body_matches_v5(self):
        src = open(V5_QP, encoding="utf-8").read()
        m = re.search(r"async def stream\(self, prompt, max_tokens, st\):\s*body = (\{.*?\})\n", src, re.S)
        self.assertIsNotNone(m)
        v5 = eval(m.group(1), {"__builtins__": {}, "prompt": "P", "max_tokens": 0})  # dict literal, read-only v5
        got = [q["params"] for q in self.mrecs if q["status"] == 200][0]
        for k, v in v5.items():
            if k in ("prompt", "max_tokens"):
                continue
            self.assertEqual(got.get(k), v, k)
        self.assertEqual(set(got) | {"prompt"}, set(v5), "extra/missing request fields vs v5")

    def test_07_metrics_poller_and_scoring(self):
        ms = read_jsonl(self.metrics)
        self.assertGreaterEqual(len(ms), 2)
        okm = [x for x in ms if x.get("ok")]
        self.assertTrue(okm)
        keys = set(okm[-1]["m"])
        self.assertTrue(keys and all(k.startswith("vllm:") for k in keys), keys)
        self.assertFalse([k for k in keys if "_bucket" in k or "_created" in k])
        s = S.score(score_ns(self.out, allow_partial=True, metrics=self.metrics))
        al = s["buckets"]["all"]
        self.assertEqual(s["outputs_scored"], 4)              # 291dc1e1_0, e3721c99_0/_1, f931b4a8_1
        # it1: only 291dc1e1's near miss (unverified, train score 0.99, right test grid) deploys, at 2 NVARC votes
        self.assertEqual((al["H_at1"], al["H_at2"], al["H_deploy"], al["H_deploy_it1"]), (4, 4, 4, 1))
        self.assertEqual((s["buckets"]["code"]["H_deploy"], s["buckets"]["direct"]["H_deploy"]), (2, 2))
        self.assertEqual(s["verdict"]["g1"], "INCOMPLETE")
        self.assertEqual(s["precision"], 1.0)
        tot = sum(self.recs[t]["tokens"] for t in self.recs)
        self.assertEqual(al["gen"], tot)
        self.assertIn("samples", s["engine"])

    def test_08_resume_skips_finished_tasks_without_a_request(self):
        out, reqlog = os.path.join(self.tmp, "resume.jsonl"), os.path.join(self.tmp, "resume.requests.jsonl")
        shutil.copy(self.out, out)
        shutil.copy(self.reqlog, reqlog)
        n_req = len(read_jsonl(reqlog))
        # the mock is stopped: any request would fail, so a clean exit proves nothing was sent
        r = run_cli(eval_args(self.mock, out, reqlog, "--tasks", ",".join((A_T, B_T, C_T)), "--concurrency", "3",
                              "--resume", "--server-wait", "0"))
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertIn("3 finished tasks skipped", r.stdout)
        hdrs = [x for x in read_jsonl(out) if x.get("type") == "header"]
        self.assertEqual(hdrs[-1]["resume_skipped"], sorted((A_T, B_T, C_T)))
        self.assertEqual(len([x for x in read_jsonl(out) if x.get("type") == "task"]), 3)
        self.assertEqual(len(read_jsonl(reqlog)), n_req)
        self.assertEqual(sorted(H.finished_tasks(out, dict(json.loads(json.dumps(
            {k: hdrs[-1][k] for k in ("mode", "caps", "budget", "max_iters", "ctx_limit", "challenges_sha1")}))))),
            sorted((A_T, B_T, C_T)))


# ============================================================================ V07 phase B replay from the log
X_T, Y_T, Z_T, W_T = "89565ca0", "dbff022c", "7b5033c1", "a6f40cea"
T1, T2, T3 = 1024, 2048, 16384


class V07ReplayPhaseB(_Tmp):
    """X: natural trace with 3000 thinking tokens -> forced at T1/T2, natural at T3. Y: </think> after 500 tokens
    and 3000 tokens of prose before the code -> continued at T1/T2, natural at T3. Z: the run's own cap cut it
    (filler 14336 tokens) -> forced at T1/T2, its real stage 2 re-used at T3. W: a short wrong program -> natural
    at every T; a tampered sha1 for W -> error records for W only."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ch, sol = data("ch"), data("sol")
        cls.code = {t: lookup_program(ch[t], sol[t], marker=t) for t in (X_T, Y_T, Z_T)}
        think_x = natural(" ok" * 3000, cls.code[X_T])
        think_y = " ok" * 500 + "\n</think>\n\n" + " ok" * 3000 + "\n```python\n" + cls.code[Y_T] + "\n```"
        run_sc = {"tasks": {X_T: {"think": [{"text": think_x}]}, Y_T: {"think": [{"text": think_y}]},
                            Z_T: {"think": [{"filler": True}], "force": [{"text": cls.code[Z_T] + "\n```"}]},
                            W_T: {"think": [{"text": natural("identity", IDENTITY)}]}}}
        cls.mock = Mock(cls.tmp)
        cls.mock.load(run_sc)
        cls.out = os.path.join(cls.tmp, "run.jsonl")
        cls.reqlog = os.path.join(cls.tmp, "run.requests.jsonl")
        tasks = ",".join((X_T, Y_T, Z_T, W_T))
        cls.r_run = run_cli(eval_args(cls.mock, cls.out, cls.reqlog, "--tasks", tasks, "--caps", "8192",
                                      "--concurrency", "4"))
        rep_sc = {"tasks": {X_T: {"force": [{"text": cls.code[X_T] + "\n```"}]},
                            Y_T: {"continue": [{"text": "\n```python\n" + cls.code[Y_T] + "\n```"}]},
                            Z_T: {"force": [{"text": "```python\n" + cls.code[Z_T] + "\n```"}]}}}
        cls.mock.load(rep_sc)
        cls.rout = os.path.join(cls.tmp, "replay.jsonl")
        cls.r_rep = run_cli([HARNESS, "--replay", "--base-url", cls.mock.url, "--template", TEMPLATE, "--challenges",
                             CH, "--solutions", SOL, "--requests-log", cls.reqlog, "--replay-caps",
                             "%d,%d,%d" % (T1, T2, T3), "--replay-out", cls.rout, "--concurrency", "6"])
        cls.rep_mrecs = cls.mock.records()
        # tampered log: W's iteration-1 prompt sha1 changed
        cls.mock.load(rep_sc)
        tl = os.path.join(cls.tmp, "tampered.requests.jsonl")
        with open(tl, "w", encoding="utf-8") as f:
            for q in read_jsonl(cls.reqlog):
                if q["task"] == W_T:
                    q["prompt_sha1"] = "0" * 40
                f.write(json.dumps(q) + "\n")
        cls.tout = os.path.join(cls.tmp, "replay_tampered.jsonl")
        cls.r_tam = run_cli([HARNESS, "--replay", "--base-url", cls.mock.url, "--template", TEMPLATE,
                             "--challenges", CH, "--solutions", SOL, "--requests-log", tl, "--replay-caps",
                             "%d,%d" % (T1, T3), "--replay-out", cls.tout])
        cls.mock.stop()

    def rp(self, path=None):
        return {(x["task"], x["cap"]): x for x in read_jsonl(path or self.rout) if x.get("type") == "replay"}

    def test_01_runs_ok(self):
        self.assertEqual(self.r_run.returncode, 0, self.r_run.stdout[-2000:] + self.r_run.stderr[-2000:])
        self.assertEqual(self.r_rep.returncode, 0, self.r_rep.stdout[-2000:] + self.r_rep.stderr[-2000:])
        self.assertEqual(len(self.rp()), 12)
        self.assertFalse([x for x in self.rp().values() if x.get("error")])

    def test_02_kinds_and_results(self):
        R = self.rp()
        kinds = {k: v["kind"] for k, v in R.items()}
        self.assertEqual([kinds[(X_T, T)] for T in (T1, T2, T3)], ["replay-forced", "replay-forced", "natural"])
        self.assertEqual([kinds[(Y_T, T)] for T in (T1, T2, T3)], ["replay-continued", "replay-continued", "natural"])
        self.assertEqual([kinds[(Z_T, T)] for T in (T1, T2, T3)], ["replay-forced", "replay-forced", "reuse"])
        self.assertEqual({kinds[(W_T, T)] for T in (T1, T2, T3)}, {"natural"})
        for t in (X_T, Y_T, Z_T):
            for T in (T1, T2, T3):
                self.assertTrue(R[(t, T)]["candidate"]["verified"], (t, T))
                self.assertEqual(R[(t, T)]["correct"], [True], (t, T))
        self.assertFalse(R[(W_T, T1)]["candidate"]["verified"])
        for T in (T1, T2, T3):
            self.assertEqual(R[(X_T, T)]["equiv_think_cap"], T - H.R_CODE_CAP)

    def test_03_replay_requests_are_the_exact_truncations(self):
        tk, render, ch = data("tk"), data("render"), data("ch")
        log = {q["task"]: q for q in read_jsonl(self.reqlog) if q["kind"] == "think" and q["status"] == "ok"}
        self.assertEqual(len(self.rep_mrecs), 6)          # X, Y, Z at T1 and T2; natural / reuse send nothing
        got = {(q["task"], q["prompt_sha1"]): q for q in self.rep_mrecs}
        R = self.rp()
        for t in (X_T, Y_T, Z_T):
            prompt = H.refine_prompt(ch[t], [], render)
            self.assertEqual(sha1s(prompt), log[t]["prompt_sha1"])
            ids = tk.encode(log[t]["text"])
            for T in (T1, T2):
                part = tk.decode(ids[:T])
                exp = prompt + part + (FC if "</think>" not in part else "")
                q = got.get((t, sha1s(exp)))
                self.assertIsNotNone(q, (t, T))
                self.assertEqual(q["max_tokens"], H.R_CODE_CAP)
                r = R[(t, T)]
                self.assertEqual(r["tokens"], T + q["completion_tokens"])
                self.assertEqual(r["prompt_tokens"], log[t]["usage_prompt_tokens"] + q["prompt_tokens"])
                self.assertAlmostEqual(r["det"], r["tokens"] + 0.17 * r["prompt_tokens"], delta=0.1)
        # reuse: Z at T3 = its real trace + its real stage 2, no new request
        s2 = [q for q in read_jsonl(self.reqlog) if q["task"] == Z_T and q["kind"] == "force_commit"][0]
        self.assertEqual(R[(Z_T, T3)]["tokens"], log[Z_T]["usage_completion_tokens"] + s2["usage_completion_tokens"])
        self.assertEqual(R[(X_T, T3)]["tokens"], log[X_T]["usage_completion_tokens"])

    def test_04_tampered_sha1_fails_only_that_task(self):
        self.assertEqual(self.r_tam.returncode, 0, self.r_tam.stderr[-2000:])
        R = self.rp(self.tout)
        for T in (T1, T3):
            self.assertIn("sha1", R[(W_T, T)].get("error", ""))
            for t in (X_T, Y_T, Z_T):
                self.assertNotIn("error", R[(t, T)])

    def test_05_scorer_replay_table(self):
        s = S.score(score_ns(self.out, allow_partial=True, replay=self.rout))
        for T in (T1, T2, T3):
            row = s["replay"][T]
            self.assertEqual((row["all"]["H_deploy"], row["all"]["verified"], row["all"]["errors"]), (3, 3, 0))
            self.assertEqual(row["equiv_think_cap"], T - H.R_CODE_CAP)
        self.assertEqual(s["replay"][T1]["code"]["H_deploy"], 1)       # 89565ca0 is the code-routed one


# ============================================================================ V08 concurrency (D4)
class V08Concurrency(_Tmp):
    def test_cli_24_in_flight_and_no_overshoot(self):
        ch = data("ch")
        tasks = sorted(ch)[:30]
        m = Mock(self.tmp, "conc")
        try:
            m.load({"delay": 3.0, "log_prompts": False})
            out, rl = os.path.join(self.tmp, "conc.jsonl"), os.path.join(self.tmp, "conc.req.jsonl")
            t0 = time.time()
            r = run_cli(eval_args(m, out, rl, "--tasks", ",".join(tasks), "--concurrency", "24"))
            el = time.time() - t0
            st = m.stats()
        finally:
            m.stop()
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertEqual(st["max_inflight"], 24, "server saw %d requests at once" % st["max_inflight"])
        mi = re.search(r'"max_inflight_requests": (\d+)', r.stdout)
        self.assertEqual(int(mi.group(1)), 24)
        recs = task_recs(out)
        self.assertEqual(len(recs), 30)
        self.assertEqual(sum(1 for x in recs.values() if x.get("any_verified")), 30)
        print("\n[conc] 30 tasks, concurrency 24, 3 s per request: %.1f s wall, server max in flight %d"
              % (el, st["max_inflight"]))

    def test_inprocess_24_in_flight_with_default_executor_blocked_and_sandbox_busy(self):
        m = Mock(self.tmp, "conc2")
        try:
            m.load({"delay": 2.0, "log_prompts": False, "tasks": {"?": {"think": [{"text": "ok</think>\n\nx"}]}}})
            tk = data("tk")

            async def main():
                loop = asyncio.get_running_loop()
                loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
                blocker = loop.run_in_executor(None, time.sleep, 7)        # the default executor is now stuck
                busy = [asyncio.ensure_future(H.run_in(H.sandbox_executor(), H.run_program_ex,
                                                       "import time\ndef transform(g):\n    time.sleep(3)\n"
                                                       "    return g\n", [[[1]]], total_s=20))
                        for _ in range(H.SANDBOX_WORKERS)]
                await asyncio.sleep(0.3)
                async with H.HttpGen(m.url, "qwen38", 24, os.path.join(self.tmp, "c2.req.jsonl"), tk) as gen:
                    t0 = time.time()
                    res = await asyncio.gather(*(gen("request %d" % i, 8, meta={"task": "x", "iteration": 1,
                                                                               "kind": "think"}) for i in range(24)))
                    el = time.time() - t0
                    mx = gen.max_inflight
                sb = await asyncio.gather(*busy)
                await blocker
                return res, el, mx, sb
            res, el, mx, sb = asyncio.run(main())
            st = m.stats()
        finally:
            m.stop()
        self.assertEqual(len(res), 24)
        self.assertTrue(all(r.finish == "stop" for r in res))
        self.assertEqual(st["max_inflight"], 24)
        self.assertEqual(mx, 24)
        self.assertLess(el, 6.0, "requests waited for a blocked executor (%.1f s)" % el)
        self.assertTrue(all(s[1]["kind"] == "ok" for s in sb))

    def test_retry_on_503_and_429_but_not_400(self):
        m = Mock(self.tmp, "retry")
        try:
            m.load({"tasks": {"?": {"think": [{"fail_status": 503, "fail_times": 2, "text": "a</think>\n\nb"},
                                              {"fail_status": 429, "fail_times": 1, "text": "c</think>\n\nd"},
                                              {"status": 400}, {"fail_status": 503, "fail_times": 9, "text": "x"}]}}})
            log = os.path.join(self.tmp, "retry.req.jsonl")

            async def main():
                out = []
                async with H.HttpGen(m.url, "qwen38", 4, log, data("tk"), backoff=(0.05, 0.05, 0.05)) as gen:
                    for i in range(4):
                        try:
                            out.append(await gen("p%d" % i, 8, meta={"kind": "think"}))
                        except H.GenError as e:
                            out.append(e)
                return out
            out = asyncio.run(main())
        finally:
            m.stop()
        self.assertEqual(out[0].text, "a</think>\n\nb")
        self.assertEqual(out[1].text, "c</think>\n\nd")
        self.assertIsInstance(out[2], H.GenError)
        self.assertEqual(out[2].status, 400)
        self.assertIsInstance(out[3], H.GenError)
        recs = read_jsonl(log)
        att = collections.Counter(r["prompt_sha1"] for r in recs)
        self.assertEqual([att[sha1s("p%d" % i)] for i in range(4)], [3, 2, 1, 3])


# ============================================================================ V09 pilot gate (C5 step 4)
class V09PilotGate(_Tmp):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.mock = Mock(cls.tmp, "pilot")
        cls.code10 = [t for t in data("ordered") if t in set(data("code"))][:10]

    @classmethod
    def tearDownClass(cls):
        cls.mock.stop()
        super().tearDownClass()

    def pilot(self, name, sc, n=10, env=None, extra=()):
        self.mock.load(sc)
        out = os.path.join(self.tmp, name + ".jsonl")
        r = run_cli(eval_args(self.mock, out, os.path.join(self.tmp, name + ".req.jsonl"), "--task-list", ORDERED,
                              "--code-tasks", CODE_LIST, "--pilot", str(n), "--concurrency", "10", "--caps", "16384",
                              *extra), env_extra=env)
        rep_p = os.path.splitext(out)[0] + ".pilot_gate.json"
        rep = json.load(open(rep_p)) if os.path.exists(rep_p) else None
        return r, rep

    def failing(self, rep):
        return sorted(c["check"] for c in rep["checks"] if not c["pass"])

    def test_pass_with_the_first_10_code_tasks(self):
        r, rep = self.pilot("pass", {})
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        self.assertTrue(rep["pass"])
        self.assertEqual(rep["tasks"], self.code10)                      # ordered list order, code tasks only
        self.assertEqual(rep["iterations"], 10)
        self.assertIn("PASS", r.stdout)

    def test_code_block_rate_edge_90_percent(self):
        sc = {"tasks": {self.code10[0]: {"think": [{"text": "no code\n</think>\n\n[[1]]"}]}}}
        r, rep = self.pilot("cb9", sc)
        self.assertEqual(r.returncode, 0, self.failing(rep))              # 9/10 = 0.90 passes (>=)
        sc["tasks"][self.code10[1]] = {"think": [{"text": "no code\n</think>\n\n[[1]]"}]}
        r, rep = self.pilot("cb8", sc)
        self.assertEqual(r.returncode, 3)
        self.assertEqual(self.failing(rep), ["code-block rate (iterations)"])

    def test_forced_compile_rate_edge_80_percent(self):
        def sc(n_bad):
            t = {}
            for j, tid in enumerate(self.code10[:5]):
                t[tid] = {"think": [{"filler": True}],
                          "force": [{"text": ("def transform(g)\n    return g\n```" if j < n_bad else IDENTITY + "```")}]}
            return {"tasks": t}
        r, rep = self.pilot("fc80", sc(1))
        self.assertEqual(rep["forced_commits"], 5)
        self.assertEqual(r.returncode, 0, self.failing(rep))              # 4/5 = 0.80 passes
        r, rep = self.pilot("fc60", sc(2))
        self.assertEqual(r.returncode, 3)
        self.assertEqual(self.failing(rep), ["forced-commit code compiles"])

    def test_no_verified_program(self):
        r, rep = self.pilot("nover", {"default": {"think": "identity"}})
        self.assertEqual(r.returncode, 3)
        self.assertEqual(self.failing(rep), ["verified programs"])
        self.assertIn("FAIL", r.stdout)

    def test_sandbox_crash(self):
        bad = os.path.join(self.tmp, "no_such_python.exe")
        r, rep = self.pilot("sbx", {}, n=3, env={"ARC_SANDBOX_PYTHON": bad})
        self.assertEqual(r.returncode, 3, r.stdout[-1500:])
        self.assertIn("sandbox crashes", self.failing(rep))
        self.assertIn("numpy is not importable", r.stdout)

    def test_gate_report_edges_directly(self):
        def recs(n_code, n_it, forced_ok, forced_n, ver, crashes=0):
            its = [{"iteration": 1, "has_code": i < n_code, "mode": "natural"} for i in range(n_it)]
            for j in range(forced_n):
                its[j]["mode"] = "forced"
                its[j]["compiles"] = j < forced_ok
            return [{"task": "t", "iters": its, "candidates": [{"verified": True}] * ver, "sandbox_crashes": crashes}]
        G = H.gate_report
        self.assertTrue(G(recs(9, 10, 0, 0, 1), [])["pass"])
        self.assertFalse(G(recs(8, 9, 0, 0, 1), [])["pass"])                 # 0.889
        self.assertTrue(G(recs(10, 10, 4, 5, 1), [])["pass"])
        self.assertFalse(G(recs(10, 10, 3, 4, 1), [])["pass"])               # 0.75
        self.assertFalse(G(recs(10, 10, 0, 0, 0), [])["pass"])
        self.assertFalse(G(recs(10, 10, 0, 0, 1, crashes=1), [])["pass"])
        self.assertTrue(G(recs(10, 10, 0, 0, 1), [])["pass"])               # n/a forced commits pass
        rep = G(recs(10, 10, 0, 0, 1), [{"status": "error"}])
        self.assertTrue(rep["pass"] and rep["warnings"])                     # HTTP errors warn in the pilot profile
        self.assertFalse(G(recs(10, 10, 0, 0, 1), [{"status": "error"}], "g0")["pass"])


# ============================================================================ V10 runbook and server config
class V11ServerWait(unittest.TestCase):
    """HttpGen against an in-process aiohttp server: health-wait rounds, ServerDown, wasted-token charging on a
    retried success, and the wasted fields served back by --resume's completion cache."""

    def serve(self, plan, health=(200,), **kw):
        """plan: per call to /v1/completions, one of "500", "400", "drop" (text then the stream ends without a
        finish_reason) or "ok"; the last entry repeats. health: /health statuses in order, the last repeats."""
        from aiohttp import web
        calls, hcalls = [], []

        def ev(d):
            return ("data: " + json.dumps(d) + "\n\n").encode()

        async def completions(req):
            await req.json()
            act = plan[min(len(calls), len(plan) - 1)]
            calls.append(act)
            if act in ("500", "400"):
                return web.Response(status=int(act), text="boom")
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            await resp.write(ev({"choices": [{"text": "abc"}]}))
            if act == "drop":
                await resp.write(ev({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 5}}))
                return resp
            await resp.write(ev({"choices": [{"text": "def", "finish_reason": "stop"}]}))
            await resp.write(ev({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}))
            await resp.write(b"data: [DONE]\n\n")
            return resp

        async def health_h(req):
            s = health[min(len(hcalls), len(health) - 1)]
            hcalls.append(s)
            return web.Response(status=s, text="ok")

        async def main():
            app = web.Application()
            app.router.add_post("/v1/completions", completions)
            app.router.add_get("/health", health_h)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            try:
                opts = dict(retries=1, backoff=(0.01,), health_interval=0.02)
                opts.update(kw)
                async with H.HttpGen("http://127.0.0.1:%d/v1" % port, "m", **opts) as g:
                    try:
                        res = await g("hello", 50, {"prompt_tokens": 3, "task": "t"})
                    except H.GenError as e:
                        res = e
                    return res, calls, hcalls, dict(g.stats), g.waiting
            finally:
                await runner.cleanup()
        return asyncio.run(main())

    def test_retried_drop_is_charged_as_wasted(self):
        r, calls, hcalls, _, _ = self.serve(["drop", "ok"])
        self.assertIsInstance(r, H.GenResult)
        self.assertEqual((r.text, r.n_tokens, r.prompt_tokens), ("abcdef", 7, 11))
        self.assertEqual((r.wasted_tokens, r.wasted_prompt_tokens), (5, 11))
        self.assertEqual((calls, hcalls), (["drop", "ok"], []))

    def test_health_wait_then_resend_succeeds(self):
        r, calls, hcalls, stats, waiting = self.serve(["500", "500", "ok"], health=(503, 200), server_wait=5)
        self.assertIsInstance(r, H.GenResult)
        self.assertEqual(calls, ["500", "500", "ok"])
        self.assertEqual(hcalls, [503, 200])
        self.assertEqual((stats["server_wait"], stats["server_wait_ok"], waiting), (1, 1, 0))
        self.assertEqual((r.wasted_tokens, r.wasted_prompt_tokens), (0, 0))   # a 500 generated nothing

    def test_server_that_stays_down_raises_ServerDown(self):
        r, calls, hcalls, _, waiting = self.serve(["500"], health=(503,), server_wait=0.1)
        self.assertIsInstance(r, H.ServerDown)
        self.assertTrue(H.infra_error(r))
        self.assertEqual((r.status, len(calls), waiting), (500, 2, 0))
        self.assertGreaterEqual(len(hcalls), 1)

    def test_request_specific_5xx_gives_up_after_the_rounds(self):
        r, calls, hcalls, _, _ = self.serve(["500"], health=(200,), server_wait=5, wait_rounds=2)
        self.assertIsInstance(r, H.GenError)
        self.assertNotIsInstance(r, H.ServerDown)
        self.assertEqual((r.status, len(calls), len(hcalls)), (500, 4, 1))

    def test_4xx_and_no_wait_mode(self):
        r, calls, hcalls, _, _ = self.serve(["400"], server_wait=5)
        self.assertEqual((type(r), r.status, calls, hcalls), (H.GenError, 400, ["400"], []))
        self.assertFalse(H.infra_error(r))
        r, calls, hcalls, _, _ = self.serve(["500"], server_wait=0)   # the class default: one round, no /health
        self.assertEqual((type(r), r.status, len(calls), hcalls), (H.GenError, 500, 2, []))

    def test_dropped_partial_prompt_is_charged_when_every_retry_fails(self):
        r, calls, _, _, _ = self.serve(["drop"])
        self.assertIsInstance(r, H.GenError)
        self.assertEqual((r.partial_tokens, r.partial_prompt_tokens, len(calls)), (10, 22, 2))

    def test_resume_cache_serves_wasted_fields(self):
        d = tempfile.mkdtemp(prefix="verify_V11_")
        try:
            log = os.path.join(d, "req.jsonl")
            sha = hashlib.sha1("hello".encode("utf-8")).hexdigest()
            with open(log, "w", encoding="utf-8") as f:
                f.write(json.dumps({"status": "ok", "prompt_sha1": sha, "max_tokens": 50, "text": "abcdef",
                                    "finish_reason": "stop", "usage_prompt_tokens": 11, "usage_completion_tokens": 7,
                                    "wasted_tokens": 5, "wasted_prompt_tokens": 11}) + "\n")

            async def main():
                async with H.HttpGen("http://127.0.0.1:9/v1", "m", cache=H.CompletionCache(log)) as g:
                    return await g("hello", 50, {"prompt_tokens": 3})
            r = asyncio.run(main())
            self.assertTrue(r.cached)
            self.assertEqual((r.n_tokens, r.wasted_tokens, r.wasted_prompt_tokens), (7, 5, 11))
        finally:
            shutil.rmtree(d, ignore_errors=True)


class V12ResumeAndIncomplete(unittest.TestCase):
    """record_incomplete / finished_tasks (--resume skip rule) and the scorer refusing unfinished tasks."""
    CFG = {"mode": "R", "caps": [32768, 24576], "budget": 110000, "max_iters": None, "ctx_limit": 81904,
           "challenges_sha1": "abc"}

    def test_record_incomplete(self):
        R = H.record_incomplete
        self.assertIsNone(R({"stop_reason": "verified", "iters": [{"error": "http: HTTP 400: x", "infra_lost": False}]}))
        self.assertIsNone(R({"stop_reason": "budget"}))
        self.assertEqual(R({"error": "boom"}), "task_error")
        self.assertEqual(R({"incomplete": "server", "stop_reason": "server"}), "server")
        self.assertEqual(R({"stop_reason": "deadline"}), "deadline")
        self.assertEqual(R({"iters": [{"error": "http: HTTP 500: boom"}]}), "lost_iteration")   # old record format
        self.assertIsNone(R({"iters": [{"error": "http: HTTP 400: bad"}]}))

    def test_finished_tasks(self):
        d = tempfile.mkdtemp(prefix="verify_V12_")
        try:
            p = os.path.join(d, "out.jsonl")
            other = dict(self.CFG, budget=50000)
            lines = [
                {"type": "header", "run": "A", **self.CFG, "pilot": 0},
                {"type": "task", "run": "A", "task": "t1", "stop_reason": "verified"},
                {"type": "task", "run": "A", "task": "t2", "stop_reason": "server", "incomplete": "server"},
                {"type": "task", "run": "A", "task": "t5", "stop_reason": "max_iters"},
                {"type": "header", "run": "B", **other, "pilot": 0},
                {"type": "task", "run": "B", "task": "t3", "stop_reason": "verified"},       # other config
                {"type": "header", "run": "P", **dict(self.CFG, max_iters=1), "pilot": 10},
                {"type": "task", "run": "P", "task": "t4", "stop_reason": "max_iters", "pilot": True},
                {"type": "header", "run": "C", **self.CFG, "pilot": 0},
                {"type": "task", "run": "C", "task": "t5", "stop_reason": "deadline"},       # later, unfinished
                {"type": "task", "run": "C", "task": "t2", "stop_reason": "verified"},       # later, finished
            ]
            with open(p, "w", encoding="utf-8") as f:
                f.write("".join(json.dumps(x) + "\n" for x in lines) + '{"type": "task", "run": "C", "ta')
            self.assertEqual(sorted(H.finished_tasks(p, self.CFG)), ["t1", "t2"])
            self.assertEqual(sorted(H.finished_tasks(p, other)), ["t3"])
            self.assertEqual(H.finished_tasks(os.path.join(d, "none.jsonl"), self.CFG), {})
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_scorer_refuses_server_stopped_tasks(self):
        d = tempfile.mkdtemp(prefix="verify_V12s_")
        try:
            syn = Synth()
            t = sorted(syn.recs)[0]
            syn.recs[t]["stop_reason"], syn.recs[t]["incomplete"] = "server", "server"
            p = syn.write(os.path.join(d, "srv.jsonl"))
            with self.assertRaises(SystemExit) as cm:
                S.score(score_ns(p))
            self.assertIn("server", str(cm.exception))
            s = S.score(score_ns(p, allow_partial=True))
            self.assertEqual((s["complete"], s["incomplete_tasks"], s["verdict"]["g1"]),
                             (False, {t: "server"}, "INCOMPLETE"))
            self.assertEqual(s["tasks_scored"], 42)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class V10Runbook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = open(RUNBOOK, encoding="utf-8").read()
        blocks = re.findall(r"```bash\n(.*?)```", cls.md, re.S)
        cls.cmds = []
        for b in blocks:
            b = b.replace("\\\n", " ")
            cls.cmds += [ln.strip() for ln in b.splitlines() if ln.strip()]

    @staticmethod
    def flags_of(script):
        r = run_cli([script, "--help"])
        return set(re.findall(r"(--[a-z][a-z0-9-]*)", r.stdout))

    def test_every_flag_exists(self):
        vars_ = {}
        for c in self.cmds:
            m = re.match(r'^(COMMON|SC)="(.*)"', c)
            if m:
                vars_[m.group(1)] = m.group(2)
        hf, sf = self.flags_of(HARNESS), self.flags_of(SCORER)
        mf = {"--port", "--challenges", "--tokenizer", "--inject-errors", "--max-model-len", "--delay",
              "--chunk-delay", "--host"}
        n = 0
        for c in self.cmds:
            c2 = c.replace("$COMMON", vars_.get("COMMON", "")).replace("$SC", vars_.get("SC", ""))
            for script, allowed in (("arc_code_harness.py", hf), ("exp1_score.py", sf), ("mock_vllm_server.py", mf)):
                if script in c2 and not c2.startswith("scp"):
                    used = set(re.findall(r"\s(--[a-z][a-z0-9-]*)", c2.split(script, 1)[1]))
                    self.assertFalse(used - allowed, (script, used - allowed, c2[:200]))
                    n += 1
        self.assertGreaterEqual(n, 10)

    def test_checksums_match_the_local_files(self):
        table = dict(re.findall(r"\| (\S+\.(?:json|txt)) \| ([0-9a-f]{40}) \|", self.md))
        paths = {"ev2_ch.json": CH, "ev2_sol.json": SOL, "nvarc_submission.json": NVARC,
                 "route_feats_eval2.json": VOTES, "meas_g2c_tasks_ordered.txt": ORDERED,
                 "meas_g2c_tasks_routed_code.txt": CODE_LIST, "g2c_baseline_per_output.json": BASELINE}
        self.assertEqual(set(table), set(paths))
        for f, h in table.items():
            self.assertEqual(sha1f(paths[f]), h, f)
        m = re.search(r"expect ([0-9a-f]{40})\s+chat_template\.jinja\s*\n#\s+([0-9a-f]{40})\s+tokenizer\.json", self.md)
        self.assertIsNotNone(m)
        self.assertEqual((sha1f(TEMPLATE), sha1f(TOKJSON)), (m.group(1), m.group(2)))

    def test_kit_contains_every_file_the_commands_use(self):
        scp = next(c for c in self.cmds if c.startswith("scp"))
        kit = {os.path.basename(x) for x in scp.split() if "/" in x and not x.startswith("$BOX")}
        used = set(re.findall(r"\$K/([A-Za-z0-9_.]+)", "\n".join(self.cmds)))
        self.assertFalse(used - kit, used - kit)
        for x in scp.split():   # every kit source exists on the laptop
            if x.startswith("$R/") or x.startswith("$P/"):
                path = x.replace("$P/", "$R/work_2026-10-24/gold/duck_harness/port/").replace("$R/", ROOT + "/")
                self.assertTrue(os.path.exists(path), path)

    def test_server_commands_match_v5(self):
        src = open(V5_QP, encoding="utf-8").read()
        v5 = dict(re.findall(r'"(--[a-z-]+)", (?:"([^"]*)"|str\(args\.\w+\))', src))
        self.assertIn("--tensor-parallel-size", v5)
        serves = [c for c in self.cmds if " serve " in c]
        self.assertEqual(len(serves), 2)
        l4, h100 = serves

        def opts(c):
            toks = re.findall(r"(--[a-z-]+)(?:\s+('[^']*'|[^\s-][^\s]*))?", c)
            return {k: v.strip("'") for k, v in toks}
        o4, oh = opts(l4), opts(h100)
        for k, want in (("--tensor-parallel-size", "4"), ("--kv-cache-dtype", "fp8"),
                        ("--attention-backend", "TRITON_ATTN"), ("--max-model-len", "81920"),
                        ("--max-num-seqs", "24"), ("--gpu-memory-utilization", "0.94"),
                        ("--reasoning-parser", "qwen3"), ("--served-model-name", "qwen38")):
            self.assertEqual(o4.get(k), want, k)
            if v5.get(k):
                self.assertEqual(v5[k], want, "v5 " + k)
        self.assertEqual(json.loads(o4["--speculative-config"]),
                         {"method": "mtp", "num_speculative_tokens": 2, "attention_backend": "TRITON_ATTN"})
        self.assertIn("--language-model-only", o4)
        self.assertEqual((oh.get("--tensor-parallel-size"), oh.get("--kv-cache-dtype"), oh.get("--max-model-len"),
                          oh.get("--max-num-seqs")), ("1", "fp8", "81920", "24"))
        self.assertNotIn("--attention-backend", oh)
        self.assertEqual(json.loads(oh["--speculative-config"]), {"method": "mtp", "num_speculative_tokens": 2})
        for c in serves:
            self.assertNotIn("--enable-prefix-caching", c)
            self.assertNotIn("--max-num-batched-tokens", c)
        flat = src.replace(" ", "")
        for opt, val in (("--max-model-len", "81920"), ("--concurrency", "24"), ("--gpu-mem", "0.94"), ("--nspec", "2")):
            self.assertRegex(flat, re.escape('"%s",type=' % opt) + r"\w+,default=" + re.escape(val) + r"[,)]", opt)
        self.assertIn("VLLM_ATTENTION_BACKEND=TRITON_ATTN", self.md)
        self.assertIn("VLLM_USE_FLASHINFER_SAMPLER=0", self.md)

    def test_metrics_poller_cli(self):
        tmp = tempfile.mkdtemp(prefix="verify_metrics_")
        m = Mock(tmp, "met")
        try:
            out = os.path.join(tmp, "m.jsonl")
            r = run_cli([HARNESS, "--metrics", "--base-url", m.url, "--metrics-out", out, "--metrics-interval", "0.4",
                         "--metrics-duration", "1.5"], timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr[-1000:])
            ms = read_jsonl(out)
            self.assertGreaterEqual(len(ms), 3)
            self.assertTrue(all(x["ok"] for x in ms))
            self.assertEqual(set(ms[0]["m"]), {k for k in ms[0]["m"] if k.startswith("vllm:")})
            self.assertFalse([k for k in ms[0]["m"] if "_bucket" in k or "_created" in k])
            self.assertIn('vllm:num_requests_running{engine="0",model_name="qwen38"}', ms[0]["m"])
        finally:
            m.stop()
        out2 = os.path.join(tmp, "down.jsonl")
        r = run_cli([HARNESS, "--metrics", "--base-url", "http://127.0.0.1:%d/v1" % free_port(), "--metrics-out", out2,
                     "--metrics-interval", "0.3", "--metrics-duration", "0.8"], timeout=60)
        self.assertEqual(r.returncode, 0)
        self.assertTrue(read_jsonl(out2) and not any(x["ok"] for x in read_jsonl(out2)))
        shutil.rmtree(tmp, ignore_errors=True)


def tearDownModule():
    if FINDINGS:
        print("\n" + "=" * 100 + "\nFINDINGS (%d)\n" % len(FINDINGS) + "\n".join(" - " + f for f in FINDINGS))


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve_main(sys.argv[1:])
    else:
        import warnings
        sys.warnoptions.append("ignore::ResourceWarning")   # keeps unittest from re-enabling them
        warnings.simplefilter("ignore", ResourceWarning)
        unittest.main(verbosity=2)
