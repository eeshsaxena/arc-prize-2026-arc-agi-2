"""ARC-AGI-2 code-verify harness for Qwen3.8-27B behind an OpenAI-compatible vLLM server (reference port).

Built 2026-10-24 from the downloaded sources in ../repos (read, not executed):
  * Mode R ("refine", stateless): Poetiq loop (poetiq-ai/poetiq-arc-agi-solver, MIT, arc_agi/solve_coding.py):
    every iteration is ONE fresh single-turn request = problem + up to K best earlier programs with execution
    feedback; stop at the first program that reproduces every train pair. Needs no prefix caching.
  * Mode A ("agent", multi-turn tools): NVIDIA Nemotron-SFT-ARC-AGI-v1 agent protocol (tools arc_python_executor /
    commit_solution, "Round k/R" budget messages; HF dataset card + traces) + pivotools stateful REPL
    (gutfeeling/arc-agi-2-submission, MIT) + Tufa Duck tool-call recovery (Tufalabs/duck-harness).
    Needs vLLM --enable-prefix-caching (mamba "align" mode) or SGLang --mamba-radix-cache-strategy extra_buffer,
    otherwise every turn re-prefills the whole history.
Both modes share one sandbox (run_program), one feedback builder (Poetiq diff format) and one attempt merger.

EXP-1 pre-flight changes (2026-10-24 afternoon; GOLD_TRACK_PLAN "Critic review" C2 D1-D5, D7 and C5 step 4):
  D3  every request is logged to JSONL (--requests-log): prompt sha1, raw completion text, usage.prompt_tokens,
      usage.completion_tokens, finish_reason, cap, iteration, task, kind, timing. `--replay` runs EXP-1 phase B
      (iteration-1 traces truncated at 8K/16K/24K + FORCE_COMMIT_CODE) from that log alone.
  D4  aiohttp streaming client (as qwen_phase.Runner.stream): no thread per request, no hidden cap; the sandbox has
      its own ThreadPoolExecutor(16) and token counting its own small executor (nothing uses asyncio's default one).
  D5  tasks with train outputs above 400 cells get compact digit-row diffs (wrong rows only) and K=2 kept programs;
      every iteration is clamped so prompt + think cap + 12288 <= 81904 tokens, counted with the real tokenizer on
      the chat-templated prompt (feedback is shrunk first, the cap only after); the forced-commit / continuation
      stage is clamped like qwen_phase.Runner.commit().
  D7  per-iteration try/except: HTTP errors are retried (2x, backoff) and then cost only that iteration; sandbox
      failures are counted and skipped; one task failing never stops the run.
  sandbox: python -I in a fresh temp dir per call, request/result through files (no pipes, so forked children
      cannot hold the result open), fd-level stdout/stderr -> /dev/null, RLIMIT_AS 4 GB / CPU 35 s / FSIZE 1 MB /
      NOFILE 64 / CORE 0, nice 10, a soft socket block, `unshare -n` (root) or `unshare -rn` when the box allows
      it, SIGALRM 5 s per input, 30 s wall, process-group SIGKILL after every call.
  --pilot N (C5 step 4 gate), --metrics (vLLM /metrics poller), --sandbox-test (pre-flight 1.10 item 2), --resume
      (re-uses logged completions, so the pilot and a crashed run cost nothing twice).
  D1/D2 (H@1, H@2, H_deploy with the real NVARC grids, rho with a bootstrap bound, the pre-registered G1 verdict)
      are in exp1_score.py next to this file.

Review fixes (2026-10-24 evening, before the first EXP-1 token):
  * server outages: a retryable failure that survives the retries polls <server>/health (every --health-interval s,
    up to --server-wait s) and re-sends the SAME request; if the server never recovers (ServerDown) or any non-4xx
    error persists, the chain stops with stop_reason "server" / incomplete "server" instead of burning its remaining
    iterations on identical prompts. HTTP 4xx (not 429) still costs that iteration only. The scorer refuses a verdict
    while any task has an iteration lost to the server or the generator (exp1_score.py).
  * every task record has stop_reason (verified | budget | deadline | max_iters | no_room | server | prompt_error);
    a --hours deadline stop is incomplete for the scorer and for --resume.
  * --resume skips tasks that are finished in --out (same caps, budget, max_iters, ctx, data); only unfinished ones
    go through the completion cache, so a finished task is never re-run against a non-deterministic sandbox.
  * tokens of failed attempts that are then retried successfully are charged (GenResult.wasted_*), also on resume.
  * the sandbox runs as an unprivileged user (ARC_SANDBOX_USER, default arcsbx) when the harness is root and the
    user exists (setpriv, else Popen(user=)), with RLIMIT_NPROC 256 and oom_score_adj 1000 (the OOM killer takes a
    sandbox before a vLLM process); --sandbox-workers auto sizes the pool to the box's CPUs and free RAM.
  * --replay --results picks exactly the iteration-1 trace that the scored phase-A record used; append-safe JSONL
    writers; SIGTERM / SIGHUP cancel like Ctrl-C; per-iteration progress lines and a 60 s heartbeat with a stall
    warning; the results header records GPUs, CPU/cgroup limits, server max_model_len and the tokenizer sha1.

Generator contract (what a server client must provide):
    async gen(prompt_text: str, max_tokens: int, meta: dict | None = None) -> GenResult
  prompt_text is the fully templated prompt (chat template applied locally, generation prompt ends in "<think>\n");
  GenResult.text is the raw completion (thinking, "</think>", answer); finish is "stop" or "length";
  meta carries task / iteration / kind / cap for the request log. Raise GenError on a failed request.

Self-test (no GPU, no network):  python -I arc_code_harness.py --selftest
Sandbox pre-flight on the box:    python -I arc_code_harness.py --sandbox-test
CPU test suite + mock server:     gold/port_tests/test_port.py, gold/port_tests/mock_vllm_server.py
Measurement (EXP-1): see RUN_EXP1.md for the exact commands.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import collections
import concurrent.futures
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Awaitable, Callable

# ============================================================================ budgets (defaults, tune by MEAS)
TEMPERATURE, TOP_P, TOP_K = 0.6, 0.95, 20       # Qwen3.8 thinking defaults (same as our v5 Qwen phase)
REASONING_EFFORT = "xhigh"                       # medium regresses on v2 (arcprize.org: 42.4 xhigh vs 13.2 medium)

R_THINK_CAPS = (32768, 24576, 24576, 16384)      # Mode R: thinking cap per iteration (iteration 1 largest)
R_CODE_CAP = 6144                                # tokens for the code answer after a forced commit
R_MAX_ITERS = len(R_THINK_CAPS)
R_KEEP_SOLUTIONS = 3                             # Poetiq uses max_solutions=5
R_KEEP_SOLUTIONS_LARGE = 2                       # D5: tasks with train outputs > LARGE_TASK_CELLS keep 2 programs
R_TASK_TOKEN_BUDGET = 110_000                    # per-task generated-token budget for Mode R (plan 1.3 BUDGET)

MAX_MODEL_LEN = 81920                            # v5 server --max-model-len
CTX_SLACK = 16                                   # qwen_phase.Runner: prompt + max_tokens <= max_model_len - 16
CTX_LIMIT = MAX_MODEL_LEN - CTX_SLACK            # 81904
R_COMMIT_RESERVE = 2 * R_CODE_CAP                # 12288: request 1 asks cap + 6144, a forced commit 6144 more
RETOK_SLACK = 64                                 # re-tokenising prompt + trace can differ slightly from the stream
MIN_THINK_CAP = 2048                             # an iteration with less thinking room than this is not sent
STAGE2_MIN_ROOM = 1024                           # Runner.commit(): below this the end of the trace is dropped
LARGE_TASK_CELLS = 400                           # D5 (critic C1 row 14): compact feedback above this output size
DET_PREFILL_WEIGHT = 0.17                        # plan 3.3: one prefilled token ~ 0.17 decode tokens under load

A_MAX_TURNS = 12                                 # Mode A: assistant turns (NVIDIA traces use 5/10/20 rounds)
A_TURN_CAP = 16384                               # max new tokens per assistant turn (think + tool call)
A_TASK_TOKEN_BUDGET = 96_000                     # generated-token budget per task; then a forced submit turn
A_FINAL_CAP = 6144                               # forced final submit turn (thinking off)
A_TOOL_OUTPUT_CHARS = 4000                       # Duck: 1024 tokens ~ 4096 chars; head+tail truncation
A_PY_TIMEOUT_S = 20.0                            # per python call (Duck 30 s, pivotools 120 s)
A_COMPACT_ROOM = A_TURN_CAP + 3072 + 512          # EXP-2b: compact when prompt + this > ctx (a full turn + force_act)

SANDBOX_PER_INPUT_S = float(os.environ.get("ARC_SANDBOX_PER_INPUT_S", 5.0))  # Poetiq timeout_s default 5
SANDBOX_TOTAL_S = float(os.environ.get("ARC_SANDBOX_TOTAL_S", 30.0))          # env overrides: CPU tests only
SANDBOX_MEM_MB = 4096
SANDBOX_CPU_S = 35                               # plan 1.6: RLIMIT_CPU 35 s, FSIZE 1 MB, NOFILE 64 (russcore/Duck)
SANDBOX_FSIZE_MB = 1
SANDBOX_NOFILE = 64
SANDBOX_NICE = 10                                # model code must not starve the vLLM processes
SANDBOX_WORKERS = 16                             # concurrent sandbox processes (plan 1.6 semaphore 16)
SANDBOX_PYTHON = os.environ.get("ARC_SANDBOX_PYTHON", sys.executable)
SANDBOX_USER = os.environ.get("ARC_SANDBOX_USER", "arcsbx")   # unprivileged sandbox user (used when we are root)
SANDBOX_NPROC = 256                              # RLIMIT_NPROC for the sandbox user (per uid, all sandboxes together)
DIFF_FULL_MAX_CELLS = 900                        # show a full pred/expected diff up to 30x30; else mismatched rows

HTTP_RETRIES = 2                                 # D7: a failed request is retried twice, then the iteration is lost
HTTP_RETRY_BACKOFF_S = (5.0, 20.0, 60.0)
HTTP_SOCK_READ_S = 1800                          # same as qwen_phase.main_async (the stream sends every token)
SERVER_WAIT_S = 1800.0                           # --server-wait: how long a request waits for <server>/health
HEALTH_INTERVAL_S = 15.0                         # --health-interval: /health poll period while the server is down
SERVER_WAIT_ROUNDS = 3                           # retry rounds (retries + 1 attempts each) on a healthy server
HEARTBEAT_S = 60.0                               # --heartbeat: progress line period during --eval / --replay
STALL_WARN_S = 300.0                             # warn when requests are in flight but no stream chunk arrived


# ============================================================================ executors (D4)
_EXECUTORS: dict = {}
_EXEC_LOCK = threading.Lock()


def executor(name: str, workers: int) -> concurrent.futures.ThreadPoolExecutor:
    """Named, dedicated thread pools: HTTP never runs in a thread (aiohttp) and the sandbox / tokenizer pools never
    share asyncio's default executor, so neither can queue behind the other (critic D4)."""
    with _EXEC_LOCK:
        ex = _EXECUTORS.get(name)
        if ex is None:
            ex = _EXECUTORS[name] = concurrent.futures.ThreadPoolExecutor(max_workers=workers,
                                                                          thread_name_prefix="arc-" + name)
        return ex


def sandbox_executor():
    return executor("sandbox", SANDBOX_WORKERS)


def token_executor():
    return executor("tokens", 4)


async def run_in(ex, fn, *args, **kw):
    return await asyncio.get_running_loop().run_in_executor(ex, functools.partial(fn, *args, **kw))


def open_append(path: str):
    """Append-mode text file whose next record starts on its own line: a run killed mid-write (SIGKILL, OOM, full
    disk) can leave a partial last line, and a record appended to it would be lost together with it."""
    last = b"\n"
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            if f.tell() > 0:
                f.seek(-1, 2)
                last = f.read(1)
    except OSError:
        pass
    f = open(path, "a", encoding="utf-8")
    if last != b"\n":
        f.write("\n")
        f.flush()
    return f


def run_main(coro) -> int:
    """asyncio.run with SIGTERM / SIGHUP mapped to cancelling the main task (like Ctrl-C), so `kill` of a nohup'd run
    still logs its in-flight requests as cancelled and drains the sandbox pool. Windows: no handlers."""
    async def runner():
        loop = asyncio.get_running_loop()
        me = asyncio.current_task()
        import signal as _sg
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(_sg, name, None)
            if sig is None:
                continue
            try:
                loop.add_signal_handler(sig, me.cancel)
            except (NotImplementedError, RuntimeError, ValueError, AttributeError):
                pass
        try:
            return await coro
        except asyncio.CancelledError:
            print("[harness] stopped by a signal: in-flight requests are logged as cancelled; rerun with --resume",
                  file=sys.stderr, flush=True)
            return 143
    return asyncio.run(runner())


# ============================================================================ token counting (D5)
class Tokens:
    """The real tokenizer (tokenizers.Tokenizer on the model's tokenizer.json): what vLLM counts for a templated
    /v1/completions prompt (Qwen adds no BOS). Thread-safe; loads in ~0.3 s."""
    exact = True

    def __init__(self, path: str):
        from tokenizers import Tokenizer
        self.path = path
        self.tok = Tokenizer.from_file(path)

    def encode(self, text: str) -> list:
        return self.tok.encode(text, add_special_tokens=False).ids

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def decode(self, ids: list) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def truncate(self, text: str, n_tokens: int) -> str:
        ids = self.encode(text)
        return text if len(ids) <= n_tokens else self.decode(ids[:max(0, n_tokens)])


class ApproxTokens:
    """Fallback without a tokenizer (self-test, fakes): one token per character. That over-counts prose ~3-4x and is
    about exact for JSON grid rows, so a clamp computed with it never under-counts. Never used on the box."""
    exact = False
    path = None

    def encode(self, text: str) -> list:
        return list(text)

    def count(self, text: str) -> int:
        return len(text)

    def decode(self, ids: list) -> str:
        return "".join(ids)

    def truncate(self, text: str, n_tokens: int) -> str:
        return text[:max(0, n_tokens)]


APPROX = ApproxTokens()


async def acount(tk, text: str) -> int:
    return await run_in(token_executor(), tk.count, text)


def load_tokens(path: str | None, template: str | None = None, approx: bool = False):
    """Tokens from an explicit tokenizer.json, else the one next to chat_template.jinja; ApproxTokens only if asked."""
    if approx:
        return APPROX
    cands = [path] if path else []
    if template:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(template)), "tokenizer.json"))
    for p in cands:
        if p and os.path.exists(p):
            return Tokens(p)
    raise SystemExit("no tokenizer.json found (tried %s); pass --tokenizer, or --approx-tokens for tests only" % cands)


# ============================================================================ grid text
def grid_json(g: list[list[int]]) -> str:
    """Current hybrid format (qwen_phase.jgrid): one JSON row per line."""
    return "[" + ",\n".join(json.dumps(r) for r in g) + "]"


def grid_spaced(g: list[list[int]]) -> str:
    """Poetiq / pivotools / NVIDIA format: space-separated digits. 0.66x the tokens of grid_json on eval2."""
    return "\n".join(" ".join(str(c) for c in r) for r in g)


GRID_FMT = grid_json


def dims(g) -> str:
    return "%dx%d" % (len(g), len(g[0]) if g else 0)


def problem_text(task: dict, fmt: Callable = None) -> str:
    fmt = fmt or GRID_FMT
    out = ["## Training examples"]
    for i, p in enumerate(task["train"]):
        out.append("### Example %d\nInput (%s):\n%s\nOutput (%s):\n%s"
                   % (i + 1, dims(p["input"]), fmt(p["input"]), dims(p["output"]), fmt(p["output"])))
    out.append("## Test input%s" % ("s" if len(task["test"]) > 1 else ""))
    for i, p in enumerate(task["test"]):
        out.append("### Test %d\nInput (%s):\n%s" % (i + 1, dims(p["input"]), fmt(p["input"])))
    return "\n\n".join(out)


# ============================================================================ prompts
# Mode R solver prompt: Poetiq SOLVER_PROMPT_1 structure, pivotools background paragraph, Arcgentica generalisation
# advice, NVIDIA anti-overfitting rules. One code block out; the harness (not the model) runs the train check.
R_PROMPT = """You are an expert at solving ARC-AGI puzzles by writing Python code.

Each puzzle has a few training examples (input grid -> output grid) and one or more test inputs. Grids are 2D lists of integers 0-9 (colors; the number-to-color mapping is arbitrary), 1x1 to 30x30. The same hidden rule maps every input to its output. Rules feel natural to humans: objects, colors, symmetry, counting small numbers, containment, lines, gravity, copying and recoloring shapes; often several simple rules composed, a rule that depends on a visually clear feature, symbols whose meaning is defined inside the grid, or a step repeated a few times.

Your job: find the rule and implement it as a Python function

    def transform(grid: list[list[int]]) -> list[list[int]]

that maps EVERY training input exactly to its training output and generalizes to the test input(s).

How to work:
1. Study the examples: grid sizes, objects (connected components), colors, positions, what changes and what stays.
2. Form the simplest hypothesis that explains ALL examples. Check it against each example before coding.
3. Write general code: no hardcoded example outputs, no special cases per example, no constants tuned to the training grids (sizes, coordinates, offsets) unless the rule really fixes them. Handle any orientation, size and color the rule implies; the test inputs may be larger or arranged differently.
4. Do not compute or write out the output grids by hand; the program does that. Your code will be executed on all training inputs and checked cell by cell.

Allowed: Python standard library and numpy (import numpy as np). The input is a list of lists; return a list of lists of ints (numpy arrays are accepted).

Answer format (strict): after your reasoning, reply with ONE ```python code block that defines transform (and any helpers and imports it needs). Nothing after the code block.

# Puzzle

{problem}"""

R_FEEDBACK = """

# Earlier attempts

Below are your best earlier programs for this puzzle, from worst to best, each with the result of running it on the training examples (cells shown as prediction/expected where they differ) and a score between 0 (worst) and 1 (best). None of them is fully correct. Study what each gets wrong and write a NEW program that fixes all the issues. If a hypothesis keeps failing in the same way, the rule is probably different: reconsider it from scratch. Follow the answer format above.

{solutions}"""

R_SOLUTION_BLOCK = """<attempt_{k}>
```python
{code}
```
<result>
{feedback}
</result>
<score>{score:.2f}</score>
</attempt_{k}>"""

FORCE_COMMIT_CODE = ("\n\nI am out of thinking time, so I will now write my best transform function.\n</think>\n\n"
                     "```python\n")

# Mode A system prompt: NVIDIA Nemotron-ARC agent system prompt (verbatim rules, tools renamed) + pivotools REPL rules.
A_SYSTEM = """You are an expert at solving ARC-AGI (Abstraction and Reasoning Corpus) puzzles.
Your goal is to analyze the training examples, identify the transformation rule, and implement it as a Python function transform(grid) that produces the correct output for the test input(s).

**Tools:**
- `python`: runs code in a persistent Python session (variables and functions survive between calls). Preloaded: `train` (list of {"input", "output"} grids), `test` (list of {"input"} grids), `np` (numpy), `check(fn)` (runs fn on every training input and prints pass/fail, shape and cell accuracy per example), `show(grid)` (prints a grid compactly), `diff(a, b)` (prints cells as a/b where two grids differ). Grids are lists of lists of ints 0-9. Keep printed output short: print summaries, counts, small crops; never print all grids.
- `submit_transform`: submits a complete, self-contained program defining transform(grid). It is run on all training inputs in a fresh process. It is ACCEPTED only if every training example is reproduced exactly; then the episode ends and its test output is your answer. If it fails you get per-example feedback and can continue.

**Rules:**
- Every response MUST contain exactly one tool call. Pure reasoning without a tool call is rejected.
- Use `python` to test hypotheses on the data instead of computing grids by hand.
- Find the SIMPLEST rule that explains all examples. Do not hardcode training outputs, per-example cases, or constants tuned to the training grids.
- Passing the training examples does not guarantee the test is right: before submitting, check that the rule applies sensibly to the test input(s) (inspect the test output your code produces).
- You have a limited budget of rounds; each tool result tells you how many remain. If stuck, change hypothesis rather than patching special cases."""

A_USER = """Please solve this ARC-AGI puzzle.

{problem}

Start by exploring the data with `python` (e.g. `check` a first hypothesis), then call `submit_transform` when your program reproduces every training example."""

A_TOOLS = [
    {"type": "function", "function": {
        "name": "python",
        "description": ("Execute Python code in a persistent session. Preloaded: train, test, np, check(fn), show(grid), "
                        "diff(a, b). Returns stdout (truncated to ~4000 chars) or the error traceback. The value of a "
                        "final bare expression is printed."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python code to run."}}, "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "submit_transform",
        "description": ("Submit a complete self-contained program defining transform(grid: list[list[int]]) -> "
                        "list[list[int]]. It is run in a fresh process on every training input; accepted only if all "
                        "are reproduced exactly (then its test output is final). Otherwise returns per-example feedback."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Complete Python program with def transform(grid)."}},
            "required": ["code"]}}},
]

A_NUDGE = ("ERROR: You must call one of the available tools (python, submit_transform). Emit exactly one tool call "
           "in the required <tool_call> format.")
A_FINAL = ("Your round budget is exhausted. Call submit_transform now with the best complete transform program you "
           "have, even if it is not perfect.")


# ============================================================================ chat template rendering
def make_renderer(template_path: str) -> Callable[..., str]:
    """Render Qwen3.8 chat_template.jinja exactly like HF apply_chat_template (HF tojson, trim/lstrip blocks)."""
    import jinja2
    import jinja2.ext
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string(open(template_path, encoding="utf-8").read())

    def render(messages, tools=None, enable_thinking=True, reasoning_effort=REASONING_EFFORT, **kw):
        return tmpl.render(messages=messages, tools=tools, add_generation_prompt=True,
                           enable_thinking=enable_thinking, reasoning_effort=reasoning_effort, **kw)
    return render


# ============================================================================ sandbox (fresh process per program)
# The driver gets the request from a file and writes its result to a file (atomically, after every input), so a
# program that forks children cannot keep a pipe open and a crash mid-way keeps the results of earlier inputs.
# fd 0/1/2 point at /dev/null before any model code runs (prints, C-level writes and 1 MB floods vanish).
_DRIVER = r'''
import copy, json, os, signal, sys, traceback
class _Timeout(BaseException):
    pass
def _alarm(signum, frame):
    raise _Timeout()
def _tb(limit=1500):
    # only the program's own frames: driver paths (random temp dirs) would make feedback, and so prompts, differ
    et, ev, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename == "program.py"]
    lines = (["Traceback (most recent call last):\n"] + traceback.format_list(frames)) if frames else []
    return "".join(lines + traceback.format_exception_only(et, ev))[-limit:]
def _emit(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(json.dumps(obj))
    os.replace(path + ".tmp", path)
def _limits(req):
    try:
        import resource
    except ImportError:
        return
    def lim(name, soft, hard=None):
        r = getattr(resource, name, None)
        if r is None:
            return
        hard = soft if hard is None else hard
        try:
            cur = resource.getrlimit(r)[1]
            if cur != resource.RLIM_INFINITY:
                hard = min(hard, cur)
                soft = min(soft, hard)
            resource.setrlimit(r, (soft, hard))
        except Exception:
            pass
    lim("RLIMIT_AS", req["mem_mb"] * 2 ** 20)
    lim("RLIMIT_CPU", req["cpu_s"], req["cpu_s"] + 5)
    lim("RLIMIT_FSIZE", req["fsize_mb"] * 2 ** 20)
    lim("RLIMIT_NOFILE", req["nofile"])
    lim("RLIMIT_CORE", 0)
    if req.get("nproc"):  # only for the dedicated sandbox user: the count is per uid
        lim("RLIMIT_NPROC", req["nproc"])
def _oom_first():
    # raising oom_score_adj needs no privilege: under memory pressure the kernel kills a sandbox, not vLLM
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except Exception:
        pass
def _no_network():
    import socket
    def blocked(*a, **k):
        raise OSError("network access is disabled in the sandbox")
    for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr",
                 "create_server"):
        if hasattr(socket, name):
            setattr(socket, name, blocked)
    for name in ("connect", "connect_ex", "bind", "sendto"):
        try:
            setattr(socket.socket, name, blocked)
        except Exception:
            pass
def _to_grid(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if not isinstance(x, (list, tuple)) or len(x) == 0:
        raise ValueError("transform must return a non-empty 2D list of ints, got %s" % type(x).__name__)
    rows = []
    for r in x:
        if hasattr(r, "tolist"):
            r = r.tolist()
        if not isinstance(r, (list, tuple)) or len(r) == 0:
            raise ValueError("each row of the output must be a non-empty list")
        row = []
        for v in r:
            iv = int(v)
            if iv != v or not 0 <= iv <= 9:
                raise ValueError("output cells must be ints 0-9, got %r" % (v,))
            row.append(iv)
        rows.append(row)
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("ragged output: rows have different lengths")
    if len(rows) > 30 or len(rows[0]) > 30:
        raise ValueError("output %dx%d is larger than 30x30" % (len(rows), len(rows[0])))
    return rows
def main():
    res_path = sys.argv[2]
    out = {"status": "starting", "load_error": None, "results": [], "driver_error": None}
    try:
        with open(sys.argv[1], encoding="utf-8") as f:
            req = json.load(f)
        null = os.open(os.devnull, os.O_RDWR)
        for k in (0, 1, 2):
            os.dup2(null, k)
        if req.get("nice") and hasattr(os, "nice"):
            try:
                os.nice(req["nice"])
            except Exception:
                pass
        _oom_first()
        _limits(req)
        _no_network()
        sys.path.extend(req.get("extra_path") or [])
        out["status"] = "running"
        _emit(res_path, out)
    except BaseException:
        out["driver_error"] = traceback.format_exc()[-1500:]
        _emit(res_path, out)
        os._exit(0)
    alarm = hasattr(signal, "SIGALRM")
    if alarm:
        signal.signal(signal.SIGALRM, _alarm)
    ns = {"__name__": "prog"}
    try:
        if alarm:
            signal.setitimer(signal.ITIMER_REAL, req["per_input_s"])
        try:
            exec(compile(req["code"], "program.py", "exec"), ns)
        finally:
            if alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
        if not callable(ns.get("transform")):
            raise NameError("the program does not define a function named transform")
    except _Timeout:
        out.update(status="done", load_error="Timeout: loading the program took longer than %.0f s"
                   % req["per_input_s"])
        _emit(res_path, out)
        os._exit(0)
    except BaseException:
        out.update(status="done", load_error=_tb())
        _emit(res_path, out)
        os._exit(0)
    try:
        for grid in req["inputs"]:
            res = {"ok": False, "grid": None, "error": None}
            try:
                if alarm:
                    signal.setitimer(signal.ITIMER_REAL, req["per_input_s"])
                try:
                    y = ns["transform"](copy.deepcopy(grid))
                finally:
                    if alarm:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                res["grid"] = _to_grid(y)
                res["ok"] = True
            except _Timeout:
                res["error"] = "Timeout: transform ran longer than %.0f s on this input" % req["per_input_s"]
            except BaseException:
                res["error"] = _tb()
            out["results"].append(res)
            _emit(res_path, out)
        out["status"] = "done"
    except BaseException:
        out["driver_error"] = traceback.format_exc()[-1500:]
    _emit(res_path, out)
    os._exit(0)
main()
'''

_SB_INFO = None
_SB_LOCK = threading.Lock()


def _sandbox_env() -> dict:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    return env


def _sandbox_user() -> tuple | None:
    """(name, uid, gid) of the unprivileged sandbox user: only when the harness runs as root and the user exists
    (`useradd -r -M -s /usr/sbin/nologin arcsbx`). Model code then cannot write /workspace results, read 0700
    directories (the solutions), or signal the harness / vLLM processes."""
    if os.name != "posix" or not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    name = SANDBOX_USER
    if not name or name == "root":
        return None
    try:
        import pwd
        pw = pwd.getpwnam(name)
    except (ImportError, KeyError):
        return None
    return None if pw.pw_uid == 0 else (name, pw.pw_uid, pw.pw_gid)


def sandbox_candidates(user: tuple | None, root: bool, have_unshare: bool, have_setpriv: bool) -> list[dict]:
    """Launch configurations to probe, best first (pure; unit-tested). With a sandbox user: network namespace +
    setpriv, setpriv alone, Popen(user=) alone; then the root / same-user configurations as before."""
    c = []
    if user:
        name, uid, gid = user
        drop = ["setpriv", "--reuid=%d" % uid, "--regid=%d" % gid, "--clear-groups", "--no-new-privs"]
        if have_setpriv:
            if have_unshare:
                c.append({"prefix": ["unshare", "-n"] + drop, "popen_user": False, "net": "unshare -n", "user": user})
            c.append({"prefix": drop, "popen_user": False, "net": None, "user": user})
        c.append({"prefix": [], "popen_user": True, "net": None, "user": user})
    if have_unshare:
        if root:
            c.append({"prefix": ["unshare", "-n"], "popen_user": False, "net": "unshare -n", "user": None})
        c.append({"prefix": ["unshare", "-rn"], "popen_user": False, "net": "unshare -rn", "user": None})
    c.append({"prefix": [], "popen_user": False, "net": None, "user": None})
    return c


def _user_kw(user: tuple | None, popen_user: bool) -> dict:
    return {"user": user[1], "group": user[2], "extra_groups": []} if (user and popen_user) else {}


def _try_launch(cand: dict, extra: list) -> int:
    """0: runs (as the intended uid) and imports numpy; 4: runs without numpy; anything else: unusable."""
    code = "import os, sys\nsys.path.extend(%r)\n" % (list(extra),)
    if cand["user"]:
        code += "if os.geteuid() != %d:\n    sys.exit(3)\n" % cand["user"][1]
    code += "try:\n    import numpy\nexcept Exception:\n    sys.exit(4)\n"
    try:
        return subprocess.run(cand["prefix"] + [SANDBOX_PYTHON, "-I", "-c", code], capture_output=True, timeout=120,
                              env=_sandbox_env(), cwd="/" if os.name == "posix" else None,
                              **_user_kw(cand["user"], cand["popen_user"])).returncode
    except Exception:
        return -1


def _probe_sandbox() -> dict:
    info = {"python": SANDBOX_PYTHON, "prefix": [], "network": "soft socket block only", "extra_path": [],
            "numpy": False, "posix_limits": os.name == "posix", "user": None, "uid": None, "gid": None,
            "popen_user": False, "user_note": None}
    env_extra = os.environ.get("ARC_SANDBOX_EXTRA_PATH")
    extra = [p for p in env_extra.split(os.pathsep) if p] if env_extra else []
    plain = {"prefix": [], "popen_user": False, "net": None, "user": None}
    if not env_extra and _try_launch(plain, []) != 0:  # e.g. numpy only in a user site that -I hides: add its dir
        import importlib.util
        spec = importlib.util.find_spec("numpy")
        if spec is not None and spec.origin:
            cand_extra = [os.path.dirname(os.path.dirname(spec.origin))]
            if _try_launch(plain, cand_extra) == 0:
                extra = cand_extra
    info["extra_path"] = extra
    user = _sandbox_user()
    if os.name == "posix":
        unshare_ok = os.environ.get("ARC_SANDBOX_UNSHARE", "1") != "0" and bool(shutil.which("unshare"))
        cands = sandbox_candidates(user, os.geteuid() == 0, unshare_ok, bool(shutil.which("setpriv")))
    else:
        cands = [plain]
    chosen = runs = None
    for cand in cands:
        rc = _try_launch(cand, extra)
        if rc == 0:
            chosen = cand
            break
        if rc == 4 and runs is None:
            runs = cand
    pick = chosen or runs or plain
    info["prefix"] = pick["prefix"]
    info["numpy"] = chosen is not None
    if pick["net"]:
        info["network"] = "network namespace (%s) + soft socket block" % pick["net"]
    if pick["user"]:
        info["user"], info["uid"], info["gid"] = pick["user"]
        info["popen_user"] = pick["popen_user"]
    elif user:
        info["user_note"] = ("sandbox user %s exists but cannot run %s with numpy (check o+rx on the venv and its "
                             "base interpreter); the sandbox runs as root" % (user[0], SANDBOX_PYTHON))
    return info


def sandbox_info(refresh: bool = False) -> dict:
    global _SB_INFO
    with _SB_LOCK:
        if _SB_INFO is None or refresh:
            _SB_INFO = _probe_sandbox()
        return _SB_INFO


def _own_for_sandbox(info: dict, *paths: str) -> None:
    """Hand the per-call temp dir and its input files to the sandbox user (root keeps read access)."""
    if info.get("uid") is None:
        return
    for pth in paths:
        os.chown(pth, info["uid"], info["gid"])


def _signame(n: int) -> str:
    import signal as _s
    try:
        return _s.Signals(n).name
    except Exception:
        return str(n)


def run_program_ex(code: str, inputs: list, per_input_s: float = SANDBOX_PER_INPUT_S,
                   total_s: float = SANDBOX_TOTAL_S, mem_mb: int = SANDBOX_MEM_MB) -> tuple[list[dict], dict]:
    """Run transform(grid) from `code` on each input in ONE fresh interpreter.
    Returns (per-input {"ok", "grid", "error"}, status). status["kind"]: ok | load_error (syntax, no transform:
    copied into every input) | timeout | program_crash (the program killed or exited the process; earlier inputs
    keep their results) | sandbox_error (a harness-side failure: the sandbox itself could not run the program)."""
    info = sandbox_info()
    t0 = time.time()
    n = len(inputs)

    def status(kind, detail=""):
        return {"kind": kind, "seconds": round(time.time() - t0, 3), "detail": detail[-500:]}

    def fill(res, msg):
        return list(res[:n]) + [{"ok": False, "grid": None, "error": msg} for _ in range(n - len(res[:n]))]

    data, rc, err_tail, timed_out = None, None, "", False
    try:
        with tempfile.TemporaryDirectory(prefix="arcprog_", ignore_cleanup_errors=True) as td:
            tag = uuid.uuid4().hex[:12]
            drv, req_p = os.path.join(td, "_drv_%s.py" % tag), os.path.join(td, "_req_%s.json" % tag)
            res_p, err_p = os.path.join(td, "_res_%s.json" % tag), os.path.join(td, "_err_%s.txt" % tag)
            with open(drv, "w", encoding="utf-8") as f:
                f.write(_DRIVER)
            with open(req_p, "w", encoding="utf-8") as f:
                json.dump({"code": code, "inputs": inputs, "per_input_s": per_input_s, "mem_mb": mem_mb,
                           "cpu_s": SANDBOX_CPU_S, "fsize_mb": SANDBOX_FSIZE_MB, "nofile": SANDBOX_NOFILE,
                           "nice": SANDBOX_NICE, "extra_path": info["extra_path"],
                           "nproc": SANDBOX_NPROC if info.get("uid") is not None else None}, f)
            _own_for_sandbox(info, td, drv, req_p)
            with open(err_p, "wb") as ferr:
                p = subprocess.Popen(info["prefix"] + [SANDBOX_PYTHON, "-I", drv, req_p, res_p], cwd=td,
                                     env=_sandbox_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=ferr, start_new_session=(os.name != "nt"),
                                     **_user_kw((info["user"], info["uid"], info["gid"]) if info.get("uid") is not None
                                                else None, info.get("popen_user")))
                try:
                    p.wait(timeout=total_s)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    _kill(p)
                finally:
                    _kill_group(p)  # forked children die with the process group, also after a normal exit
            rc = p.returncode
            try:
                with open(err_p, "rb") as f:
                    err_tail = f.read()[-2000:].decode("utf-8", "replace")
            except OSError:
                pass
            if os.path.exists(res_p):
                with open(res_p, encoding="utf-8") as f:
                    data = json.load(f)
    except Exception as e:  # the sandbox itself failed (spawn error, unreadable result): not the program's fault
        return fill([], "Sandbox failure: %r" % (e,)), status("sandbox_error", repr(e))
    if data is None:
        if timed_out:
            return fill([], "Timeout: the program ran longer than %.0f s" % total_s), status("timeout")
        msg = "Sandbox failure: the driver did not start (exit %s): %s" % (rc, err_tail.strip()[-600:])
        return fill([], msg), status("sandbox_error", msg)
    if data.get("driver_error"):
        msg = "Sandbox failure: " + data["driver_error"]
        return fill([], msg), status("sandbox_error", msg)
    if data.get("load_error"):
        return fill([], data["load_error"]), status("load_error")
    res = data.get("results") or []
    if data.get("status") == "done" and len(res) == n:
        return res, status("ok")
    if timed_out:
        return fill(res, "Timeout: the program ran longer than %.0f s" % total_s), status("timeout")
    why = ("killed by signal %s" % _signame(-rc)) if rc is not None and rc < 0 else "exit code %s" % rc
    msg = "Program crashed (%s) before finishing this input" % why
    return fill(res, msg), status("program_crash", msg)


def run_program(code: str, inputs: list, per_input_s: float = SANDBOX_PER_INPUT_S,
                total_s: float = SANDBOX_TOTAL_S, mem_mb: int = SANDBOX_MEM_MB) -> list[dict]:
    """Compatibility wrapper: per-input results only."""
    return run_program_ex(code, inputs, per_input_s, total_s, mem_mb)[0]


def _kill(p):
    try:
        if os.name != "nt":
            import signal as _s
            os.killpg(p.pid, _s.SIGKILL)
        else:
            p.kill()
    except Exception:
        pass
    try:
        p.wait(timeout=5)
    except Exception:
        pass


def _kill_group(p):
    if os.name == "nt":
        return
    try:
        import signal as _s
        os.killpg(p.pid, _s.SIGKILL)
    except Exception:
        pass


# ============================================================================ feedback (Poetiq diff format)
def cell_diff(pred, truth, full_max=DIFF_FULL_MAX_CELLS, max_rows=None) -> str:
    lines = []
    big = len(truth) * len(truth[0]) > full_max
    for i, (pr, tr) in enumerate(zip(pred, truth)):
        row = " ".join(str(p) if p == t else "%d/%d" % (p, t) for p, t in zip(pr, tr))
        if not big or pr != tr:
            lines.append("row %d: %s" % (i, row) if big else row)
    if max_rows is not None and len(lines) > max_rows:
        lines = lines[:max_rows] + ["... %d more rows with errors not shown" % (len(lines) - max_rows)]
    return "\n".join(lines)


def compact_row(pr, tr) -> str:
    """One row as digits; a wrong cell as [pred/expected] (5 tokens); a mostly wrong row as both rows in full."""
    wrong = sum(p != t for p, t in zip(pr, tr))
    if wrong * 4 <= len(tr):
        return "".join(str(p) if p == t else "[%d/%d]" % (p, t) for p, t in zip(pr, tr))
    return "yours %s | expected %s" % ("".join(map(str, pr)), "".join(map(str, tr)))


def compact_diff(pred, truth, max_rows=None) -> str:
    rows = [i for i, (pr, tr) in enumerate(zip(pred, truth)) if pr != tr]
    shown = rows if max_rows is None else rows[:max_rows]
    lines = ["row %d: %s" % (i, compact_row(pred[i], truth[i])) for i in shown]
    if len(shown) < len(rows):
        lines.append("... %d more rows with errors not shown" % (len(rows) - len(shown)))
    return "\n".join(lines)


def feedback(train_results: list[dict], train: list[dict], compact: bool = False, max_rows: int | None = None,
             summary_only: bool = False) -> tuple[str, float, bool]:
    """Per-example feedback text, mean soft score (cell accuracy, 0 for wrong shape/error), all-correct flag.
    compact (D5, large tasks): wrong rows only as digit rows; max_rows caps the rows per example; summary_only keeps
    only the per-example counts (the last resort before dropping the program from the prompt)."""
    parts, scores = [], []
    train_results = list(train_results) + [{"ok": False, "grid": None, "error": "no result (sandbox)"}] * (
        len(train) - len(train_results))
    for i, (res, pair) in enumerate(zip(train_results, train)):
        truth = pair["output"]
        if res["ok"] and res["grid"] == truth:
            parts.append("Example %d: correct." % (i + 1))
            scores.append(1.0)
            continue
        if not res["ok"]:
            parts.append("Example %d: ERROR\n%s" % (i + 1, (res["error"] or "").strip()[-(400 if summary_only else 1200):]))
            scores.append(0.0)
            continue
        pred = res["grid"]
        if len(pred) != len(truth) or len(pred[0]) != len(truth[0]):
            parts.append("Example %d: wrong output shape: yours is %s, expected %s." % (i + 1, dims(pred), dims(truth)))
            scores.append(0.0)
            continue
        total = len(truth) * len(truth[0])
        wrong = sum(p != t for pr, tr in zip(pred, truth) for p, t in zip(pr, tr))
        acc = 1.0 - wrong / total
        scores.append(acc)
        head = "Example %d: %d of %d cells wrong (accuracy %.2f)" % (i + 1, wrong, total, acc)
        if summary_only or max_rows == 0:
            parts.append(head + ".")
        elif compact:
            parts.append("%s. Rows with errors only: each row as its digits, a wrong cell as [prediction/expected], a "
                         "mostly wrong row as 'yours ... | expected ...':\n```\n%s\n```"
                         % (head, compact_diff(pred, truth, max_rows)))
        else:
            head += ". Cells shown as prediction/expected where they differ"
            head += ":" if total <= DIFF_FULL_MAX_CELLS else " (only rows with errors shown):"
            parts.append("%s\n```\n%s\n```" % (head, cell_diff(pred, truth, max_rows=max_rows)))
    all_ok = bool(scores) and all(s == 1.0 for s in scores)
    return "\n\n".join(parts), (sum(scores) / len(scores) if scores else 0.0), all_ok


# ============================================================================ code extraction
_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)


def split_think(text: str) -> tuple[str, str]:
    """(reasoning, answer). The generation prompt already opened <think>, so the completion starts inside it."""
    k = text.rfind("</think>")
    return (text, "") if k < 0 else (text[:k], text[k + len("</think>"):])


def extract_code(answer: str, allow_open: bool = True) -> str | None:
    """Last fenced block that defines transform; also accepts an unterminated final block (forced commit)."""
    tail = "\n```" if allow_open and answer.count("```") % 2 else ""
    blocks = [b for b in _CODE_BLOCK.findall(answer + tail) if re.search(r"def\s+transform\s*\(", b)]
    return blocks[-1].strip() if blocks else None


def compiles(code: str) -> bool:
    try:
        compile(code, "program.py", "exec")
        return True
    except Exception:
        return False


def count_literals(code: str) -> int:
    """Numeric literals in a program (plan 1.7 guard (a): > 14.5 = suspect); -1 if it does not parse."""
    try:
        tree = ast.parse(code)
    except Exception:
        return -1
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) in (int, float, complex))


def clean_completion(text: str) -> str:
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "")


# ============================================================================ candidates
@dataclass
class Candidate:
    code: str
    train_score: float
    verified: bool                       # reproduces every train pair and gives a valid grid on every test input
    test_grids: list                     # per test input: grid or None
    source: str                          # "R1".."R4", "A-submit", "A-final"
    feedback: str = ""
    tokens: int = 0                      # generated tokens of the iteration that wrote it
    iteration: int = 0
    cum_tokens: int = 0                  # task tokens generated up to and including this candidate (plan 1.10 item 1)
    train_results: list | None = None    # raw sandbox results, so the feedback can be re-rendered smaller (D5)
    test_fail: str = ""
    sandbox: dict = field(default_factory=dict)


def evaluate(code: str, task: dict) -> Candidate:
    inputs = [p["input"] for p in task["train"]] + [p["input"] for p in task["test"]]
    res, st = run_program_ex(code, inputs)
    n = len(task["train"])
    fb, score, ok = feedback(res[:n], task["train"])
    test = [r["grid"] if r["ok"] else None for r in res[n:]]
    test_fail = ""
    if ok and any(g is None for g in test):
        test_fail = "\n\nYour program reproduces every training example but FAILS on the test input(s):\n" + "\n".join(
            "Test %d: %s" % (i + 1, (r["error"] or "").strip()[-600:]) for i, r in enumerate(res[n:]) if not r["ok"])
        ok = False
    return Candidate(code=code, train_score=score, verified=ok, test_grids=test, source="", feedback=fb + test_fail,
                     train_results=res[:n], test_fail=test_fail, sandbox=st)


async def evaluate_async(code: str, task: dict) -> Candidate:
    """Default evaluator: the dedicated sandbox pool (D4), never asyncio's default executor."""
    return await run_in(sandbox_executor(), evaluate, code, task)


def candidate_feedback(c: Candidate, task: dict, compact: bool = False, max_rows: int | None = None,
                       summary_only: bool = False) -> str:
    if c.train_results is None:
        return c.feedback
    return feedback(c.train_results, task["train"], compact, max_rows, summary_only)[0] + (
        c.test_fail if not summary_only else (c.test_fail[:600] if c.test_fail else ""))


def cand_record(c: Candidate) -> dict:
    return {"source": c.source, "iteration": c.iteration, "score": round(c.train_score, 4), "verified": c.verified,
            "tokens": c.tokens, "cum_tokens": c.cum_tokens, "sandbox": (c.sandbox or {}).get("kind"),
            "literals": count_literals(c.code), "code": c.code, "test_grids": c.test_grids}


def cand_from_record(d: dict) -> Candidate:
    return Candidate(code=d.get("code", ""), train_score=float(d.get("score", 0.0)), verified=bool(d.get("verified")),
                     test_grids=d.get("test_grids") or [], source=d.get("source", ""), tokens=d.get("tokens", 0),
                     iteration=d.get("iteration", 0), cum_tokens=d.get("cum_tokens", 0))


@dataclass
class GenResult:
    text: str
    n_tokens: int
    finish: str                          # "stop" | "length"
    prompt_tokens: int | None = None     # usage.prompt_tokens (None: not reported)
    cached: bool = False                 # served from the request log (--resume)
    seconds: float = 0.0
    wasted_tokens: int = 0               # generated by failed attempts of this request that were then retried
    wasted_prompt_tokens: int = 0        # prefilled by those attempts (a stream that had started)


class GenError(Exception):
    """A request that failed after its retries. partial_tokens / partial_prompt_tokens: tokens the server generated /
    prefilled for it before it failed (all attempts). status: the last HTTP status (None: no response at all)."""

    def __init__(self, msg: str, partial_tokens: int = 0, status: int | None = None, partial_prompt_tokens: int = 0):
        super().__init__(msg)
        self.partial_tokens = partial_tokens
        self.partial_prompt_tokens = partial_prompt_tokens
        self.status = status


class ServerDown(GenError):
    """The server did not become healthy within --server-wait after a request failed on it."""


def infra_error(e) -> bool:
    """True when a failed request says nothing about the harness: no response, a dropped / aborted stream, 5xx, 429,
    or ServerDown. HTTP 4xx (not 429) is the request's own fault (it would fail the same way again)."""
    if isinstance(e, ServerDown):
        return True
    s = getattr(e, "status", None)
    return not (isinstance(s, int) and 400 <= s < 500 and s != 429)


_LOST_4XX = re.compile(r"HTTP 4(?!29)\d\d")


def iteration_lost(it: dict) -> bool:
    """An iteration whose request was lost to the server or the generator (not the model's or the request's fault).
    Records from this version carry infra_lost; older ones are classified from their error text."""
    if "infra_lost" in it:
        return bool(it["infra_lost"])
    err = str(it.get("error") or "")
    if err.startswith(("gen:", "prompt:")):
        return True
    if err.startswith(("http:", "stage 2")) or str(it.get("mode", "")).endswith("-failed"):
        return not _LOST_4XX.search(err)
    return False


def record_incomplete(rec: dict) -> str | None:
    """Why a task record can neither be scored nor skipped by --resume (None: complete): a task-level error, a chain
    stopped by the server / generator / prompt build, a --hours deadline stop, or (records written before
    stop_reason existed) any iteration lost to the server or the generator."""
    if rec.get("error"):
        return "task_error"
    if rec.get("incomplete"):
        return str(rec["incomplete"])
    if rec.get("stop_reason") == "deadline":
        return "deadline"
    if any(iteration_lost(it) for it in rec.get("iters") or []):
        return "lost_iteration"
    return None


def finished_tasks(path: str | None, cfg: dict) -> dict:
    """--resume: task -> its last non-pilot record in an earlier --out, kept only when that record is complete
    (record_incomplete) and its run's header matches cfg (mode, caps, budget, max_iters, ctx_limit, challenges_sha1).
    Same last-record rule as exp1_score.load_results, so a skipped task scores exactly as before."""
    want = json.loads(json.dumps(cfg))
    runs, last = {}, {}
    for r in read_jsonl(path):
        if r.get("type") == "header":
            runs[r.get("run")] = all(r.get(k) == v for k, v in want.items())
        elif r.get("type", "task") == "task" and "task" in r and not r.get("pilot"):
            last[r["task"]] = r
    return {t: r for t, r in last.items() if runs.get(r.get("run")) and record_incomplete(r) is None}


Gen = Callable[..., Awaitable[GenResult]]


# ============================================================================ Mode R: stateless verify-and-refine
@dataclass
class TaskOutcome:
    task_id: str
    candidates: list = field(default_factory=list)
    tokens: int = 0                      # generated tokens (all requests, incl. stage 2 and failed partials)
    prompt_tokens: int = 0               # prefilled prompt tokens (usage.prompt_tokens summed over requests)
    requests: int = 0
    seconds: float = 0.0
    errors: int = 0                      # iterations that lost a request (HTTP) or failed otherwise
    sandbox_crashes: int = 0             # harness-side sandbox failures (a result that was lost)
    log: list = field(default_factory=list)
    iters: list = field(default_factory=list)
    stop_reason: str = ""                # verified | budget | deadline | max_iters | no_room | server | prompt_error
    incomplete: str | None = None        # server | gen_error | prompt_error: iterations lost, rerun with --resume
    wasted_tokens: int = 0               # part of `tokens` that came from failed (retried or lost) attempts

    def best(self) -> Candidate | None:
        return max(self.candidates, key=lambda c: (c.verified, c.train_score), default=None)

    @property
    def det(self) -> float:
        return self.tokens + DET_PREFILL_WEIGHT * self.prompt_tokens


@dataclass
class RefineRequest:
    prompt: str
    prompt_tokens: int
    cap: int                             # thinking cap after the context clamp
    level: int                           # index into FEEDBACK_LEVELS that was used
    keep: int                            # earlier programs shown
    compact: bool


# (programs kept, compact diffs, max rows per example, summary only); None = the task default (3 kept, or 2 kept with
# compact diffs above LARGE_TASK_CELLS). Tried in order until prompt + cap + reserve fits the window (D5).
FEEDBACK_LEVELS = (
    (None, None, None, False),
    (2, True, None, False),
    (2, True, 12, False),
    (1, True, 12, False),
    (1, True, 0, True),
    (0, True, 0, True),
)


def task_is_large(task: dict, min_cells: int = LARGE_TASK_CELLS) -> bool:
    return max(len(p["output"]) * len(p["output"][0]) for p in task["train"]) > min_cells


def refine_text(task: dict, prior: list[Candidate], keep: int = R_KEEP_SOLUTIONS, compact: bool = False,
                max_rows: int | None = None, summary_only: bool = False) -> str:
    text = R_PROMPT.format(problem=problem_text(task))
    if prior and keep > 0:
        top = sorted(prior, key=lambda c: c.train_score, reverse=True)[:keep][::-1]  # improving order
        text += R_FEEDBACK.format(solutions="\n\n".join(
            R_SOLUTION_BLOCK.format(k=k + 1, code=c.code, score=c.train_score,
                                    feedback=candidate_feedback(c, task, compact, max_rows, summary_only))
            for k, c in enumerate(top)))
    return text


def refine_prompt(task: dict, prior: list[Candidate], render: Callable[..., str]) -> str:
    """The default (level-0) prompt. Iteration 1 (no prior) is exactly this, which --replay relies on."""
    large = task_is_large(task)
    return render([{"role": "user", "content": refine_text(
        task, prior, R_KEEP_SOLUTIONS_LARGE if large else R_KEEP_SOLUTIONS, large)}])


def build_refine_request(task: dict, prior: list[Candidate], render: Callable[..., str], tk, think_cap: int,
                         ctx_limit: int = CTX_LIMIT, reserve: int = R_COMMIT_RESERVE) -> RefineRequest:
    """D5 clamp: the first feedback level with prompt + think_cap + reserve + forced-commit text + slack <= ctx_limit
    keeps the full cap; if none fits, the level leaving the most room is used with the cap cut to that room."""
    large = task_is_large(task)
    fc = tk.count(FORCE_COMMIT_CODE)
    best, seen = None, set()
    for lvl, (keep, compact, max_rows, summary) in enumerate(FEEDBACK_LEVELS):
        keep = (R_KEEP_SOLUTIONS_LARGE if large else R_KEEP_SOLUTIONS) if keep is None else keep
        compact = large if compact is None else compact
        keep = min(keep, len(prior))
        sig = (keep, compact, max_rows, summary) if keep else (0,)
        if sig in seen:
            continue
        seen.add(sig)
        prompt = render([{"role": "user", "content": refine_text(task, prior, keep, compact, max_rows, summary)}])
        n = tk.count(prompt)
        room = ctx_limit - n - reserve - fc - RETOK_SLACK
        req = RefineRequest(prompt, n, max(0, min(think_cap, room)), lvl, keep, bool(compact and keep))
        if room >= think_cap:
            return req
        if best is None or req.cap > best.cap:
            best = req
    return best


@dataclass
class IterResult:
    text: str                            # full completion text (thinking + forced-commit text + answer)
    n_tokens: int                        # generated tokens over both stages
    requests: int
    prompt_tokens: int                   # prefilled tokens over both stages
    mode: str                            # natural | forced | continued | length | *-failed
    finish: str
    error: str | None = None
    clamped: bool = False                # stage 2 had to drop the end of the trace
    error_status: int | None = None      # stage-2 failure: last HTTP status
    error_infra: bool = False            # stage-2 failure was the server's (infra_error), not the request's
    wasted_tokens: int = 0               # generated tokens of failed attempts (included in n_tokens)


async def think_then_code(gen: Gen, prompt: str, think_cap: int, code_cap: int = R_CODE_CAP, meta: dict | None = None,
                          tk=None, prompt_tokens: int | None = None, ctx_limit: int = CTX_LIMIT) -> IterResult:
    """One sample with max_tokens = cap + code_cap. If it stops on length while still thinking, force-commit into a
    code block (FORCE_COMMIT_CODE); if it stops on length after </think> without a complete code block, continue it.
    Stage 2 is clamped like qwen_phase.Runner.commit(): max_tokens <= room left by the re-tokenised prompt + trace,
    and with less than 1024 tokens of room the end of the trace is dropped. Raises GenError if stage 1 fails."""
    tk = tk or APPROX
    meta = dict(meta or {})
    r = await gen(prompt, think_cap + code_cap, meta={**meta, "kind": "think", "cap": think_cap,
                                                      "prompt_tokens": prompt_tokens})
    p1 = r.prompt_tokens if r.prompt_tokens is not None else (prompt_tokens if prompt_tokens is not None
                                                              else tk.count(prompt))
    res = IterResult(text=r.text, n_tokens=r.n_tokens + r.wasted_tokens, requests=1,
                     prompt_tokens=p1 + r.wasted_prompt_tokens, mode="natural", finish=r.finish,
                     wasted_tokens=r.wasted_tokens)
    if r.finish != "length":
        return res
    text = r.text
    if "</think>" not in text:
        mode, tail = "forced", text + FORCE_COMMIT_CODE
    elif extract_code(split_think(text)[1], allow_open=False) is None:
        mode, tail = "continued", text
    else:
        res.mode = "length"
        return res
    n_tail = await acount(tk, prompt + tail)
    room = ctx_limit - n_tail
    if room < STAGE2_MIN_ROOM:
        keep = max(0, await acount(tk, text) - (STAGE2_MIN_ROOM - room) - 64)
        text = await run_in(token_executor(), tk.truncate, text, keep)
        if "</think>" not in text:
            mode, tail = "forced", text + FORCE_COMMIT_CODE
        else:
            tail = text
        n_tail = await acount(tk, prompt + tail)
        room = ctx_limit - n_tail
        res.clamped = True
    budget = max(64, min(code_cap, room))
    kind = "force_commit" if mode == "forced" else "continue"
    try:
        c = await gen(prompt + tail, budget, meta={**meta, "kind": kind, "cap": think_cap, "prompt_tokens": n_tail})
    except GenError as e:
        res.n_tokens += e.partial_tokens
        res.prompt_tokens += e.partial_prompt_tokens
        res.wasted_tokens += e.partial_tokens
        res.error = "stage 2 (%s): %s" % (kind, e)
        res.error_status, res.error_infra = e.status, infra_error(e)
        res.mode = mode + "-failed"
        return res
    cont = c.text
    if mode == "forced":
        cont = re.sub(r"^\s*```(?:python|py)?[ \t]*\n", "", cont)  # model re-opened the fence we already opened
    res.text = tail + cont
    res.n_tokens += c.n_tokens + c.wasted_tokens
    res.wasted_tokens += c.wasted_tokens
    res.requests += 1
    res.prompt_tokens += (c.prompt_tokens if c.prompt_tokens is not None else n_tail) + c.wasted_prompt_tokens
    res.mode, res.finish = mode, c.finish
    return res


async def solve_refine(task_id: str, task: dict, gen: Gen, render: Callable[..., str], deadline: float,
                       think_caps=R_THINK_CAPS, budget: int = R_TASK_TOKEN_BUDGET, stop_on_verified: bool = True,
                       tk=None, evaluator=None, max_iters: int | None = None,
                       ctx_limit: int = CTX_LIMIT, stop_on_infra: bool = True, progress=None) -> TaskOutcome:
    """Mode R chain. Every iteration is wrapped (D7): an HTTP 4xx costs that iteration only, a sandbox failure is
    counted (TaskOutcome.sandbox_crashes) and skipped, a non-GenError generator exception costs that iteration and
    marks the task incomplete. A request lost to the server (infra_error: the client already retried it and waited
    for /health) stops the chain with stop_reason "server" and incomplete "server": the next iteration's prompt would
    be identical, and a --resume rerun rebuilds the chain exactly from the logged completions.
    progress(task_id, iteration_record, outcome) is called after every iteration (logging only)."""
    tk = tk or APPROX
    evaluator = evaluator or evaluate_async
    t0, out = time.time(), TaskOutcome(task_id)
    caps = tuple(think_caps)[:max_iters] if max_iters else tuple(think_caps)
    out.stop_reason = "max_iters"
    for it, cap in enumerate(caps, 1):
        if time.time() > deadline:
            out.log.append("stop: deadline before iteration %d" % it)
            out.stop_reason = "deadline"
            break
        if out.tokens + cap // 2 > budget:
            out.log.append("stop: budget before iteration %d" % it)
            out.stop_reason = "budget"
            break
        rec = {"iteration": it, "cap": cap, "t0": round(time.time(), 1)}
        out.iters.append(rec)
        try:
            try:
                req = await run_in(token_executor(), build_refine_request, task, list(out.candidates), render, tk,
                                   min(cap, budget - out.tokens), ctx_limit)
            except Exception as e:
                out.errors += 1
                rec.update(error="prompt: %r" % (e,), infra_lost=True)
                out.incomplete = out.incomplete or "prompt_error"
                out.stop_reason = "prompt_error"
                out.log.append("iter %d: prompt build failed %r" % (it, e))
                break
            rec.update(prompt_tokens_local=req.prompt_tokens, cap_eff=req.cap, feedback_level=req.level,
                       kept=req.keep, compact=req.compact)
            if req.cap < min(MIN_THINK_CAP, cap, budget - out.tokens):  # the clamp left too little room to think
                rec["skipped"] = "no room: prompt %d tokens" % req.prompt_tokens
                out.stop_reason = "no_room"
                out.log.append("iter %d: skipped, prompt %d tokens leaves no room" % (it, req.prompt_tokens))
                break
            try:
                r = await think_then_code(gen, req.prompt, req.cap, meta={"task": task_id, "iteration": it}, tk=tk,
                                          prompt_tokens=req.prompt_tokens, ctx_limit=ctx_limit)
            except GenError as e:
                out.tokens += e.partial_tokens
                out.prompt_tokens += e.partial_prompt_tokens
                out.wasted_tokens += e.partial_tokens
                out.errors += 1
                infra = infra_error(e)
                rec.update(error="http: %s" % e, error_status=e.status, infra_lost=infra, tokens=e.partial_tokens,
                           prefill=e.partial_prompt_tokens, cum_tokens=out.tokens, has_code=False)
                out.log.append("iter %d: request failed: %s" % (it, str(e)[:200]))
                if infra and stop_on_infra:
                    out.incomplete, out.stop_reason = "server", "server"
                    out.log.append("stop: server unavailable at iteration %d (rerun with --resume)" % it)
                    break
                continue
            except Exception as e:  # anything else in the generator: the iteration is lost, the chain goes on
                out.errors += 1
                rec.update(error="gen: %r" % (e,), infra_lost=True, has_code=False)
                out.incomplete = out.incomplete or "gen_error"
                out.log.append("iter %d: generator error %r" % (it, e))
                continue
            out.tokens += r.n_tokens
            out.prompt_tokens += r.prompt_tokens
            out.requests += r.requests
            out.wasted_tokens += r.wasted_tokens
            rec.update(mode=r.mode, finish=r.finish, tokens=r.n_tokens, prefill=r.prompt_tokens, requests=r.requests,
                       cum_tokens=out.tokens, stage2_clamped=r.clamped)
            if r.wasted_tokens:
                rec["wasted_tokens"] = r.wasted_tokens
            if r.error:
                out.errors += 1
                rec.update(error=r.error, error_status=r.error_status, infra_lost=r.error_infra)
                if r.error_infra and stop_on_infra:
                    rec["has_code"] = False
                    out.incomplete, out.stop_reason = "server", "server"
                    out.log.append("stop: server unavailable in stage 2 of iteration %d (rerun with --resume)" % it)
                    break
            code = extract_code(split_think(r.text)[1])
            rec["has_code"] = code is not None
            if code is None:
                out.log.append("iter %d: no code block (%d tok, %s)" % (it, r.n_tokens, r.mode))
                continue
            rec["compiles"] = compiles(code)
            try:
                cand = await evaluator(code, task)
            except Exception as e:
                out.sandbox_crashes += 1
                rec.update(sandbox="sandbox_error", error="sandbox: %r" % (e,))
                out.log.append("iter %d: sandbox failure %r" % (it, e))
                continue
            rec["sandbox"] = (cand.sandbox or {}).get("kind", "ok")
            if rec["sandbox"] == "sandbox_error":  # harness-side: no feedback from it, the result is lost
                out.sandbox_crashes += 1
                out.log.append("iter %d: sandbox failure %s" % (it, (cand.sandbox or {}).get("detail", "")[:200]))
                continue
            cand.source, cand.tokens, cand.iteration, cand.cum_tokens = "R%d" % it, r.n_tokens, it, out.tokens
            out.candidates.append(cand)
            rec.update(score=round(cand.train_score, 4), verified=cand.verified)
            out.log.append("iter %d: score %.3f verified %s (%d tok, %s)" % (it, cand.train_score, cand.verified,
                                                                             r.n_tokens, r.mode))
            if cand.verified and stop_on_verified:
                out.stop_reason = "verified"
                break
        finally:
            if progress is not None:
                try:
                    progress(task_id, rec, out)
                except Exception:
                    pass
    out.seconds = time.time() - t0
    return out


# ============================================================================ Mode A: multi-turn tool agent
_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S | re.I)
_TOOL_PARAM = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S | re.I)


def parse_tool_calls(answer: str) -> list[tuple[str, dict]]:
    """Qwen3 XML tool calls (qwen3_coder format), Duck-style recovery from raw text."""
    calls = []
    for name, body in _TOOL_CALL.findall(answer):
        calls.append((name.strip(), {k.strip(): v for k, v in _TOOL_PARAM.findall(body)}))
    if not calls:  # tolerate a missing </tool_call> at the very end (length stop)
        m = re.search(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*)$", answer, re.S)
        if m:
            params = {k.strip(): v for k, v in _TOOL_PARAM.findall(m.group(2) + "\n</parameter>")}
            if params:
                calls.append((m.group(1).strip(), params))
    return calls


_REPL_DRIVER = r'''
import ast, contextlib, io, json, signal, sys, traceback
ns = {"__name__": "__repl__"}
exec("import json, math, itertools, collections, functools, copy, re\ntry:\n    import numpy as np\nexcept Exception:\n    np = None", ns)
data = json.loads(sys.stdin.readline())
ns["train"], ns["test"] = data["train"], data["test"]
exec(data["helpers"], ns)
class _Timeout(BaseException):
    pass
def _alarm(s, f):
    raise _Timeout()
ALARM = hasattr(signal, "SIGALRM")
if ALARM:
    signal.signal(signal.SIGALRM, _alarm)
out = sys.__stdout__
out.write(json.dumps({"ready": True}) + "\n"); out.flush()
for line in sys.stdin:
    req = json.loads(line)
    buf, err = io.StringIO(), None
    try:
        tree = ast.parse(req["code"], "<cell>", "exec")
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        if ALARM:
            signal.setitimer(signal.ITIMER_REAL, req["timeout"])
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(tree, "<cell>", "exec"), ns)
                if last is not None:
                    v = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
                    if v is not None:
                        print(repr(v))
        finally:
            if ALARM:
                signal.setitimer(signal.ITIMER_REAL, 0)
    except _Timeout:
        err = "Timeout: the cell ran longer than %s s (state kept)" % req["timeout"]
    except BaseException:
        err = traceback.format_exc()[-1500:]
    out.write(json.dumps({"out": buf.getvalue()[-20000:], "err": err}) + "\n"); out.flush()
'''

REPL_HELPERS = r'''
def show(g):
    print("\n".join("".join(str(c) for c in r) for r in g))
def diff(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        print("shape %dx%d vs %dx%d" % (len(a), len(a[0]), len(b), len(b[0]))); return
    print("\n".join(" ".join(str(x) if x == y else "%d/%d" % (x, y) for x, y in zip(ra, rb)) for ra, rb in zip(a, b)))
def check(fn):
    ok = 0
    for i, p in enumerate(train):
        try:
            y = fn(copy.deepcopy(p["input"]))
            y = y.tolist() if hasattr(y, "tolist") else [list(r) for r in y]
        except Exception as e:
            print("Example %d: ERROR %s: %s" % (i + 1, type(e).__name__, e)); continue
        t = p["output"]
        if y == t:
            ok += 1; print("Example %d: OK" % (i + 1))
        elif len(y) != len(t) or len(y[0]) != len(t[0]):
            print("Example %d: FAIL shape %dx%d, expected %dx%d" % (i + 1, len(y), len(y[0]), len(t), len(t[0])))
        else:
            w = sum(a != b for ra, rb in zip(y, t) for a, b in zip(ra, rb))
            print("Example %d: FAIL %d cells wrong (acc %.3f)" % (i + 1, w, 1 - w / (len(t) * len(t[0]))))
    print("%d/%d training examples pass" % (ok, len(train)))
    return ok == len(train)
'''


class Repl:
    """Persistent per-task Python session (pivotools' stateful IPython, minus Jupyter)."""

    def __init__(self, task: dict):
        self.task = task
        self.p = None
        self._start()

    def _start(self):
        env = _sandbox_env()
        self.td = tempfile.mkdtemp(prefix="arcrepl_")
        drv = os.path.join(self.td, "repl.py")
        with open(drv, "w", encoding="utf-8") as f:
            f.write(_REPL_DRIVER)
        info = sandbox_info()
        _own_for_sandbox(info, self.td, drv)
        self.p = subprocess.Popen(info["prefix"] + [SANDBOX_PYTHON, "-I", drv], cwd=self.td, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                  encoding="utf-8", bufsize=1, start_new_session=(os.name != "nt"),
                                  **_user_kw((info["user"], info["uid"], info["gid"]) if info.get("uid") is not None
                                             else None, info.get("popen_user")))
        init = {"train": self.task["train"], "test": [{"input": p["input"]} for p in self.task["test"]],
                "helpers": REPL_HELPERS}
        self.p.stdin.write(json.dumps(init) + "\n")
        self.p.stdin.flush()
        self._readline(30)

    def _readline(self, timeout):
        box = {}
        th = threading.Thread(target=lambda: box.setdefault("line", self.p.stdout.readline()), daemon=True)
        th.start()
        th.join(timeout)
        return box.get("line")

    def run(self, code: str, timeout: float = A_PY_TIMEOUT_S, max_chars: int = A_TOOL_OUTPUT_CHARS) -> str:
        try:
            self.p.stdin.write(json.dumps({"code": code, "timeout": timeout}) + "\n")
            self.p.stdin.flush()
            line = self._readline(timeout + 10)
        except Exception:
            line = None
        if not line:
            self.close()
            self._start()
            return "The Python session hung or crashed and was restarted; all variables were lost."
        r = json.loads(line)
        text = r["out"] + (("\n" + r["err"]) if r["err"] else "")
        if len(text) > max_chars:  # da-fr ARC3_MIDDLE_TRUNCATION: keep head and tail
            h = max_chars * 2 // 3
            text = text[:h] + "\n... [%d chars omitted] ...\n" % (len(text) - max_chars) + text[-(max_chars - h):]
        return text.strip() or "(no output)"

    def close(self):
        if self.p is not None:
            _kill(self.p)
            self.p = None
        shutil.rmtree(getattr(self, "td", ""), ignore_errors=True)


def _drop_reasoning(msgs: list) -> list:
    """The message list without earlier reasoning: each assistant turn renders as an empty think + its tool call."""
    return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs]


async def solve_agent(task_id: str, task: dict, gen: Gen, render: Callable[..., str], deadline: float,
                      max_turns: int = A_MAX_TURNS, budget: int = A_TASK_TOKEN_BUDGET,
                      preserve_thinking: bool = True, evaluator=None, tk=None, ctx_limit: int | None = None,
                      out: TaskOutcome | None = None) -> TaskOutcome:
    """Multi-turn tool agent, one tool call per turn (NVIDIA protocol), stop at the first accepted submit.

    preserve_thinking=True (use only WITH prefix caching): the prompt is a raw transcript that only ever grows:
      prompt[k+1] = prompt[k] + completion[k] + im_end + rendered tool response + generation prompt,
    so every request's text is an exact extension of the previous one and the server can reuse its prefix
    (da-fr: re-rendering changes the tokens and kills reuse). Earlier reasoning stays in context (Duck: kept;
    da-fr: removing it is "a large regression" on ARC3).
    preserve_thinking=False (no prefix caching): re-render the message list with reasoning omitted, so old turns
    shrink to an empty <think></think> + code + tool output. The template flag preserve_thinking stays True
    (with False the Qwen3.8 template drops reasoning only before the LAST real user message, which would rewrite
    the prefix whenever a nudge/final user turn is added).
    D7: a failed request costs its turn only.
    EXP-2b compaction (tk and ctx_limit given; off = EXP-2 behaviour): EXP-2 lost 6 of its first 16 tasks to the
    81.9K window, filled ~80% by preserved reasoning, after which every turn and the final submit failed. Now a prompt
    that leaves less than A_COMPACT_ROOM is re-rendered with all earlier reasoning dropped (code, tool calls and tool
    output stay; the prefix cache restarts once), a refused request ends the loop instead of burning the remaining
    turns, and the final submit is compacted the same way. out: a TaskOutcome to fill (a caller that may cancel the
    task keeps the candidates submitted so far)."""
    evaluator = evaluator or evaluate_async
    t0, out = time.time(), (out if out is not None else TaskOutcome(task_id))
    compact = tk is not None and bool(ctx_limit)
    repl = await run_in(sandbox_executor(), Repl, task)
    msgs = [{"role": "system", "content": A_SYSTEM},
            {"role": "user", "content": A_USER.format(problem=problem_text(task))}]
    kw = {"preserve_thinking": True}
    transcript = render(msgs, tools=A_TOOLS, **kw) if preserve_thinking else None
    gen_prompt = "<|im_start|>assistant\n<think>\n"
    force_act = "\n\nI need to act now.\n</think>\n\n"
    accepted = None

    def add_user(text: str, tool: bool) -> None:
        nonlocal transcript
        msgs.append({"role": "tool" if tool else "user", "content": text})
        if transcript is not None:
            body = ("\n<tool_response>\n%s\n</tool_response>" % text) if tool else ("\n" + text)
            transcript += "<|im_start|>user" + body + "<|im_end|>\n" + gen_prompt

    try:
        for turn in range(1, max_turns + 1):
            left = budget - out.tokens
            if time.time() > deadline or left < 2048:
                break
            prompt = transcript if transcript is not None else render(msgs, tools=A_TOOLS, **kw)
            if compact:
                n_p = await acount(tk, prompt)
                if n_p + A_COMPACT_ROOM > ctx_limit:
                    prompt = render(_drop_reasoning(msgs), tools=A_TOOLS, **kw)
                    n_c = await acount(tk, prompt)
                    out.log.append("turn %d: compacted %d -> %d prompt tokens" % (turn, n_p, n_c))
                    if n_c + A_COMPACT_ROOM > ctx_limit:
                        break
                    if transcript is not None:
                        transcript = prompt
            try:
                r = await gen(prompt, min(A_TURN_CAP, left), meta={"task": task_id, "iteration": turn, "kind": "turn"})
            except GenError as e:
                out.errors += 1
                out.tokens += e.partial_tokens
                out.log.append("turn %d: request failed: %s" % (turn, str(e)[:200]))
                if compact and e.status == 400:  # refused (no room): every later turn would be refused too
                    break
                continue
            text, n = r.text, r.n_tokens + r.wasted_tokens
            out.requests += 1
            out.prompt_tokens += (r.prompt_tokens or 0) + r.wasted_prompt_tokens
            if r.finish == "length" and "</think>" not in text:  # turn ran out while thinking: force an action
                try:
                    c = await gen(prompt + text + force_act, 3072,
                                  meta={"task": task_id, "iteration": turn, "kind": "force_act"})
                    text, n = text + force_act + c.text, n + c.n_tokens
                    out.requests += 1
                    out.prompt_tokens += c.prompt_tokens or 0
                except GenError as e:
                    out.errors += 1
                    n += e.partial_tokens
            out.tokens += n
            if transcript is not None:
                transcript = prompt + text + "<|im_end|>\n"
            reasoning, answer = split_think(text)
            calls = parse_tool_calls(answer)
            content = _TOOL_CALL.sub("", answer).split("<tool_call>")[0].strip()
            amsg = {"role": "assistant", "content": content}
            if preserve_thinking:
                amsg["reasoning_content"] = reasoning.strip()
            if calls:
                amsg["tool_calls"] = [{"type": "function",
                                       "function": {"name": calls[0][0], "arguments": calls[0][1]}}]
            msgs.append(amsg)
            if not calls:
                add_user(A_NUDGE, tool=False)
                out.log.append("turn %d: no tool call" % turn)
                continue
            name, args = calls[0]                     # one call per turn (NVIDIA protocol)
            rounds = "[Round %d/%d done; %d rounds and about %dK tokens left]" % (
                turn, max_turns, max_turns - turn, max(0, budget - out.tokens) // 1000)
            if name == "python":
                res = await run_in(sandbox_executor(), repl.run, args.get("code", ""))
                out.log.append("turn %d: python (%d tok)" % (turn, n))
            elif name == "submit_transform":
                try:
                    cand = await evaluator(args.get("code", ""), task)
                except Exception as e:
                    out.sandbox_crashes += 1
                    add_user("The submission could not be evaluated (sandbox failure). Submit again.\n" + rounds,
                             tool=True)
                    out.log.append("turn %d: sandbox failure %r" % (turn, e))
                    continue
                cand.source, cand.tokens, cand.iteration, cand.cum_tokens = "A-submit", n, turn, out.tokens
                out.candidates.append(cand)
                out.log.append("turn %d: submit score %.3f verified %s" % (turn, cand.train_score, cand.verified))
                if cand.verified:
                    accepted = cand
                    break
                res = "REJECTED (training score %.2f).\n%s\nFix the program and submit again." % (
                    cand.train_score, cand.feedback)
            else:
                res = "Unknown tool %r. Available: python, submit_transform." % name
            add_user(res + "\n" + rounds, tool=True)
        if accepted is None and time.time() < deadline:  # forced final submit, thinking off
            msgs.append({"role": "user", "content": A_FINAL})
            if transcript is not None:
                base = transcript
                if compact and base.endswith(gen_prompt):  # EXP-2 bug: the final user turn opened inside an
                    base = base[:-len(gen_prompt)]          # unanswered assistant turn
                prompt = (base + "<|im_start|>user\n" + A_FINAL + "<|im_end|>\n"
                          + "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                prompt = render(msgs, tools=A_TOOLS, enable_thinking=False, **kw)
            if compact and await acount(tk, prompt) + A_FINAL_CAP > ctx_limit:
                prompt = render(_drop_reasoning(msgs), tools=A_TOOLS, enable_thinking=False, **kw)
                out.log.append("final: compacted to %d prompt tokens" % await acount(tk, prompt))
            try:
                r = await gen(prompt, A_FINAL_CAP, meta={"task": task_id, "iteration": max_turns + 1, "kind": "final"})
            except GenError as e:
                out.errors += 1
                out.tokens += e.partial_tokens
                r = None
            if r is not None:
                out.tokens += r.n_tokens
                out.requests += 1
                out.prompt_tokens += r.prompt_tokens or 0
                for name, args in parse_tool_calls(split_think(r.text)[1] if "</think>" in r.text else r.text):
                    if name == "submit_transform" and args.get("code"):
                        try:
                            cand = await evaluator(args["code"], task)
                        except Exception:
                            out.sandbox_crashes += 1
                            break
                        cand.source, cand.tokens, cand.cum_tokens = "A-final", r.n_tokens, out.tokens
                        out.candidates.append(cand)
                        break
    finally:
        repl.close()
    out.seconds = time.time() - t0
    return out


# ============================================================================ routing (direct grid vs code)
ROUTE_CODE_MIN_CELLS = 600   # G2c (60K cap): direct solves 1/20 outputs >= 600 cells vs 14/28 smaller; arcprize
                             # Qwen3.8 xhigh public eval: 49% / 27% / 19% of tasks at <300 / 300-599 / >=600 cells;
                             # pivotools GPT-OSS-120B >=600 cells: CoT 1/53 vs REPL 10/53.


def expected_cells(task: dict, ti: int) -> int:
    """Deployable output-size guess (same rules as qwen_phase.expected_shape), falling back to input size."""
    tr, tin = task["train"], task["test"][ti]["input"]
    sh = lambda g: (len(g), len(g[0]))  # noqa: E731
    if all(sh(p["input"]) == sh(p["output"]) for p in tr):
        h, w = sh(tin)
        return h * w
    outs = {sh(p["output"]) for p in tr}
    if len(outs) == 1:
        h, w = outs.pop()
        return h * w
    rh = {sh(p["output"])[0] / sh(p["input"])[0] for p in tr}
    rw = {sh(p["output"])[1] / sh(p["input"])[1] for p in tr}
    if len(rh) == 1 and len(rw) == 1:
        h, w = sh(tin)[0] * rh.pop(), sh(tin)[1] * rw.pop()
        if h == int(h) and w == int(w) and 0 < h <= 30 and 0 < w <= 30:
            return int(h * w)
    h, w = sh(tin)
    return h * w


def route_mode(task: dict, test_idxs: list[int] | None = None, min_cells: int = ROUTE_CODE_MIN_CELLS) -> str:
    """'code' when any routed test output is expected to be large, else 'direct' (current long-CoT grid path).
    Code mode runs once per TASK (one program covers every test input); direct runs once per output."""
    idxs = range(len(task["test"])) if test_idxs is None else test_idxs
    return "code" if any(expected_cells(task, i) >= min_cells for i in idxs) else "direct"


# ============================================================================ attempts
def code_ranked(outcomes: list[TaskOutcome], test_idx: int) -> list[tuple[list, int, bool, float]]:
    """Distinct test grids from all candidates of a task (several episodes allowed), Poetiq 'new voting':
    verified groups by vote count first, then unverified groups by (votes, best train score)."""
    groups: dict[str, dict] = {}
    for o in outcomes:
        for c in o.candidates:
            g = c.test_grids[test_idx] if test_idx < len(c.test_grids) else None
            if g is None:
                continue
            k = json.dumps(g)
            e = groups.setdefault(k, {"grid": g, "votes": 0, "verified": False, "score": 0.0})
            e["votes"] += 1
            e["verified"] |= c.verified
            e["score"] = max(e["score"], c.train_score)
    ranked = sorted(groups.values(), key=lambda e: (e["verified"], e["votes"], e["score"]), reverse=True)
    return [(e["grid"], e["votes"], e["verified"], e["score"]) for e in ranked]


def nvarc_prior(votes: int, rank: int) -> float:
    """P(correct) of NVARC's attempt_1 (rank 0) / attempt_2 (rank 1) by top-vote tier, from our V100 eval2 dumps
    (research2/addendum_checks/nvarc_a2_by_votes_output.txt): attempt_1 right 2/23, 1/42, 3/11, 18/39 at votes
    1/2/3/4+; attempt_2-only right 0/23, 1/42, 2/11, 6/39."""
    a1 = {0: 0.0, 1: 2 / 23, 2: 1 / 42, 3: 3 / 11}.get(votes, 18 / 39)
    a2 = {0: 0.0, 1: 0.0, 2: 1 / 42, 3: 2 / 11}.get(votes, 6 / 39)
    return a1 if rank == 0 else a2


# Priors for the Qwen-side sources. Direct-grid numbers are ours (G2c 60K: natural finish 12/16, forced commit 3/32).
# Code priors are GPT-OSS-120B numbers from the pivotools REPL runs (placeholders until MEAS measures Qwen3.8):
# train-verified program fully right on test 38/113 = 0.34; per puzzle, single verified run 11/27 = 0.41,
# two verified runs that AGREE on the test output 10/13 = 0.77, two that DISAGREE 3/30 first-right.
P_DIRECT_NATURAL, P_DIRECT_FORCED = 12 / 16, 3 / 32
P_CODE_VERIFIED, P_CODE_VERIFIED_AGREE, P_CODE_UNVERIFIED = 0.41, 0.77, 0.05


def merge_attempts(nvarc: list, nvarc_top_votes: int, code: list, direct: list | None = None,
                   direct_natural: bool = True, p_code_verified: float = P_CODE_VERIFIED,
                   p_code_agree: float = P_CODE_VERIFIED_AGREE) -> list:
    """Two attempts for one test output = the two distinct grids with the highest estimated P(correct).
    pass@2 scoring makes the slot order irrelevant; what matters is which two grids survive.
    nvarc: NVARC candidates best-first; nvarc_top_votes: votes of nvarc[0]; code: code_ranked() output;
    direct: the Qwen direct-grid answer (or None). Agreeing sources are combined by noisy-OR (a ranking heuristic).
    With NVARC votes <= 2 (both NVARC attempts ~3 % right) a verified program and a natural-finish direct answer
    take both slots; at votes >= 4 NVARC attempt_1 (46 %) keeps its slot."""
    p: dict[str, float] = {}
    grids: dict[str, list] = {}

    def add(g, pr):
        if g is None:
            return
        k = json.dumps(g)
        grids[k] = g
        p[k] = 1.0 - (1.0 - p.get(k, 0.0)) * (1.0 - pr)

    for i, g in enumerate(nvarc[:2]):
        add(g, nvarc_prior(nvarc_top_votes, i))
    n_verified_groups = sum(1 for _, _, v, _ in code if v)
    for j, (g, votes, verified, score) in enumerate(code):
        if verified:
            pv = p_code_agree if votes >= 2 else p_code_verified
            add(g, pv if n_verified_groups == 1 else pv / 2)   # conflicting verified programs: ambiguity
        elif j == 0 and score >= 0.97:
            add(g, P_CODE_UNVERIFIED)
    add(direct, P_DIRECT_NATURAL if direct_natural else P_DIRECT_FORCED)
    ranked = sorted(p, key=lambda k: p[k], reverse=True)
    attempts = [grids[k] for k in ranked[:2]]
    while len(attempts) < 2:
        attempts.append(attempts[0] if attempts else [[0]])
    return attempts


# ============================================================================ OpenAI-compatible client (D3, D4, D7)
class _HTTPStatus(Exception):
    def __init__(self, status: int, body: str):
        super().__init__("HTTP %d" % status)
        self.status, self.body = status, body


class CompletionCache:
    """--resume: successful logged completions keyed by (prompt sha1, max_tokens), each served once, in log order.
    The pilot's iteration-1 work and a crashed run's finished requests are then not paid for twice; a sample
    re-used this way is still a sample from the same distribution."""

    def __init__(self, path: str | None):
        self.d: dict = collections.defaultdict(collections.deque)
        self.n = 0
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if (isinstance(r, dict) and r.get("status") == "ok" and not r.get("cached") and "text" in r
                            and r.get("finish_reason")):
                        self.d[(r["prompt_sha1"], r["max_tokens"])].append(r)
                        self.n += 1

    def take(self, sha1: str, max_tokens: int) -> dict | None:
        q = self.d.get((sha1, max_tokens))
        return q.popleft() if q else None


class HttpGen:
    """Streaming /v1/completions client on one aiohttp session (as qwen_phase.Runner.stream). Every attempt of every
    request becomes one JSONL record (D3). The connector allows concurrency + 8 sockets and nothing else limits
    in-flight requests (D4). Failed attempts are retried on connection errors, timeouts, dropped / aborted streams,
    5xx and 429 (D7). When the retries of a round are used up on such an error and server_wait > 0, the request
    waits for <server>/health (polled every health_interval s, at most server_wait s) and is sent again, up to
    wait_rounds rounds; a server that stays unhealthy raises ServerDown. Tokens of failed attempts are returned as
    GenResult.wasted_* (and logged on the ok record) so DET charges them, also when --resume serves the request."""

    def __init__(self, base_url: str, model: str, concurrency: int = 24, request_log: str | None = None, tk=None,
                 ctx_limit: int = CTX_LIMIT, retries: int = HTTP_RETRIES, cache: CompletionCache | None = None,
                 run_id: str = "", log_prompts: bool = False, sock_read: float = HTTP_SOCK_READ_S,
                 backoff=HTTP_RETRY_BACKOFF_S, stream: bool = True, server_wait: float = 0.0,
                 health_interval: float = HEALTH_INTERVAL_S, wait_rounds: int = SERVER_WAIT_ROUNDS):
        self.url = base_url.rstrip("/") + "/completions"
        self.health_url = metrics_root(base_url) + "/health"
        self.model, self.concurrency, self.tk, self.ctx_limit = model, concurrency, tk, ctx_limit
        self.retries, self.cache, self.run_id, self.log_prompts = retries, cache, run_id, log_prompts
        self.sock_read, self.backoff, self.stream = sock_read, tuple(backoff), stream
        self.server_wait, self.health_interval, self.wait_rounds = float(server_wait), health_interval, wait_rounds
        self.request_log = request_log
        self.stats = collections.Counter()
        self.inflight = 0
        self.max_inflight = 0
        self.waiting = 0                 # requests currently waiting for /health
        self.chunks = 0                  # SSE data lines received (heartbeat)
        self.last_chunk = time.time()
        self._logf = None
        self.session = None

    async def __aenter__(self):
        import aiohttp
        self._aiohttp = aiohttp
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=self.sock_read),
            connector=aiohttp.TCPConnector(limit=self.concurrency + 8))
        if self.request_log:
            self._logf = open_append(self.request_log)
        self.last_chunk = time.time()
        return self

    async def __aexit__(self, *exc):
        if self.session is not None:
            await self.session.close()
        if self._logf is not None:
            self._logf.close()
            self._logf = None

    def log(self, rec: dict) -> None:
        if self._logf is not None:
            self._logf.write(json.dumps(rec) + "\n")
            self._logf.flush()

    async def wait_health(self) -> bool:
        """Poll <server>/health every health_interval s for at most server_wait s; True once it answers 200."""
        self.waiting += 1
        self.stats["server_wait"] += 1
        t_end = time.time() + self.server_wait
        try:
            while True:
                await asyncio.sleep(max(0.0, min(self.health_interval, t_end - time.time())))
                try:
                    async with self.session.get(self.health_url,
                                                timeout=self._aiohttp.ClientTimeout(total=10)) as r:
                        if r.status == 200:
                            return True
                except (self._aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, OSError):
                    pass
                if time.time() >= t_end:
                    return False
        finally:
            self.waiting -= 1

    async def _post(self, body: dict, st: dict, t0: float) -> None:
        async with self.session.post(self.url, json=body) as r:
            st["http_status"] = r.status
            if r.status != 200:
                raise _HTTPStatus(r.status, (await r.text())[:2000])
            parts = st["parts"]
            if not body.get("stream") or "text/event-stream" not in r.headers.get("Content-Type", ""):
                d = await r.json(content_type=None)
                ch = d["choices"][0]
                parts.append(ch.get("text") or "")
                st["finish"], st["usage"], st["ttft"] = ch.get("finish_reason"), d.get("usage"), time.time() - t0
                self.chunks += 1
                self.last_chunk = time.time()
                return
            async for raw in r.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                self.chunks += 1
                self.last_chunk = time.time()
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("error"):
                    raise ConnectionError("server error event: %s" % str(ev["error"])[:300])
                if ev.get("usage"):
                    st["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    t = ch.get("text") or ""
                    if t:
                        if st["ttft"] is None:
                            st["ttft"] = time.time() - t0
                        parts.append(t)
                    if ch.get("finish_reason"):
                        st["finish"] = ch["finish_reason"]
        if st["finish"] is None:
            raise ConnectionError("stream ended without a finish_reason")
        if st["finish"] == "abort":
            raise ConnectionError("request aborted by the server")

    async def __call__(self, prompt: str, max_tokens: int, meta: dict | None = None) -> GenResult:
        meta = dict(meta or {})
        sha = hashlib.sha1(prompt.encode("utf-8")).hexdigest()
        n_prompt = meta.get("prompt_tokens")
        if n_prompt is None and self.tk is not None:
            n_prompt = await acount(self.tk, prompt)
        req_max, clamped = int(max_tokens), False
        if n_prompt is not None and n_prompt + req_max > self.ctx_limit:  # last line of defence (D5)
            max_tokens, clamped = self.ctx_limit - n_prompt, True
        base = {"run": self.run_id, "task": meta.get("task"), "iteration": meta.get("iteration"),
                "kind": meta.get("kind"), "cap": meta.get("cap"), "max_tokens": int(max_tokens),
                "max_tokens_requested": req_max, "clamped": clamped, "prompt_sha1": sha, "prompt_chars": len(prompt),
                "prompt_tokens_local": n_prompt}
        if self.log_prompts:
            base["prompt"] = prompt
        if max_tokens < 1:
            self.log({**base, "ts": time.time(), "status": "error", "attempt": 0, "cached": False, "text": "",
                      "error": "prompt of %s tokens leaves no room under %d" % (n_prompt, self.ctx_limit)})
            self.stats["error"] += 1
            raise GenError("prompt of %s tokens leaves no room under %d" % (n_prompt, self.ctx_limit), status=400)
        if self.cache is not None:
            hit = self.cache.take(sha, int(max_tokens))
            if hit is not None:
                self.stats["cached"] += 1
                self.log({**base, "ts": time.time(), "status": "ok", "cached": True, "cached_from": hit.get("ts"),
                          "usage_prompt_tokens": hit.get("usage_prompt_tokens"),
                          "usage_completion_tokens": hit.get("usage_completion_tokens"),
                          "usage_cached_tokens": hit.get("usage_cached_tokens"),
                          "finish_reason": hit.get("finish_reason")})
                return GenResult(clean_completion(hit["text"]), int(hit.get("usage_completion_tokens") or 0),
                                 hit.get("finish_reason") or "stop", prompt_tokens=hit.get("usage_prompt_tokens"),
                                 cached=True, wasted_tokens=int(hit.get("wasted_tokens") or 0),
                                 wasted_prompt_tokens=int(hit.get("wasted_prompt_tokens") or 0))
        body = {"model": self.model, "prompt": prompt, "max_tokens": int(max_tokens), "temperature": TEMPERATURE,
                "top_p": TOP_P, "top_k": TOP_K, "skip_special_tokens": False, "stream": self.stream}
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        partial = partial_prompt = 0
        per_round = self.retries + 1
        rounds = max(1, int(self.wait_rounds)) if self.server_wait > 0 else 1
        for attempt in range(rounds * per_round):
            rnd, k = divmod(attempt, per_round)
            st = {"parts": [], "finish": None, "usage": None, "ttft": None, "http_status": None}
            t0 = time.time()
            err, retryable = None, False
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            try:
                await self._post(body, st, t0)
            except asyncio.CancelledError:  # D3: a cancelled request is logged with what it had produced
                text = "".join(st["parts"])
                self.log({**base, "ts": round(t0, 3), "t_end": round(time.time(), 3), "attempt": attempt,
                          "status": "cancelled", "http_status": st["http_status"], "usage_prompt_tokens": None,
                          "usage_completion_tokens": len(text), "usage_source": "chars", "finish_reason": None,
                          "cached": False, "text": text})
                raise
            except _HTTPStatus as e:
                err, retryable = "HTTP %d: %s" % (e.status, e.body[:300]), e.status >= 500 or e.status == 429
            except (self._aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, ValueError, KeyError) as e:
                err, retryable = "%s: %s" % (type(e).__name__, str(e)[:300]), True
            finally:
                self.inflight -= 1
            t1 = time.time()
            text = "".join(st["parts"])
            usage = st["usage"] or {}
            n_comp, src = usage.get("completion_tokens"), "server"
            if n_comp is None:
                n_comp = (await acount(self.tk, text)) if (self.tk is not None and text) else len(text)
                src = "local"
            rec = {**base, "ts": round(t0, 3), "t_end": round(t1, 3), "seconds": round(t1 - t0, 3),
                   "ttft": None if st["ttft"] is None else round(st["ttft"], 3), "attempt": attempt, "round": rnd,
                   "status": "ok" if err is None else "error", "error": err, "http_status": st["http_status"],
                   "usage_prompt_tokens": usage.get("prompt_tokens"), "usage_completion_tokens": int(n_comp),
                   # EXP-2: prefix-cache hits (server needs --enable-prompt-tokens-details), for cache-aware DET
                   "usage_cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "usage_source": src, "finish_reason": st["finish"], "cached": False, "text": text}
            if err is None:
                if partial or partial_prompt:  # failed attempts before this one: charged with it (DET), also on resume
                    rec.update(wasted_tokens=partial, wasted_prompt_tokens=partial_prompt)
                self.log(rec)
                self.stats["ok"] += 1
                return GenResult(clean_completion(text), int(n_comp), st["finish"] or "stop",
                                 prompt_tokens=usage.get("prompt_tokens"), seconds=t1 - t0,
                                 wasted_tokens=partial, wasted_prompt_tokens=partial_prompt)
            self.log(rec)
            self.stats["error"] += 1
            partial += int(n_comp or 0)
            if st["ttft"] is not None:  # the stream had started, so its prompt was prefilled
                partial_prompt += int(usage.get("prompt_tokens") or n_prompt or 0)
            if not retryable:
                raise GenError(err, partial_tokens=partial, status=st["http_status"],
                               partial_prompt_tokens=partial_prompt)
            if k < self.retries:
                self.stats["retry"] += 1
                await asyncio.sleep(self.backoff[min(k, len(self.backoff) - 1)])
                continue
            if rnd == rounds - 1:  # the retries of the last round are used up
                raise GenError(err, partial_tokens=partial, status=st["http_status"],
                               partial_prompt_tokens=partial_prompt)
            if not await self.wait_health():
                raise ServerDown("%s (server not healthy within %.0f s)" % (err, self.server_wait),
                                 partial_tokens=partial, status=st["http_status"],
                                 partial_prompt_tokens=partial_prompt)
            self.stats["server_wait_ok"] += 1
        raise GenError("unreachable")


# ============================================================================ vLLM /metrics poller
def metrics_root(base_url: str) -> str:
    u = base_url.rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def parse_prometheus(text: str) -> dict:
    """vllm:* samples of a Prometheus text page, histogram buckets and *_created dropped."""
    m = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        try:
            key, value = line.rsplit(" ", 1)
            name = key.split("{", 1)[0]
            if name.endswith("_bucket") or name.endswith("_created"):
                continue
            m[key] = float(value)
        except ValueError:
            continue
    return m


async def poll_metrics(base_url: str, out_path: str, interval: float = 10.0, stop: asyncio.Event | None = None,
                       duration: float | None = None) -> int:
    """Sample <server>/metrics every `interval` s into JSONL ({"t", "ok", "m": {sample: value}}) until `stop` is set
    or `duration` s passed. Returns the number of samples written."""
    import aiohttp
    url = metrics_root(base_url) + "/metrics"
    t_end = time.time() + duration if duration else None
    n = 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as s:
        with open(out_path, "a", encoding="utf-8") as f:
            while True:
                t = time.time()
                try:
                    async with s.get(url) as r:
                        txt = await r.text()
                    rec = {"t": round(t, 3), "ok": r.status == 200, "status": r.status,
                           "m": parse_prometheus(txt) if r.status == 200 else {}}
                except Exception as e:
                    rec = {"t": round(t, 3), "ok": False, "error": repr(e)[:200]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
                if (stop is not None and stop.is_set()) or (t_end is not None and time.time() >= t_end):
                    return n
                wait = max(0.0, interval - (time.time() - t))
                if stop is None:
                    await asyncio.sleep(wait)
                else:
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=wait)
                    except asyncio.TimeoutError:
                        pass


# ============================================================================ EXP-1 runner (--eval, --pilot)
# C5 step 4 pilot gate (10 code-routed tasks) and the plan's G0 smoke (section 4, 10-24 row).
PILOT_GATE = {"code_block_rate": 0.90, "forced_compile_rate": 0.80, "verified_programs": 1, "sandbox_crashes": 0}


def read_jsonl(path: str) -> list[dict]:
    out = []
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        pass
    return out


def gate_report(recs: list[dict], req_records: list[dict], profile: str = "pilot") -> dict:
    """Pilot gate (C5 step 4): code blocks >= 90% of iterations, forced-commit code compiles >= 80%, >= 1 verified
    program, 0 sandbox crashes. G0 smoke (plan section 4): every task gives a parsed code block, the sandbox
    evaluates, usage is counted by the server, no HTTP errors."""
    iters = [it for r in recs for it in r.get("iters", []) if not it.get("skipped")]
    n_it = len(iters)
    n_code = sum(1 for it in iters if it.get("has_code"))
    forced = [it for it in iters if str(it.get("mode", "")).startswith("forced")]
    n_fc = sum(1 for it in forced if it.get("compiles"))
    n_ver = sum(1 for r in recs for c in r.get("candidates", []) if c.get("verified"))
    sb = sum(r.get("sandbox_crashes", 0) for r in recs)
    task_err = sum(1 for r in recs if r.get("error"))
    http_err = sum(1 for q in req_records if q.get("status") == "error")
    ok_reqs = [q for q in req_records if q.get("status") == "ok" and not q.get("cached")]
    no_usage = sum(1 for q in ok_reqs if q.get("usage_source") != "server")
    checks = []

    def chk(name, value, op, thr, note=""):
        passed = {">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "<=": lambda a, b: a <= b}[op](value, thr)
        checks.append({"check": name, "value": value, "op": op, "threshold": thr, "pass": bool(passed), "note": note})

    rate = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    if profile == "g0":
        chk("tasks with a parsed code block", sum(1 for r in recs if any(it.get("has_code") for it in r.get("iters", []))),
            "==", len(recs))
        chk("tasks with a sandbox-evaluated candidate", sum(1 for r in recs if r.get("candidates")), "==", len(recs))
        chk("sandbox crashes", sb, "==", 0)
        chk("requests without server usage", no_usage, "==", 0)
        chk("HTTP errors", http_err, "==", 0)
        chk("task-level errors", task_err, "==", 0)
    else:
        chk("code-block rate (iterations)", rate(n_code, n_it) or 0.0, ">=", PILOT_GATE["code_block_rate"],
            "%d/%d iterations" % (n_code, n_it))
        if forced:
            chk("forced-commit code compiles", rate(n_fc, len(forced)), ">=", PILOT_GATE["forced_compile_rate"],
                "%d/%d forced commits" % (n_fc, len(forced)))
        else:
            checks.append({"check": "forced-commit code compiles", "value": None, "op": ">=",
                           "threshold": PILOT_GATE["forced_compile_rate"], "pass": True, "note": "n/a: no forced commit"})
        chk("verified programs", n_ver, ">=", PILOT_GATE["verified_programs"])
        chk("sandbox crashes", sb, "==", PILOT_GATE["sandbox_crashes"])
    warn = []
    if http_err:
        warn.append("%d failed request attempts (see the request log)" % http_err)
    if no_usage:
        warn.append("%d requests without server usage (tokens counted locally)" % no_usage)
    if task_err:
        warn.append("%d tasks failed outright" % task_err)
    return {"profile": profile, "pass": all(c["pass"] for c in checks), "checks": checks, "warnings": warn,
            "tasks": [r.get("task") for r in recs], "iterations": n_it, "forced_commits": len(forced),
            "verified_programs": n_ver, "http_error_attempts": http_err,
            "sandbox_kinds": dict(collections.Counter(it.get("sandbox") for it in iters if it.get("sandbox")))}


def outcome_record(o: TaskOutcome, task: dict, run_id: str, mode: str, extra: dict | None = None) -> dict:
    rec = {"type": "task", "run": run_id, "task": o.task_id, "mode": mode, "n_test": len(task["test"]),
           "tokens": o.tokens, "prompt_tokens": o.prompt_tokens, "det": round(o.det, 1), "requests": o.requests,
           "seconds": round(o.seconds, 1), "errors": o.errors, "sandbox_crashes": o.sandbox_crashes, "log": o.log,
           "iters": o.iters, "candidates": [cand_record(c) for c in o.candidates], "stop_reason": o.stop_reason,
           "incomplete": o.incomplete, "wasted_tokens": o.wasted_tokens}
    rec.update(extra or {})
    return rec


def add_correctness(rec: dict, outcome: TaskOutcome, sols: list) -> None:
    rk = [code_ranked([outcome], i) for i in range(len(sols))]
    rec["top1_correct"] = [bool(r) and r[0][0] == s for r, s in zip(rk, sols)]
    rec["top2_correct"] = [any(g == s for g, _, _, _ in r[:2]) for r, s in zip(rk, sols)]
    rec["verified_correct"] = [any(g == s for g, _, v, _ in r if v) for r, s in zip(rk, sols)]
    rec["any_verified"] = any(c.verified for c in outcome.candidates)


def _sha1_file(path: str | None) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_ids(a, ch: dict) -> list[str]:
    if getattr(a, "tasks", None):
        ids = [t.strip() for t in a.tasks.split(",") if t.strip()]
    elif a.task_list:
        ids = [line.strip() for line in open(a.task_list, encoding="utf-8") if line.strip()]
    else:
        ids = list(ch)
    missing = [t for t in ids if t not in ch]
    if missing:
        raise SystemExit("tasks not in %s: %s" % (a.challenges, missing[:10]))
    return ids


def parse_caps(s: str | None) -> tuple:
    return tuple(int(x) for x in s.split(",")) if s else R_THINK_CAPS


async def run_eval(a) -> int:
    tk = load_tokens(a.tokenizer, a.template, a.approx_tokens)
    render = make_renderer(a.template)
    ch = json.load(open(a.challenges, encoding="utf-8"))
    sol = json.load(open(a.solutions, encoding="utf-8")) if a.solutions else {}
    ids = load_ids(a, ch)
    caps = parse_caps(a.caps)
    max_iters = a.max_iters
    if a.pilot:
        code_set = ({line.strip() for line in open(a.code_tasks, encoding="utf-8") if line.strip()} if a.code_tasks
                    else {t for t in ids if route_mode(ch[t]) == "code"})
        ids = [t for t in ids if t in code_set][:a.pilot]
        max_iters = a.pilot_iters
    run_id = "%s-%s%s" % (time.strftime("%Y%m%dT%H%M%S"), a.mode, "-pilot" if a.pilot else "")
    cache = CompletionCache(a.requests_log) if a.resume else None
    cfg = {"mode": a.mode, "caps": list(caps), "budget": a.budget, "max_iters": max_iters,
           "ctx_limit": a.max_model_len - CTX_SLACK, "challenges_sha1": _sha1_file(a.challenges)}
    if a.a_compact:  # only then, so an EXP-2 output file still resumes
        cfg["a_compact"] = True
    done = finished_tasks(a.out, cfg) if a.resume and not a.pilot else {}  # a pilot always re-runs (from the cache)
    done = {t: done[t] for t in ids if t in done}
    sb = sandbox_info()
    deadline = time.time() + a.hours * 3600
    header = {"type": "header", "run": run_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv,
              "mode": a.mode, "caps": caps, "budget": a.budget, "max_iters": max_iters, "concurrency": a.concurrency,
              "ctx_limit": a.max_model_len - CTX_SLACK, "pilot": a.pilot, "tasks": ids,
              "challenges": a.challenges, "challenges_sha1": _sha1_file(a.challenges),
              "solutions_sha1": _sha1_file(a.solutions), "template_sha1": _sha1_file(a.template),
              "tokenizer": tk.path, "tokens_exact": tk.exact, "sandbox": sb, "resume_cached": cache.n if cache else 0,
              "resume_skipped": sorted(done)}
    if a.a_compact:
        header["a_compact"] = True
    print("[eval] run %s: %d tasks, caps %s, concurrency %d, sandbox %s (numpy %s), tokenizer %s%s%s"
          % (run_id, len(ids), caps, a.concurrency, sb["network"], sb["numpy"], tk.path or "APPROX",
             ", %d cached completions" % cache.n if cache else "",
             ", %d finished tasks skipped" % len(done) if done else ""), flush=True)
    if not sb["numpy"]:
        print("[eval] WARNING: numpy is not importable in the sandbox (%s)" % sb["python"], flush=True)
    fout = open(a.out, "a", encoding="utf-8")
    fout.write(json.dumps(header) + "\n")
    fout.flush()
    configure_sandbox(a.sandbox_workers)
    ctx_limit = a.max_model_len - CTX_SLACK
    stop = asyncio.Event()
    async with HttpGen(a.base_url, a.model, a.concurrency, a.requests_log, tk, ctx_limit, a.retries, cache, run_id,
                       a.log_prompts, server_wait=a.server_wait, health_interval=a.health_interval,
                       wait_rounds=a.wait_rounds) as gen:
        mtask = asyncio.create_task(poll_metrics(a.base_url, a.metrics_out, a.metrics_interval, stop)) \
            if a.metrics_out else None
        sem = asyncio.Semaphore(a.concurrency)
        t_run = time.time()

        async def one(tid):
            async with sem:
                t0 = time.time()
                try:
                    if a.mode == "R":
                        o = await solve_refine(tid, ch[tid], gen, render, deadline, think_caps=caps, budget=a.budget,
                                               tk=tk, max_iters=max_iters, ctx_limit=ctx_limit)
                    else:
                        o = await solve_agent(tid, ch[tid], gen, render, deadline,
                                              preserve_thinking=not a.drop_thinking,
                                              **({"tk": tk, "ctx_limit": ctx_limit} if a.a_compact else {}))
                    rec = outcome_record(o, ch[tid], run_id, a.mode, {"pilot": bool(a.pilot), "max_iters": max_iters})
                    if tid in sol:
                        add_correctness(rec, o, sol[tid])
                except Exception as e:  # D7: one task never stops the run
                    rec = {"type": "task", "run": run_id, "task": tid, "mode": a.mode, "n_test": len(ch[tid]["test"]),
                           "error": repr(e)[:500], "tokens": 0, "prompt_tokens": 0, "det": 0, "requests": 0,
                           "seconds": round(time.time() - t0, 1), "errors": 1, "sandbox_crashes": 0, "iters": [],
                           "candidates": [], "log": ["task failed: %r" % (e,)], "stop_reason": "task_error",
                           "incomplete": "task_error", "pilot": bool(a.pilot)}
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print("[eval] %s +%.0fm %s tok %d det %.0f%s | %s" % (
                    time.strftime("%H:%M:%S"), (time.time() - t_run) / 60, tid, rec["tokens"], rec["det"],
                    " top2 %s" % rec.get("top2_correct") if "top2_correct" in rec else "",
                    (rec["log"][-1] if rec.get("log") else "")[:120]), flush=True)
                return rec

        recs = [done[t] for t in ids if t in done] + list(await asyncio.gather(*(one(t) for t in ids if t not in done)))
        stop.set()
        if mtask is not None:
            try:
                await asyncio.wait_for(mtask, timeout=40)
            except Exception:
                pass
        http_stats = dict(gen.stats)
        max_inflight = gen.max_inflight
    fout.close()
    n_out = sum(len(r.get("top2_correct", [])) for r in recs)
    solved = sum(sum(r.get("top2_correct", [])) for r in recs)
    toks = sum(r["tokens"] for r in recs)
    det = sum(r["det"] for r in recs)
    summary = {"run": run_id, "tasks": len(recs), "test_outputs": n_out, "solved_outputs_top2": solved,
               "tasks_with_verified_program": sum(1 for r in recs if r.get("any_verified")),
               "generated_tokens": toks, "prompt_tokens": sum(r["prompt_tokens"] for r in recs), "det": round(det),
               "solved_per_1M_det": round(solved / max(1.0, det) * 1e6, 2),
               "iteration_errors": sum(r.get("errors", 0) for r in recs),
               "sandbox_crashes": sum(r.get("sandbox_crashes", 0) for r in recs),
               "http": http_stats, "max_inflight_requests": max_inflight,
               "note": "all 172 eval2 outputs, not the 48 scored ones: run exp1_score.py for H_deploy / rho / G1"}
    print(json.dumps(summary, indent=1), flush=True)
    if a.pilot:
        req_recs = [q for q in read_jsonl(a.requests_log) if q.get("run") == run_id] if a.requests_log else []
        rep = gate_report(recs, req_recs, a.gate)
        rep["run"] = run_id
        path = a.gate_out or (os.path.splitext(a.out)[0] + ".%s_gate.json" % a.gate)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        print("\n[%s gate] %s  (report: %s)" % (a.gate, "PASS" if rep["pass"] else "FAIL -- stop and fix before EXP-1",
                                                path))
        for c in rep["checks"]:
            print("  %-4s %-38s %s %s %s  %s" % ("ok" if c["pass"] else "FAIL", c["check"], c["value"], c["op"],
                                                c["threshold"], c["note"]))
        for w in rep["warnings"]:
            print("  warning:", w)
        return 0 if rep["pass"] else 3
    return 0


def configure_sandbox(workers: int | None) -> None:
    global SANDBOX_WORKERS
    if workers and workers != SANDBOX_WORKERS:
        with _EXEC_LOCK:
            if "sandbox" not in _EXECUTORS:
                SANDBOX_WORKERS = workers


# ============================================================================ EXP-1 phase B: cap replay (--replay)
async def run_replay(a) -> int:
    """Truncate every task's iteration-1 trace (from the request log) at each --replay-caps token count, force-commit
    into code (FORCE_COMMIT_CODE + 6144 tokens), evaluate. A trace that finished naturally within T tokens keeps
    its own result; one shorter than T that was cut by its own cap keeps its real stage-2 result. The equivalent
    think_then_code cap of a truncation at T tokens is T - 6144 (request 1 asks cap + 6144)."""
    tk = load_tokens(a.tokenizer, a.template, a.approx_tokens)
    render = make_renderer(a.template)
    ch = json.load(open(a.challenges, encoding="utf-8"))
    sol = json.load(open(a.solutions, encoding="utf-8")) if a.solutions else {}
    caps = [int(x) for x in a.replay_caps.split(",")]
    reqs = [q for q in read_jsonl(a.requests_log) if q.get("status") == "ok" and not q.get("cached")]
    first: dict = {}
    stage2: dict = {}
    for q in reqs:
        if q.get("iteration") != 1 or "text" not in q:
            continue
        t = q.get("task")
        if q.get("kind") == "think" and t not in first:
            first[t] = q
        elif q.get("kind") in ("force_commit", "continue") and t in first and t not in stage2:
            stage2[t] = q
    wanted = load_ids(a, ch) if (a.task_list or a.tasks) else list(first)
    tasks = [t for t in wanted if t in first]
    print("[replay] %d tasks with an iteration-1 trace, truncation points %s" % (len(tasks), caps), flush=True)
    run_id = "%s-replay" % time.strftime("%Y%m%dT%H%M%S")
    ctx_limit = a.max_model_len - CTX_SLACK
    configure_sandbox(a.sandbox_workers)
    fout = open(a.replay_out, "a", encoding="utf-8")
    fout.write(json.dumps({"type": "header", "run": run_id, "argv": sys.argv, "caps": caps, "tasks": tasks,
                           "source_log": a.requests_log, "challenges_sha1": _sha1_file(a.challenges)}) + "\n")
    async with HttpGen(a.base_url, a.model, a.concurrency, a.replay_requests_log, tk, ctx_limit, a.retries,
                       None, run_id, server_wait=a.server_wait, health_interval=a.health_interval,
                       wait_rounds=a.wait_rounds) as gen:
        sem = asyncio.Semaphore(a.concurrency)

        async def job(tid, T):
            async with sem:
                q = first[tid]
                task = ch[tid]
                rec = {"type": "replay", "run": run_id, "task": tid, "cap": T, "equiv_think_cap": T - R_CODE_CAP,
                       "n_test": len(task["test"])}
                try:
                    prompt = await run_in(token_executor(), refine_prompt, task, [], render)
                    if hashlib.sha1(prompt.encode("utf-8")).hexdigest() != q["prompt_sha1"]:
                        raise RuntimeError("iteration-1 prompt does not match the logged sha1 (other template, "
                                           "challenges file or harness version)")
                    p1 = q.get("usage_prompt_tokens") or q.get("prompt_tokens_local") or await acount(tk, prompt)
                    text = clean_completion(q["text"])
                    ids = await run_in(token_executor(), tk.encode, text)
                    n1 = int(q.get("usage_completion_tokens") or len(ids))
                    if q.get("finish_reason") != "length" and n1 <= T:
                        full, kind, toks, pre = text, "natural", n1, p1
                    elif len(ids) <= T:  # the run's own cap cut it before T: its real stage 2 is the answer
                        s2 = stage2.get(tid)
                        cont = clean_completion(s2["text"]) if s2 else ""
                        if "</think>" not in text:
                            full = text + FORCE_COMMIT_CODE + re.sub(r"^\s*```(?:python|py)?[ \t]*\n", "", cont)
                        else:
                            full = text + cont
                        kind = "reuse"
                        toks = n1 + int((s2 or {}).get("usage_completion_tokens") or 0)
                        pre = p1 + int((s2 or {}).get("usage_prompt_tokens") or (s2 or {}).get("prompt_tokens_local") or 0)
                    else:
                        part = await run_in(token_executor(), tk.decode, ids[:T])
                        forced = "</think>" not in part
                        tail = part + FORCE_COMMIT_CODE if forced else part
                        n_tail = await acount(tk, prompt + tail)
                        budget = max(64, min(R_CODE_CAP, ctx_limit - n_tail))
                        r2 = await gen(prompt + tail, budget, meta={"task": tid, "iteration": 1, "kind": "replay",
                                                                    "cap": T, "prompt_tokens": n_tail})
                        cont = re.sub(r"^\s*```(?:python|py)?[ \t]*\n", "", r2.text) if forced else r2.text
                        full, kind = tail + cont, "replay-forced" if forced else "replay-continued"
                        toks = T + r2.n_tokens
                        pre = p1 + (r2.prompt_tokens if r2.prompt_tokens is not None else n_tail)
                    code = extract_code(split_think(full)[1])
                    rec.update(kind=kind, tokens=toks, prompt_tokens=pre, det=round(toks + DET_PREFILL_WEIGHT * pre, 1),
                               has_code=code is not None, compiles=compiles(code) if code else False)
                    if code:
                        cand = await evaluate_async(code, task)
                        cand.source, cand.iteration, cand.tokens, cand.cum_tokens = "B%d" % T, 1, toks, toks
                        rec["sandbox"] = (cand.sandbox or {}).get("kind")
                        if rec["sandbox"] != "sandbox_error":
                            rec["candidate"] = cand_record(cand)
                            if tid in sol:
                                rec["correct"] = [g == s for g, s in zip(cand.test_grids, sol[tid])]
                except Exception as e:
                    rec["error"] = repr(e)[:300]
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                return rec

        recs = await asyncio.gather(*(job(t, T) for t in tasks for T in caps))
    fout.close()
    for T in caps:
        rs = [r for r in recs if r["cap"] == T]
        print("[replay] T=%5d (think cap %5d): %2d tasks, code %2d, verified %2d, all-correct %2d, tokens %d, "
              "errors %d" % (T, T - R_CODE_CAP, len(rs), sum(1 for r in rs if r.get("has_code")),
                             sum(1 for r in rs if (r.get("candidate") or {}).get("verified")),
                             sum(1 for r in rs if r.get("correct") and all(r["correct"])),
                             sum(r.get("tokens", 0) for r in rs), sum(1 for r in rs if r.get("error"))), flush=True)
    print("[replay] score with: python exp1_score.py ... --replay %s" % a.replay_out)
    return 0


# ============================================================================ sandbox pre-flight (--sandbox-test)
def sandbox_test() -> int:
    """Plan 1.10 item 2 on the rental: infinite loop killed at 5 s, 5 GB allocation fails cleanly, 10 forked children
    die with the process group, 1 MB of stdout swallowed; plus the network block, FSIZE/NOFILE/CPU limits, nice,
    temp-dir cleanup and pool throughput. POSIX-only checks are SKIPped on Windows. Exit 1 if a required check fails."""
    info = sandbox_info(refresh=True)
    posix = os.name == "posix"
    rows = []

    def check(name, ok, detail="", required=True):
        rows.append((name, "PASS" if ok else ("FAIL" if required else "WARN"), detail, required))

    def skip(name, why):
        rows.append((name, "SKIP", why, False))

    print("[sandbox] python %s | prefix %s | network: %s | extra sys.path %s | numpy %s"
          % (info["python"], info["prefix"] or "-", info["network"], info["extra_path"] or "-", info["numpy"]))
    work = tempfile.mkdtemp(prefix="arcsbtest_")
    try:
        res, st = run_program_ex("def transform(g):\n    return [r[::-1] for r in g]\n", [[[1, 2]]])
        check("valid program", res[0]["ok"] and res[0]["grid"] == [[2, 1]], st["kind"])
        res, st = run_program_ex("import numpy as np\ndef transform(g):\n    return np.array(g).T\n", [[[1, 2]]])
        check("numpy importable in the sandbox", res[0]["ok"] and res[0]["grid"] == [[1], [2]],
              (res[0]["error"] or "")[-120:])
        t = time.time()
        res, st = run_program_ex("def transform(g):\n    if g[0][0] == 1:\n        while True:\n            pass\n"
                                 "    return g\n", [[[1]], [[2]]], total_s=30 if posix else 6)
        el = time.time() - t
        if posix:
            check("infinite loop killed at ~5 s per input, next input still runs",
                  (not res[0]["ok"]) and "Timeout" in (res[0]["error"] or "") and res[1]["ok"] and el < 12,
                  "%.1f s, %s" % (el, st["kind"]))
        else:
            check("infinite loop killed by the wall timeout (no SIGALRM here)",
                  (not res[0]["ok"]) and "Timeout" in (res[0]["error"] or ""), "%.1f s" % el)
        res, st = run_program_ex("def transform(g):\n    for i in range(1024):\n        print('x' * 1024)\n"
                                 "    import sys, os\n    sys.stderr.write('e' * 100000)\n"
                                 "    os.write(1, b'y' * 100000)\n    return g\n", [[[3]]])
        check("1 MB of stdout/stderr swallowed", res[0]["ok"] and res[0]["grid"] == [[3]],
              st["kind"] + " " + (res[0]["error"] or "")[-120:])
        res, st = run_program_ex(
            "import socket\ndef transform(g):\n    try:\n        socket.create_connection(('192.0.2.1', 9), timeout=3)\n"
            "        return [[4]]\n    except OSError as e:\n        return [[2]] if 'disabled' in str(e) else [[5]]\n",
            [[[0]]])
        check("socket module blocked (soft guard)", res[0]["ok"] and res[0]["grid"] == [[2]], str(res[0]))
        if posix and info["prefix"]:
            res, st = run_program_ex(
                "import _socket\ndef transform(g):\n    s = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)\n"
                "    s.settimeout(3)\n    try:\n        s.connect(('192.0.2.1', 9))\n        return [[4]]\n"
                "    except OSError as e:\n        return [[1]] if e.errno in (101, 99, 113) else [[3]]\n", [[[0]]])
            check("raw socket has no route (network namespace)", res[0]["ok"] and res[0]["grid"] == [[1]], str(res[0]))
        elif posix:
            check("network namespace (unshare -n / -rn)", False, "unavailable here: model code can reach the "
                  "network through raw sockets; acceptable only on a disposable rental box", required=False)
        else:
            skip("network namespace", "not POSIX")
        if posix:
            res, st = run_program_ex("def transform(g):\n    x = bytearray(5 * 2 ** 30)\n    return g\n", [[[1]]])
            check("5 GB allocation fails cleanly (MemoryError, RLIMIT_AS 4 GB)",
                  (not res[0]["ok"]) and "MemoryError" in (res[0]["error"] or "") and st["kind"] == "ok", st["kind"])
            pidfile = os.path.join(work, "pids.txt")
            prog = ("import os, time\ndef transform(g):\n    pids = []\n    for _ in range(10):\n"
                    "        pid = os.fork()\n        if pid == 0:\n            time.sleep(120)\n            os._exit(0)\n"
                    "        pids.append(pid)\n    with open(%r, 'w') as f:\n        f.write(' '.join(map(str, pids)))\n"
                    "    return g\n" % pidfile)
            t = time.time()
            res, st = run_program_ex(prog, [[[1]]])
            el = time.time() - t
            time.sleep(1.0)
            pids = [int(x) for x in open(pidfile).read().split()] if os.path.exists(pidfile) else []

            def alive(pid):
                try:
                    with open("/proc/%d/status" % pid) as f:
                        return "State:\tZ" not in f.read()
                except OSError:
                    return False
            live = [p for p in pids if alive(p)]
            check("10 forked children die with the process group", res[0]["ok"] and len(pids) == 10 and not live
                  and el < 10, "%d children, %d alive after, %.1f s" % (len(pids), len(live), el))
            res, st = run_program_ex("def transform(g):\n    try:\n        open('big.bin', 'wb').write(b'0' * 2 ** 21)\n"
                                     "        return [[4]]\n    except OSError:\n        return [[1]]\n", [[[0]]])
            check("RLIMIT_FSIZE 1 MB: a 2 MB write fails", res[0]["ok"] and res[0]["grid"] == [[1]], str(res[0])[:120])
            res, st = run_program_ex("def transform(g):\n    fs = []\n    try:\n        for i in range(100):\n"
                                     "            fs.append(open('f%d' % i, 'w'))\n        return [[4]]\n"
                                     "    except OSError:\n        return [[1]]\n", [[[0]]])
            check("RLIMIT_NOFILE 64: 100 open files fail", res[0]["ok"] and res[0]["grid"] == [[1]], str(res[0])[:120])
            res, st = run_program_ex(
                "import os, resource\ndef transform(g):\n    c = resource.getrlimit(resource.RLIMIT_CPU)[0]\n"
                "    a = resource.getrlimit(resource.RLIMIT_AS)[0]\n    n = os.nice(0)\n"
                "    return [[int(c == %d), int(a == %d * 2 ** 20), int(n >= %d)]]\n"
                % (SANDBOX_CPU_S, SANDBOX_MEM_MB, SANDBOX_NICE), [[[0]]])
            check("RLIMIT_CPU %d s, RLIMIT_AS %d MB, nice >= %d seen inside" % (SANDBOX_CPU_S, SANDBOX_MEM_MB, SANDBOX_NICE),
                  res[0]["ok"] and res[0]["grid"] == [[1, 1, 1]], str(res[0])[:120])
        else:
            for name in ("5 GB allocation fails cleanly", "10 forked children die with the process group",
                         "RLIMIT_FSIZE", "RLIMIT_NOFILE", "RLIMIT_CPU / nice"):
                skip(name, "not POSIX (the rental box runs these)")
        cwdfile = os.path.join(work, "cwd.txt")
        res, st = run_program_ex("import os\ndef transform(g):\n    open('scratch.txt', 'w').write('x')\n"
                                 "    open(%r, 'w').write(os.getcwd())\n    return g\n" % cwdfile, [[[1]]])
        cwd = open(cwdfile).read() if os.path.exists(cwdfile) else ""
        check("fresh temp dir per call, removed afterwards", res[0]["ok"] and bool(cwd) and not os.path.exists(cwd),
              cwd)
        res, st = run_program_ex("import os\ndef transform(g):\n    os._exit(3)\n", [[[1]], [[2]]])
        check("a program that exits the process is a program_crash, not a sandbox failure",
              st["kind"] == "program_crash" and not res[0]["ok"], st["kind"])
        t = time.time()
        futs = [sandbox_executor().submit(run_program_ex, "def transform(g):\n    return g\n", [[[1]]] * 8)
                for _ in range(32)]
        oks = sum(1 for f in futs if f.result()[1]["kind"] == "ok")
        el = time.time() - t
        check("32 evaluations through the %d-worker pool" % SANDBOX_WORKERS, oks == 32, "%.1f s total" % el)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print()
    for name, status, detail, _ in rows:
        print("  %-4s %-70s %s" % (status, name, detail))
    failed = [r for r in rows if r[1] == "FAIL"]
    print("\n[sandbox] %s" % ("ALL REQUIRED CHECKS PASS" if not failed else "%d REQUIRED CHECKS FAIL" % len(failed)))
    return 1 if failed else 0


# ============================================================================ self-test (no GPU, no network)
def _selftest():
    task = {"train": [{"input": [[1, 0], [0, 0]], "output": [[0, 1], [0, 0]]},
                      {"input": [[0, 0, 2], [0, 3, 0]], "output": [[2, 0, 0], [0, 3, 0]]}],
            "test": [{"input": [[5, 0, 0, 7]]}]}
    wrong = "def transform(grid):\n    return [row[:] for row in grid]\n"
    right = "def transform(grid):\n    return [row[::-1] for row in grid]\n"
    c = evaluate(wrong, task)
    assert not c.verified and abs(c.train_score - (0.5 + 4 / 6) / 2) < 1e-9, c.train_score
    assert "1/0" in c.feedback and "0/1" in c.feedback, c.feedback
    c = evaluate(right, task)
    assert c.verified and c.test_grids == [[[7, 0, 0, 5]]], c
    bad = evaluate("def transform(grid):\n    return 1/0\n", task)
    assert not bad.verified and "ZeroDivisionError" in bad.feedback
    hang = run_program("def transform(grid):\n    while True: pass\n", [[[1]]], per_input_s=1, total_s=4)
    assert not hang[0]["ok"] and "Timeout" in hang[0]["error"], hang
    noisy = evaluate("print('hello')\ndef transform(grid):\n    print('x')\n    return [row[::-1] for row in grid]\n", task)
    assert noisy.verified, noisy.feedback
    swallow = evaluate("def transform(grid):\n    try:\n        while True: pass\n    except Exception:\n"
                       "        return grid\n", task) if os.name == "posix" else None
    assert swallow is None or not swallow.verified  # a bare `except Exception` cannot eat the per-input timeout
    syn = evaluate("def transform(grid)\n    return grid\n", task)
    assert not syn.verified and "SyntaxError" in syn.feedback and syn.sandbox["kind"] == "load_error", syn.sandbox
    crash = run_program_ex("import os\ndef transform(grid):\n    if grid == [[2]]:\n        os._exit(1)\n"
                           "    return grid\n", [[[1]], [[2]], [[3]]])
    assert crash[1]["kind"] == "program_crash" and crash[0][0]["ok"] and not crash[0][1]["ok"], crash
    assert extract_code("text\n```python\ndef transform(g):\n    return g\n```\n") == "def transform(g):\n    return g"
    assert extract_code("```python\ndef transform(g):\n    return g") == "def transform(g):\n    return g"
    assert extract_code("```python\ndef transform(g):\n    return g", allow_open=False) is None
    calls = parse_tool_calls("<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n"
                             "</function>\n</tool_call>")
    assert calls == [("python", {"code": "print(1)"})], calls
    # D5: compact diff for large grids, wrong rows only
    big = {"train": [{"input": [[0] * 25 for _ in range(20)], "output": [[1] * 25 for _ in range(20)]}],
           "test": [{"input": [[0] * 25 for _ in range(20)]}]}
    near = [[1] * 25 for _ in range(20)]
    near[3][4] = 7
    fb_c = feedback([{"ok": True, "grid": near, "error": None}], big["train"], compact=True)[0]
    fb_f = feedback([{"ok": True, "grid": near, "error": None}], big["train"])[0]
    assert "row 3: 1111[7/1]" in fb_c and fb_c.count("\nrow ") == 1 and len(fb_c) < len(fb_f) / 3, fb_c
    assert task_is_large(big) and not task_is_large(task)

    script = iter([GenResult("thinking..." * 10, 50, "length"),           # iteration 1 hits the think cap
                   GenResult(wrong[:-1] + "\n```", 30, "stop"),          # forced commit -> wrong program
                   GenResult("hmm</think>\n\n```python\n" + right + "```", 40, "stop")])  # iteration 2 fixes it
    seen = []

    async def fake_gen(prompt, max_tokens, meta=None):
        seen.append((max_tokens, (meta or {}).get("kind"), (meta or {}).get("iteration")))
        return next(script)

    def fake_render(msgs, tools=None, **kw):
        return "<|im_start|>user\n" + msgs[-1]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n"

    o = asyncio.run(solve_refine("toy", task, fake_gen, fake_render, time.time() + 60))
    assert [c.verified for c in o.candidates] == [False, True] and o.tokens == 120 and o.requests == 3, o.log
    assert [k for _, k, _ in seen] == ["think", "force_commit", "think"] and [i for _, _, i in seen] == [1, 1, 2], seen
    assert o.candidates[1].cum_tokens == 120 and o.iters[0]["mode"] == "forced" and o.iters[0]["compiles"], o.iters
    att = merge_attempts([[[1, 1, 1, 1]]], 2, code_ranked([o], 0))
    assert att == [[[7, 0, 0, 5]], [[1, 1, 1, 1]]], att

    # D5: a huge prompt is shrunk (feedback first) so that prompt + cap + 12288 fits; an impossible one is skipped
    class Tk(ApproxTokens):
        pass
    prior = [Candidate(code="x = 1\n" * 3000 + right, train_score=0.5 + 0.1 * k, verified=False, test_grids=[None],
                       source="R%d" % k, feedback="", train_results=[{"ok": True, "grid": [[1, 0], [0, 0]], "error": None},
                                                                     {"ok": True, "grid": [[0, 0, 2], [0, 3, 0]],
                                                                      "error": None}]) for k in range(3)]
    req = build_refine_request(task, prior, fake_render, Tk(), 32768, ctx_limit=81904)
    assert req.prompt_tokens + req.cap + R_COMMIT_RESERVE <= 81904 and req.cap == 32768 and req.keep < 3, req.keep
    req = build_refine_request(task, prior, fake_render, Tk(), 32768, ctx_limit=20000)
    assert req.keep == 0 and req.cap == max(0, 20000 - req.prompt_tokens - R_COMMIT_RESERVE - Tk().count(
        FORCE_COMMIT_CODE) - RETOK_SLACK), (req.keep, req.cap)

    # D7: an HTTP 4xx costs one iteration, the chain continues and verifies at iteration 2
    script2 = iter([GenError("HTTP 400: boom", partial_tokens=7, status=400),
                    GenResult("ok</think>\n\n```python\n" + right + "```", 40, "stop")])

    async def flaky_gen(prompt, max_tokens, meta=None):
        x = next(script2)
        if isinstance(x, Exception):
            raise x
        return x
    o3 = asyncio.run(solve_refine("toy", task, flaky_gen, fake_render, time.time() + 60))
    assert o3.errors == 1 and o3.tokens == 47 and o3.candidates and o3.candidates[-1].verified, o3.log
    # a 5xx that survived the retries stops the chain for --resume instead of burning iterations on the same prompt
    script2 = iter([GenError("HTTP 500: boom", partial_tokens=7, status=500)])
    o3 = asyncio.run(solve_refine("toy", task, flaky_gen, fake_render, time.time() + 60))
    assert (o3.stop_reason, o3.incomplete, o3.errors, o3.tokens, len(o3.iters)) == ("server", "server", 1, 7, 1), o3.log

    async def boom_eval(code, t):
        raise RuntimeError("sandbox down")
    script3 = iter([GenResult("a</think>\n\n```python\n" + wrong + "```", 10, "stop"),
                    GenResult("b</think>\n\n```python\n" + right + "```", 10, "stop")])

    async def gen3(prompt, max_tokens, meta=None):
        return next(script3)
    o4 = asyncio.run(solve_refine("toy", task, gen3, fake_render, time.time() + 60, evaluator=boom_eval,
                                  max_iters=2))
    assert o4.sandbox_crashes == 2 and not o4.candidates and len(o4.iters) == 2, o4.log

    async def agent_gen(prompt, max_tokens, meta=None, _s=iter([
            "look</think>\n\n<tool_call>\n<function=python>\n<parameter=code>\ncheck(lambda g: [r[::-1] for r in g])"
            "\n</parameter>\n</function>\n</tool_call>",
            "ok</think>\n\n<tool_call>\n<function=submit_transform>\n<parameter=code>\n" + right +
            "</parameter>\n</function>\n</tool_call>"])):
        return GenResult(next(_s), 25, "stop")
    o2 = asyncio.run(solve_agent("toy", task, agent_gen, fake_render, time.time() + 60))
    assert o2.candidates and o2.candidates[-1].verified, o2.log

    # EXP-2b compaction: 6000-char reasoning per turn fills a window of A_COMPACT_ROOM + 20000 (1 char = 1 token)
    class CharTk:
        exact, path = True, None

        def count(self, text):
            return len(text)

    def full_render(msgs, tools=None, enable_thinking=True, **kw):
        s = "".join("<|im_start|>%s\n%s%s%s<|im_end|>\n" % (
            m["role"], ("<think>\n%s\n</think>\n" % m["reasoning_content"]) if m.get("reasoning_content") else "",
            m.get("content", ""), "".join(c["function"]["arguments"].get("code", "") for c in m.get("tool_calls", [])))
            for m in msgs)
        return s + "<|im_start|>assistant\n<think>\n" + ("\n</think>\n\n" if not enable_thinking else "")

    look = ("x" * 6000 + "</think>\n\n<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n"
            "</function>\n</tool_call>")
    sub = ("ok</think>\n\n<tool_call>\n<function=submit_transform>\n<parameter=code>\n" + right +
           "</parameter>\n</function>\n</tool_call>")
    ctx, prompts = A_COMPACT_ROOM + 20000, []

    def scripted(texts):
        it = iter(texts)

        async def g(prompt, max_tokens, meta=None):
            prompts.append((prompt, (meta or {}).get("kind")))
            if len(prompt) + max_tokens > ctx + A_TURN_CAP:  # what the server would refuse
                raise GenError("prompt of %d tokens leaves no room" % len(prompt), status=400)
            return GenResult(next(it), 25, "stop")
        return g
    o5 = asyncio.run(solve_agent("toy", task, scripted([look] * 6 + [sub]), full_render, time.time() + 60,
                                 tk=CharTk(), ctx_limit=ctx))
    assert any("compacted" in x for x in o5.log) and o5.errors == 0, o5.log
    assert o5.candidates and o5.candidates[-1].verified, o5.log
    assert max(len(p) for p, _ in prompts) + A_COMPACT_ROOM <= ctx + 6200, [len(p) for p, _ in prompts]
    # the forced final submit: not opened inside an unanswered assistant turn
    prompts.clear()
    o6 = asyncio.run(solve_agent("toy", task, scripted([look] * 3 + [sub]), full_render, time.time() + 60,
                                 max_turns=3, tk=CharTk(), ctx_limit=ctx))
    fin = [p for p, k in prompts if k == "final"]
    assert fin and "<think>\n<|im_start|>user" not in fin[0] and o6.candidates[-1].verified, (o6.log, fin[:1])
    print("selftest OK:", o.log, o3.log, o2.log, o5.log)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sandbox-test", action="store_true", help="sandbox pre-flight checks (run on the Linux box)")
    ap.add_argument("--eval", action="store_true", help="EXP-1 phase A (or a pilot / G0 run with --pilot N)")
    ap.add_argument("--replay", action="store_true", help="EXP-1 phase B cap replay from --requests-log")
    ap.add_argument("--metrics", action="store_true", help="only poll <server>/metrics into --metrics-out")
    ap.add_argument("--mode", choices=["R", "A"], default="R")
    ap.add_argument("--drop-thinking", action="store_true", help="Mode A without prefix caching")
    ap.add_argument("--a-compact", action="store_true", help="EXP-2b: Mode A drops earlier reasoning when the window "
                    "runs out (solve_agent tk/ctx_limit) instead of losing the task's remaining turns")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen38")
    ap.add_argument("--template", help="the model's chat_template.jinja")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: next to --template)")
    ap.add_argument("--approx-tokens", action="store_true", help="tests only: count 1 token per character")
    ap.add_argument("--challenges")
    ap.add_argument("--solutions")
    ap.add_argument("--task-list")
    ap.add_argument("--tasks", help="comma-separated task ids (instead of --task-list)")
    ap.add_argument("--code-tasks", help="code-routed task list (pilot selection)")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--caps", help="comma-separated think caps per iteration (default %s)" % (R_THINK_CAPS,))
    ap.add_argument("--budget", type=int, default=R_TASK_TOKEN_BUDGET)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--sandbox-workers", type=int, default=SANDBOX_WORKERS)
    ap.add_argument("--retries", type=int, default=HTTP_RETRIES)
    ap.add_argument("--server-wait", type=float, default=SERVER_WAIT_S,
                    help="after a request's retries fail on 5xx / 429 / a dropped stream, wait up to this many s for "
                         "<server>/health, then re-send it (0: no waiting; the chain stops for --resume)")
    ap.add_argument("--health-interval", type=float, default=HEALTH_INTERVAL_S)
    ap.add_argument("--wait-rounds", type=int, default=SERVER_WAIT_ROUNDS,
                    help="retry rounds per request while /health stays ok (a request-specific 5xx gives up after these)")
    ap.add_argument("--out", default="harness_eval.jsonl")
    ap.add_argument("--requests-log", default=None, help="JSONL of every request (D3); default <out>.requests.jsonl")
    ap.add_argument("--log-prompts", action="store_true", help="also store every prompt text in the request log")
    ap.add_argument("--resume", action="store_true",
                    help="skip tasks already finished in --out under the same config; serve logged completions from "
                         "--requests-log first for the others")
    ap.add_argument("--pilot", type=int, default=0, help="run only the first N code-routed tasks and gate")
    ap.add_argument("--pilot-iters", type=int, default=1)
    ap.add_argument("--gate", choices=["pilot", "g0"], default="pilot")
    ap.add_argument("--gate-out", default=None)
    ap.add_argument("--metrics-out", default=None, help="vLLM /metrics JSONL (poller runs during --eval)")
    ap.add_argument("--metrics-interval", type=float, default=10.0)
    ap.add_argument("--metrics-duration", type=float, default=None, help="--metrics: stop after this many seconds")
    ap.add_argument("--replay-caps", default="8192,16384,24576")
    ap.add_argument("--replay-out", default="exp1_replay.jsonl")
    ap.add_argument("--replay-requests-log", default=None)
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return 0
    if a.sandbox_test:
        return sandbox_test()
    if a.metrics:
        if not a.metrics_out:
            ap.error("--metrics needs --metrics-out")
        try:
            n = asyncio.run(poll_metrics(a.base_url, a.metrics_out, a.metrics_interval, duration=a.metrics_duration))
            print("[metrics] %d samples -> %s" % (n, a.metrics_out))
        except KeyboardInterrupt:
            pass
        return 0
    if a.eval or a.replay:
        for need in ("template", "challenges"):
            if not getattr(a, need):
                ap.error("--%s is required" % need)
        if a.requests_log is None:
            a.requests_log = os.path.splitext(a.out)[0] + ".requests.jsonl"
        if a.replay:
            if a.replay_requests_log is None:
                a.replay_requests_log = os.path.splitext(a.replay_out)[0] + ".requests.jsonl"
            return asyncio.run(run_replay(a))
        return asyncio.run(run_eval(a))
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
