#!/usr/bin/env python3
"""Hybrid phase 2: Qwen3.8-27B (vLLM, TP4 on the 4 L4s) on the outputs NVARC is least sure of.

Runs after NVARC's final selection has written submission.json. Routing uses NVARC's own dumps:
an output goes to Qwen when NVARC produced no candidate or its top grid has fewer than
--route-votes votes (on eval2 this covers 124 of the 139 outputs NVARC fails). NVARC keeps
attempt_1 wherever it had a candidate; Qwen's grid goes into attempt_2 (into attempt_1 where NVARC
had nothing). The NVARC file is only ever rewritten atomically with attempts replaced, so every
failure path leaves a complete, valid submission.json.

Request recipe (measured on a rented 4x L4, G2): arcprize-style prompt, xhigh effort, think cap
45056 tokens, then a forced commit (`</think>` + answer budget) if the trace is still thinking.
The forced commit more than doubles solves vs plain truncation. Late admissions get a smaller cap
so they finish before the deadline; at the final sweep everything still in flight is cut and
force-committed from its partial trace.

v6: optional abort-if-no-progress (--abort-at, default off): a trace still thinking at that many tokens that
has written no new row of the expected output width is cut (NVARC's attempts kept; a blank output gets a cheap
forced commit). merge() keeps a 3+-vote NVARC attempt_2 unless Qwen finished naturally.

v8: --harness R (default off; off = v7 byte for byte, nothing of the v8 section runs) sends every routed task with an
expected test output of >= --code-min-cells cells to ONE Mode R code chain (arc_code_harness.py, written by its own
cell) on the same server: write transform(), run it on the train pairs in a sandbox, retry with cell-diff feedback,
stop at the first verified program. Chains and v7 direct jobs share --concurrency through an iteration-major queue;
see the "v8" section below (GOLD_TRACK_PLAN_2026-10-24 1.2-1.9, critic D6/D8).

v8-A: --harness A runs the same plan with ONE Mode A session per code task instead of a Mode R chain
(arc_code_harness.solve_agent: multi-turn python REPL + submit_transform, preserved-thinking transcript, compaction
when the window runs out; EXP-2/2b). The server then starts with prefix caching (mamba align); if it does not come
up that way, it restarts without it and the v7 direct path runs everything.

v7.3: --route-order r1 (default v7 = version 7's sort) reorders the routed outputs (route_key_r1, FORGE_PLAN row 5),
never the set; an error in the new key keeps that output's v7 key. Logging only: every commit's TTFT and the server's
cached prompt tokens (when it reports them), /proc/uptime at the start, and every answered trace with '!' x 32 in it
(G-C garbage; the records carry no text) go to <records>_timing.jsonl for v8_commit_readout.py; records, log lines and
requests stay version 7's.

v7.3 TB: --inline-commit (default off; off = version 7, nothing below runs) commits inside the stage-1 request: the
patched vllm/v1/sample/thinking_budget_state.py (--tb-patch, installed only over the exact v0.27.1 file, sha-checked)
and --reasoning-config make the server force TB_PHRASE at each request's thinking_token_budget (= version 7's cap), so
there is no ~69K-token re-prefill. Each result is mapped onto version 7's modes for the A3 merge rule; a record whose
phrase is not exactly at the budget is cut there and gets version 7's two-stage commit, and a guard turns TB off for
every new request unless the first --tb-guard forced records are exact. With TB on, an engine-death watchdog restarts
the server once as plain version 7 and requeues the in-flight keys (forge/outside-in/tb_integration.md, sections 0-9).
"""
import argparse, asyncio, bz2, glob, json, os, pickle, re, signal, subprocess, sys, time

T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[qwen +{(time.time() - T0) / 60:.1f}m]", *a, flush=True)


PROMPT_HEAD = (
    "You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or "
    "transformation in the training examples that maps the input to the output, then apply that pattern "
    "to the test input to give a final output.\n\n"
    "Respond in the format of the training output examples\n\n"
)
FORCE_COMMIT = "\n\nI am out of thinking time, so I will commit to my best answer now.\n</think>\n\n"
GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")
A1_ABORT = "a1_abort"  # stream()'s A1 result; never a vLLM finish_reason (its own abort is "abort": v5 handling)
# v7.3 inline commit (TB, FORGE_PLAN row 3): the same commit text minus its trailing blank line, so it ENDS with
# '</think>' (20 tokens with the Qwen3.8 tokenizer, last id 248069); the server forces it at the thinking budget
TB_PHRASE = FORCE_COMMIT.rstrip("\n")
TB_UPSTREAM_SHA = "f73274268a72988a540e7e58ec5bdfb1515fcb689da4bf2e6b60017d8f28f99c"  # vLLM v0.27.1 holder
TB_PATCHED_SHA = "3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0"   # make_tb_patch.py output
TB_PROBE_BUDGET = 512  # PROBE_TB: one budgeted request; the phrase must start at this budget - tp
WD_TICK = 10           # v7.3 engine-death watchdog (TB only): seconds between checks
WD_HEALTH_S = 10       # timeout of one GET /health
RESTART_S = 360        # restart only this long before admit_until (EXP-P warm start 1.9 min, memory release, margin)
RESTART_POLL = 5       # /health poll of the restarted server


class EngineLost(RuntimeError):
    """v7.3 watchdog: a stream lost to the engine (vLLM's error event, or no finish_reason before the stream ended)"""

# ---------------------------------------------------------------- v6 A1: progress signal (frozen rule)
# Vendored from research2/trace_mining/grid_extract.py (parse_row_line) and trace_mining.py (expected_shape),
# unchanged apart from \u escapes for the arrows, so the rule is exactly the one simulated on the G2c traces.
# TRAIL_JUNK is the possessive form (Python >= 3.11; the venv is 3.12), mirrored in grid_extract.py: the original
# "(\s*(alt)\s*)+$" backtracks exponentially on a run of junk tokens followed by another character ('| ' + '. ' * 24
# + '|' took 10 s, each more token doubles it) and watch() runs on the event loop. Each alternative is fixed by its
# first character and none starts with whitespace, so on one line (no "\n", all parse_row_line sees) it strips
# exactly what the original strips, in linear time per start position. The word groups of LABEL_LIKE / LABEL_HEAD
# are possessive for the same reason (a 380-letter run before a row cost 0.66 s, cubic): what may follow a word
# group never starts with a letter, so splitting a word differently or taking fewer words can never match.
ARROWS = ("->", "=>", "\u2192", "\u21d2", "\u27f6")
INNER_LIST = re.compile(r"\[([\d\s,]*)\]")
TRAIL_JUNK = re.compile("(?:\\s*+(?:\\([^()]*\\)|<-.*|\u2190.*|#.*|//.*|\\.\\.\\.|[.;,])\\s*+)++$")
PAYLOAD_END = re.compile(r"(?<![\w.])((?:\d[ \t,]*)+)$")
LABEL_LIKE = re.compile(r"^\W{0,3}(?:[A-Za-z][A-Za-z']*+\s*+){0,3}+\d{0,2}\s*(?:\([^()]*\))?\s*[:=\-|\[\]>]*\s*$")
LABEL_HEAD = re.compile(r"^\W{0,3}((?:[A-Za-z][A-Za-z']*+\s*+){1,3}+)?(\d{1,2})\b")


def _cells(payload):
    p = payload.strip().strip(",").strip()
    if not p:
        return None
    toks = [t for t in re.split(r"[\s,]+", p) if t]
    if len(toks) == 1:
        t = toks[0]
        if not t.isdigit() or len(t) > 30:
            return None
        return [int(c) for c in t]          # compact row "44404" (also a single cell)
    if all(len(t) == 1 and t.isdigit() for t in toks):
        return [int(t) for t in toks]
    return None


def parse_row_line(line):
    """-> (label_key, label_idx, row) or None."""
    s = line.strip()
    if not s or len(s) > 400:
        return None
    s = TRAIL_JUNK.sub("", s)
    row, prefix = None, None
    if s.endswith("]") or s.endswith("],") or s.endswith("]]"):
        ms = list(INNER_LIST.finditer(s))
        if ms:
            m = ms[-1]
            tail = s[m.end():]
            if re.fullmatch(r"[\]\s,]*", tail):
                row = _cells(m.group(1))
                prefix = s[:m.start()]
    if row is None:
        m = PAYLOAD_END.search(s)
        if m:
            row = _cells(m.group(1))
            prefix = s[:m.start()]
    if row is None or not (1 <= len(row) <= 30):
        return None
    has_arrow = any(a in prefix for a in ARROWS)
    if not (has_arrow or LABEL_LIKE.match(prefix) or re.fullmatch(r"[\[\s]*", prefix)):
        return None
    key, idx = None, None
    mh = LABEL_HEAD.match(s)
    if mh and (mh.group(1) or re.match(r"^\W{0,3}\d{1,2}\s*[:=)\]]|^\W{0,3}\d{1,2}\s+\[", s)):
        key = (mh.group(1) or "#").strip().lower()
        idx = int(mh.group(2))
    return key, idx, row


def shape(g):
    return len(g), len(g[0])


def expected_shape(task, ti):
    """Deployable output-shape guess from the train pairs only (no gold)."""
    tr = task["train"]
    tin = task["test"][ti]["input"]
    if all(shape(p["input"]) == shape(p["output"]) for p in tr):
        return shape(tin), "same-as-input"
    outs = {shape(p["output"]) for p in tr}
    if len(outs) == 1:
        return outs.pop(), "constant"
    rh = {(shape(p["output"])[0] / shape(p["input"])[0]) for p in tr}
    rw = {(shape(p["output"])[1] / shape(p["input"])[1]) for p in tr}
    if len(rh) == 1 and len(rw) == 1:
        h, w = shape(tin)[0] * rh.pop(), shape(tin)[1] * rw.pop()
        if h == int(h) and w == int(w) and 0 < h <= 30 and 0 < w <= 30:
            return (int(h), int(w)), "ratio"
    return None, "unknown"


def prompt_rows(task):
    """Every row of every train input/output and test input (the simulation's prompt-grid set)."""
    grids = [p["input"] for p in task["train"]] + [p["output"] for p in task["train"]] + [p["input"] for p in task["test"]]
    return {tuple(r) for g in grids for r in g}


def new_rows(text, W, prow):
    """Distinct rows written in the thinking that are no prompt-grid row, >= 2 cells, of width W if W is known.
    Only complete lines count: the simulation placed a row at the token that ends its line."""
    t = text.split("</think>")[0]
    out = set()
    for ln in t[:t.rfind("\n") + 1].split("\n"):
        pr = parse_row_line(ln)
        if pr and tuple(pr[2]) not in prow and len(pr[2]) >= 2 and (W is None or len(pr[2]) == W):
            out.add(tuple(pr[2]))
    return out


def jgrid(g):
    return "[" + ",\n".join(json.dumps(r) for r in g) + "]"


def build_text(task, test_idx):
    parts = [PROMPT_HEAD, "--Training Examples--"]
    for i, p in enumerate(task["train"]):
        parts.append(f"--Example {i}-- \n\n INPUT: \n\n{jgrid(p['input'])}\n\nOUTPUT: \n\n{jgrid(p['output'])}\n")
    parts += ["--End of Training Examples--\n", "--Test Input--", jgrid(task["test"][test_idx]["input"]),
              "--End of Test Input--\n", "Your response:"]
    return "\n".join(parts)


def valid_grid(g):
    return (isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(r, list) and 0 < len(r) <= 30 for r in g)
            and len({len(r) for r in g}) == 1 and all(isinstance(c, int) and 0 <= c <= 9 for r in g for c in r))


def parse_grid(text):
    """Last rectangular 0-9 grid in the answer: JSON first, then trailing rows of digits."""
    best = None
    for m in GRID_RE.finditer(text):
        try:
            g = json.loads(m.group(0))
        except Exception:
            continue
        if valid_grid(g):
            best = g
    if best is not None:
        return best
    rows = []
    for line in text.strip().splitlines()[::-1]:
        s = line.strip().replace(" ", "")
        if s and s.isdigit():
            rows.append([int(c) for c in s])
        elif rows:
            break
    rows = rows[::-1]
    return rows if rows and valid_grid(rows) else None


# ---------------------------------------------------------------- routing from NVARC dumps
def nvarc_votes(store):
    """{output_key: votes of NVARC's most-voted grid}; outputs without readable dumps are absent."""
    votes = {}
    if not os.path.isdir(store):
        return votes
    grids = {}
    for fn in os.listdir(store):
        if fn.startswith("_"):
            continue
        try:
            with bz2.BZ2File(os.path.join(store, fn)) as f:
                outs = list(pickle.load(f))
        except Exception:
            continue
        d = grids.setdefault(fn.split(".")[0], {})
        for s in outs:
            try:
                h = tuple(map(tuple, s["solution"]))
            except Exception:
                continue
            d[h] = d.get(h, 0) + 1
    for k, d in grids.items():
        if d:
            votes[k] = max(d.values())
    return votes


R1_BIG_CELLS = 600   # v7.3 r1 (cand-big-last, bm8 rule B): a candidate with an expected output this big goes last
R1_LONG_MIN = 13950  # v7.3 r1 (v0-single-test-first): route-tokens (= 14,000 templated) of a "long" single-test blank


def route_key_r1(task, ti, v, n, stats=None):
    """v7.3 --route-order r1 (FORGE_PLAN row 5, forge/routing-order/route_patch.py): candidate tier first as in v7
    (votes, then prompt tokens) but expected outputs of >= R1_BIG_CELLS cells last inside it; no-candidate tier:
    single-test outputs (w = 1 under per-task scoring) before multi-test ones (w = 1/2), and among the single-test ones
    prompts of >= R1_LONG_MIN route-tokens first. Any exception -> the output's v7 key, whose leading 0 sorts it ahead
    of every r1 key (route_patch's rule: an error can move an output up, never out of the queue)."""
    try:
        exp, _ = expected_shape(task, ti)
        multi = len(task["test"]) > 1
        big = int(v > 0 and exp is not None and exp[0] * exp[1] >= R1_BIG_CELLS)
        long1 = v == 0 and not multi and n >= R1_LONG_MIN
        return (1, 1 if v == 0 else 0, big, int(v == 0 and multi), int(not long1), v, n)
    except Exception:
        if stats is not None:
            stats["errors"] = stats.get("errors", 0) + 1
        return (0, 1 if v == 0 else 0, 0, 0, 0, v, n)


def route(tasks, votes, route_votes, tok, order="v7", stats=None):
    """Outputs for Qwen, best expected gain first. G2 (98 NVARC-failed eval2 outputs, 45K cap): Qwen solves
    32% where NVARC has a low-vote candidate (47% at 1 vote) but only 18% where NVARC has none, in both
    prompt-size halves. So: NVARC candidate with fewest votes first, then no-candidate outputs (which on
    the hidden set also include the tasks NVARC never reached), shortest prompt first within each tier.
    v7.3: order "r1" only reorders (route_key_r1; errors counted in stats["errors"]), the routed set is the same;
    "v7" (the default) is version 7's sort."""
    items = []
    for tid, t in tasks.items():
        for i in range(len(t["test"])):
            k = f"{tid}_{i}"
            v = votes.get(k, 0)
            if v < route_votes:
                n = len(tok(build_text(t, i))["input_ids"])
                if order == "r1":
                    items.append((route_key_r1(t, i, v, n, stats), v, n, k))
                else:
                    items.append((1 if v == 0 else 0, v, n, k))
    items.sort()
    return [(k, v, n) for _, v, n, k in items]


# ---------------------------------------------------------------- submission merge
def merge(sub_path, answers, votes, modes=None):
    """Rewrite sub_path atomically with Qwen grids: attempt_2 where NVARC had a candidate (unless it
    equals attempt_1), attempt_1 where NVARC had none. Returns the number of attempts changed.
    v6 A3: at >= 3 NVARC votes, attempt_2 alone is right 18% of the time against ~10% for a forced Qwen
    commit and 64-75% for a natural finish, so only a natural Qwen answer replaces it there."""
    with open(sub_path) as f:
        sub = json.load(f)
    changed = apply_answers(sub, answers, votes, modes)
    with open(sub_path + ".qtmp", "w") as f:
        json.dump(sub, f)
    os.replace(sub_path + ".qtmp", sub_path)
    return changed


def apply_answers(sub, answers, votes, modes=None):
    """merge()'s rule on an in-memory submission (v8: merge_v8 applies it to NVARC's file as read at the start)."""
    modes = modes or {}
    changed = 0
    for k, g in answers.items():
        tid, idx = k.rsplit("_", 1)
        idx = int(idx)
        if tid not in sub or idx >= len(sub[tid]) or not valid_grid(g):
            continue
        e = sub[tid][idx]
        if votes.get(k, 0) > 0:
            if votes[k] >= 3 and modes.get(k) != "natural":
                continue
            if g != e.get("attempt_1") and e.get("attempt_2") != g:
                e["attempt_2"] = g
                changed += 1
        elif e.get("attempt_1") != g:
            e["attempt_1"] = g
            changed += 1
    return changed


# ---------------------------------------------------------------- vLLM server
def find_model(pattern):
    for c in sorted(glob.glob(pattern, recursive=True)):
        d = os.path.dirname(c)
        if os.path.exists(os.path.join(d, "chat_template.jinja")):
            return d
    return None


def install_fp8_configs(src):
    """v7.1: copy L4-tuned Triton block-FP8 GEMM configs (EXP-F; vLLM 0.27.1 ships none for the L4) into the venv's
    vllm/model_executor/layers/quantization/utils/configs/, where the server looks them up by shape and device name.
    Only a speed-up: any failure leaves vLLM on its default config."""
    try:
        import importlib.util, shutil
        spec = importlib.util.find_spec("vllm")
        dst = os.path.join(os.path.dirname(spec.origin), "model_executor", "layers", "quantization", "utils", "configs")
        names = sorted(f for f in os.listdir(src) if f.endswith(".json") and "device_name=NVIDIA_L4" in f)
        for f in names:
            json.load(open(os.path.join(src, f)))  # a corrupt file must not reach the server
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
        log(f"fp8 configs: {len(names)} L4 files installed into {dst}")
        return len(names)
    except Exception as e:
        log("fp8 configs not installed:", repr(e)[:200])
        return 0


# ---- v7.3 TB: the patched thinking-budget holder (vendored from forge/outside-in/bench_tb.py; stdlib only)
def _sha256(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _tb_holder(site_packages):
    return os.path.join(site_packages, "vllm", "v1", "sample", "thinking_budget_state.py")


def _clear_pyc(dst):
    d = os.path.join(os.path.dirname(dst), "__pycache__")
    if os.path.isdir(d):
        for pyc in os.listdir(d):
            if pyc.startswith("thinking_budget_state."):
                os.remove(os.path.join(d, pyc))


def vllm_site_packages():
    """site-packages of the vLLM the server runs: qwen_phase runs under the server's venv python (/tmp/qenv)"""
    import importlib.util
    return os.path.dirname(os.path.dirname(importlib.util.find_spec("vllm").origin))


def install_tb_patch(site_packages, patched_src):
    """Copy the patched holder over the venv's file only if patched_src has TB_PATCHED_SHA (a truncated cell cannot
    reach the server) and the venv has the exact v0.27.1 file (or already holds the patched file with the v0.27.1
    original kept beside it as .orig). Returns bool; on False the venv keeps (or gets back) the original and the
    reason is logged. Must run before the server starts: every engine process imports the module once."""
    import shutil
    dst = _tb_holder(site_packages)
    try:
        if _sha256(patched_src) != TB_PATCHED_SHA:
            log(f"inline commit: {patched_src} is not the patched holder (sha {_sha256(patched_src)[:16]})")
            restore_tb_patch(site_packages)
            return False
        cur = _sha256(dst)
        if cur == TB_PATCHED_SHA and os.path.exists(dst + ".orig") and _sha256(dst + ".orig") == TB_UPSTREAM_SHA:
            return True
        if cur != TB_UPSTREAM_SHA:
            log(f"inline commit: the venv holder is not vLLM v0.27.1's (sha {cur[:16]}), not patched")
            restore_tb_patch(site_packages)
            return False
        shutil.copyfile(dst, dst + ".orig")
        shutil.copyfile(patched_src, dst)
        _clear_pyc(dst)
        if _sha256(dst) != TB_PATCHED_SHA:
            raise RuntimeError("patched copy differs")
        return True
    except Exception as e:
        log("inline commit: patch install failed:", repr(e)[:200])
        restore_tb_patch(site_packages)
        return False


def restore_tb_patch(site_packages):
    """Put the v0.27.1 original back (no-op when it is already there). True if the venv file is the original."""
    import shutil
    dst = _tb_holder(site_packages)
    try:
        if _sha256(dst) != TB_UPSTREAM_SHA and os.path.exists(dst + ".orig") and _sha256(dst + ".orig") == TB_UPSTREAM_SHA:
            shutil.copyfile(dst + ".orig", dst)
            _clear_pyc(dst)
        return _sha256(dst) == TB_UPSTREAM_SHA
    except Exception:
        return False


def wait_gpu_free(limit=120.0):
    """v7.3 watchdog: until nvidia-smi shows < 1,500 MiB used on every GPU (as main() before the first start), at most
    limit s; [] at once if nvidia-smi is missing. Returns the last reading."""
    t, used = time.time(), []
    while time.time() - t < limit:
        try:
            used = [int(x) for x in subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=30).stdout.split()]
        except FileNotFoundError:
            return []
        except Exception:
            used = []
        if used and max(used) < 1500:
            break
        time.sleep(5)
    return used


def start_server(args):
    if getattr(args, "fp8_configs", ""):
        install_fp8_configs(args.fp8_configs)
    env = dict(os.environ, VLLM_ATTENTION_BACKEND="TRITON_ATTN", VLLM_USE_FLASHINFER_SAMPLER="0",
               PYTORCH_ALLOC_CONF="expandable_segments:True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", HF_HOME="/tmp/hf_home")
    env.pop("PYTHONPATH", None)  # Kaggle utility-script dirs must not shadow the venv's packages
    env.update(json.loads(args.server_env))
    drv = "/usr/local/nvidia/lib64"
    if os.path.isdir(drv):  # Kaggle: the real driver's libcuda must win over any bundled stub
        env["LD_LIBRARY_PATH"] = drv + ":" + env.get("LD_LIBRARY_PATH", "")
    spec = {"method": "mtp", "num_speculative_tokens": args.nspec, "attention_backend": "TRITON_ATTN"}
    cmd = [os.path.join(os.path.dirname(sys.executable), "vllm"), "serve", args.model_dir,
           "--served-model-name", "qwen38", "--tensor-parallel-size", "4", "--kv-cache-dtype", "fp8",
           "--attention-backend", "TRITON_ATTN", "--max-model-len", str(args.max_model_len),
           "--max-num-seqs", str(args.concurrency), "--gpu-memory-utilization", str(args.gpu_mem),
           "--reasoning-parser", "qwen3", "--port", str(args.port), "--language-model-only"]
    if args.nspec > 0:
        cmd += ["--speculative-config", json.dumps(spec)]
    if args.max_num_batched_tokens > 0:
        cmd += ["--max-num-batched-tokens", str(args.max_num_batched_tokens)]
    if getattr(args, "prefix_cache", False):  # v8-A: Mode A transcripts only grow, so each turn reuses the last prefix
        cmd += ["--enable-prefix-caching", "--no-async-scheduling", "--mamba-cache-mode", "align"]
    if getattr(args, "inline_commit", False):  # v7.3 TB: the server forces TB_PHRASE at each request's thinking budget
        cmd += ["--reasoning-config", json.dumps({"reasoning_start_str": "<think>", "reasoning_end_str": TB_PHRASE})]
        env["VLLM_USE_V2_MODEL_RUNNER"] = "0"  # thinking_token_budget is V1-only (no-op for Qwen3.8: hybrid -> V1)
    logf = open(args.server_log, "w")
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)


def stop_server(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def kill_group(proc):
    """v7.3 TB restart paths only (after stop_server): SIGKILL whatever is left of the server's process group.
    stop_server waits for the API server process alone; an engine or worker process that outlives it (stuck in CUDA or
    NCCL after a crash) keeps its GPU memory, and the plain restart then fails vLLM's free-memory check. Never raises."""
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass


# ---------------------------------------------------------------- client
class Runner:
    def __init__(self, args, tok, tasks, votes, session):
        self.a, self.tok, self.tasks, self.votes, self.s = args, tok, tasks, votes, session
        self.answers, self.records, self.inflight = {}, [], {}
        self.modes, self.n_abort = {}, 0  # v6: finish mode per answered key (A3 merge), A1 abort count
        self.timing = []  # v7.3 logging: one entry per commit (note_commit), written next to the records
        self.rate = args.seq_rate_prior  # tokens/s per sequence, refined from finished requests
        self.fc = len(tok(FORCE_COMMIT, add_special_tokens=False)["input_ids"])
        # v7.3 TB (--inline-commit): "on" decides what each NEW request sends; records carry the tb fields only when the
        # run started with TB on (tb_used). wd: the engine-death watchdog runs (main_async sets it; TB only)
        self.tb = {"on": False, "forced": 0, "exact": 0, "fallback": 0}
        self.tb_used, self.wd, self.n_lost = False, False, 0
        self.orphans, self.wd_tries = set(), {}  # watchdog: keys whose stream was lost, kept in self.inflight
        if getattr(args, "inline_commit", False):
            try:
                self.tb_ids = tok(TB_PHRASE, add_special_tokens=False)["input_ids"]
                self.close_id = tok.convert_tokens_to_ids("</think>")
                self.open_id = tok.convert_tokens_to_ids("<think>")
                ok = len(self.tb_ids) > 1 and self.tb_ids[-1] == self.close_id
            except Exception:
                ok = False
            self.tb["on"] = self.tb_used = ok
            if not ok:
                log("inline commit OFF: TB_PHRASE does not tokenize to ... + '</think>'; version 7 two-stage commit")

    def length_cap(self, prompt):
        """Thinking tokens that fit: the TEMPLATED prompt (what the server counts; route() counts ~52 fewer)
        + thinking + the forced-commit text + the answer budget + slack must stay within max_model_len (v5)."""
        return self.a.max_model_len - len(self.tok(prompt)["input_ids"]) - self.a.answer_cap - self.fc - 128

    def prompt(self, key):
        tid, idx = key.rsplit("_", 1)
        msg = [{"role": "user", "content": build_text(self.tasks[tid], int(idx))}]
        return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True, reasoning_effort=self.a.effort)

    async def stream(self, prompt, max_tokens, st, watch=None, budget=None):
        """v6 A1: with `watch`, usage comes on every chunk and, once st["tokens"] reaches --abort-at while the
        trace is still running, watch(text) is asked once; False -> close the stream (vLLM aborts the request
        on disconnect, as at the sweep) and return A1_ABORT.
        v7.3 TB: with `budget`, the request carries thinking_token_budget (the server forces TB_PHRASE there) and asks
        for the output token ids (st["ids"], for the exact placement check). With the watchdog on (self.wd), vLLM's
        error event or a stream without a finish_reason raises EngineLost instead of returning fin None."""
        opts = {"include_usage": True}
        if watch:
            opts["continuous_usage_stats"] = True
        body = {"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
                "top_k": 20, "skip_special_tokens": False, "stream": True, "stream_options": opts}
        if budget is not None:
            body.update(thinking_token_budget=budget, return_token_ids=True)
        fin = None
        async with self.s.post(self.a.url + "/v1/completions", json=body) as r:
            if r.status != 200:  # v5: a rejected request used to come back as an empty answer
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
            async for raw in r.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if self.wd and (ev.get("error") or ev.get("object") == "error"):  # v7.3: the EngineDeadError event
                    raise EngineLost("error event: " + data[:200])
                if ev.get("usage"):
                    st["tokens"] = ev["usage"].get("completion_tokens", st["tokens"])
                    st["usage"] = True
                    ptd = ev["usage"].get("prompt_tokens_details")  # v7.3 logging: prefix-cache hits, if reported
                    if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                        st["cached"] = ptd["cached_tokens"]
                if "t_first" not in st and ev.get("choices"):  # v7.3 logging: the first streamed chunk (TTFT)
                    st["t_first"] = time.time()
                for ch in ev.get("choices", []):
                    st["text"] += ch.get("text") or ""
                    if budget is not None:  # v7.3 TB: each chunk carries its delta token ids
                        st.setdefault("ids", []).extend(ch.get("token_ids") or [])
                    if ch.get("finish_reason"):
                        fin = ch["finish_reason"]
                if watch and fin is None and not st.get("checked"):
                    n = st["tokens"]
                    # no per-chunk usage: count locally, only past the shortest possible text (>= 1.76 chars/token)
                    if not st.get("usage") and len(st["text"]) > 1.7 * self.a.abort_at \
                            and len(st["text"]) >= st.get("next_count", 0):
                        n = st["tokens"] = len(self.tok(st["text"], add_special_tokens=False)["input_ids"])
                        st["next_count"] = len(st["text"]) + max(1024, self.a.abort_at // 10)
                    if n >= self.a.abort_at:
                        st["checked"] = True
                        try:
                            going = watch(st["text"])
                        except Exception:  # the progress check must never cost a trace
                            going = True
                        if not going:
                            r.close()
                            return A1_ABORT
        if self.wd and fin is None:  # v7.3: version 7 would book a truncated trace as 'natural' here
            raise EngineLost("stream ended without a finish_reason")
        return fin

    async def commit(self, prompt, st, budget, key=None, via="stage2"):
        """Finish an answer from a (possibly partial) trace: continue if thinking closed, else force.
        v7.3: key and via only label this commit's timing line (note_commit)."""
        text = st["text"]
        tail = text if "</think>" in text else text + FORCE_COMMIT
        # v5: vLLM rejects prompt + max_tokens > max_model_len. Clamp the answer budget to the room the real
        # (re-tokenized) stage-2 prompt leaves, and if even 1024 tokens do not fit, drop the end of the trace.
        room = self.a.max_model_len - len(self.tok(prompt + tail)["input_ids"]) - 16
        if room < 1024:
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            text = self.tok.decode(ids[:max(0, len(ids) - (1024 - room) - 64)])
            tail = text + FORCE_COMMIT
            room = self.a.max_model_len - len(self.tok(prompt + tail)["input_ids"]) - 16
        budget = max(64, min(budget, room))
        st2 = {"text": "", "tokens": 0}
        t_req = time.time()
        await self.stream(prompt + tail, budget, st2)
        self.note_commit(key, via, st, self.a.max_model_len - 16 - room, t_req, st2)
        return tail + st2["text"], st2["tokens"]

    def note_commit(self, key, via, st, n_in, t_req, st2):
        """v7.3 logging for the commit-test readout (nothing reads it at run time): TTFT = request sent -> first
        streamed chunk (the re-prefill of prompt + trace), the server's cached prompt tokens when it reports them
        (absent otherwise). Written by write_timing(); never raises."""
        try:
            e = {"key": key, "via": via, "forced": "</think>" not in st["text"], "prompt_tokens": n_in,
                 "t": round(t_req - T0, 1), "seconds": round(time.time() - t_req, 3), "tokens": st2["tokens"]}
            if st2.get("t_first") is not None:
                e["ttft"] = round(st2["t_first"] - t_req, 3)
            if st2.get("cached") is not None:
                e["cached_tokens"] = st2["cached"]
            self.timing.append(e)
        except Exception:
            pass

    def finish(self, key, text, rec):
        g = parse_grid(text.rsplit("</think>", 1)[-1])
        rec.update(parsed=g is not None, seconds=round(time.time() - rec["t0"], 1))
        self.modes[key] = rec.get("mode")  # v6 A3: merge() lets only a natural finish displace a 3+-vote attempt_2
        if g is not None:
            self.answers[key] = g
        self.records.append(rec)
        self.note_garbage(key, text, rec)

    def note_garbage(self, key, text, rec):
        """v7.3 logging for G-C 'garbage 0' (FORGE_PLAN section 3): '!' x 32 anywhere in an answered trace (stage 1 +
        commit; the vLLM failure mode bench_multi counts) -> a {"type": "garbage"} line in the timing file, because
        qwen_records.jsonl has no text. Never raises."""
        try:
            i = text.find("!" * 32)
            if i >= 0:
                self.timing.append({"type": "garbage", "key": key, "mode": rec.get("mode"), "at_char": i})
        except Exception:
            pass

    async def solve(self, key, n_prompt):
        prompt = self.prompt(key)
        remaining = self.a.sweep_at - time.time()
        cap_time = int(max(0, remaining - 60) * self.rate * 0.85)  # tokens this sequence can still make
        cap = max(512, min(self.a.think_cap, self.length_cap(prompt), cap_time))
        st = {"text": "", "tokens": 0}
        rec = {"key": key, "votes": self.votes.get(key, 0), "prompt_tokens": n_prompt, "cap": cap, "t0": time.time()}
        watch = None
        if self.a.abort_at > 0:  # v6 A1: abort-if-no-progress, checked once at --abort-at thinking tokens
            try:
                tid, idx = key.rsplit("_", 1)
                exp, _ = expected_shape(self.tasks[tid], int(idx))
                W, prow = (exp[1] if exp else None), prompt_rows(self.tasks[tid])
                watch = lambda t: "</think>" in t or len(new_rows(t, W, prow)) >= self.a.abort_min_rows
            except Exception:
                watch = None
        self.inflight[key] = (prompt, st, rec)
        use_tb = self.tb["on"]  # v7.3 TB, per request: the guard only changes what NEW requests send
        if self.tb_used:
            rec["tb"] = use_tb
        try:
            if use_tb:
                fin = await self.stream_tb(prompt, cap, st, watch, rec)
                use_tb = rec["tb"]  # False if the server refused the budget (redone as version 7)
            else:
                fin = await self.stream(prompt, cap, st, watch)
            rec.update(stage1=st["tokens"], finish=fin)
            text = st["text"]
            if fin == A1_ABORT:  # NVARC candidate: keep its attempts; blank: a cheap forced commit
                self.n_abort += 1
                rec["mode"] = "aborted"
                if rec["votes"] == 0 and not self.a.no_abort_commit_blank:
                    text, n2 = await self.commit(prompt, st, self.a.sweep_answer_cap, key, "abort")
                    rec["stage2"] = n2
                    self.inflight.pop(key, None)
                    self.finish(key, text, rec)
                else:
                    self.inflight.pop(key, None)
                    rec.update(parsed=False, seconds=round(time.time() - rec["t0"], 1))
                    self.records.append(rec)
                return
            if use_tb:
                text = await self.classify_tb(key, prompt, cap, st, rec, fin)
            elif fin == "length":
                text, n2 = await self.commit(prompt, st, self.a.answer_cap, key)
                rec.update(stage2=n2, mode="continued" if "</think>" in st["text"] else "forced")
            else:
                rec["mode"] = "natural"
            el = time.time() - rec["t0"]
            # v7.3 TB: the estimator keeps version 7's meaning (thinking tokens over the whole request time)
            n1 = min(st["tokens"], cap) if use_tb else st["tokens"]
            if n1 > 2000 and el > 60:
                self.rate = 0.8 * self.rate + 0.2 * (n1 / el)
            self.inflight.pop(key, None)
            self.finish(key, text, rec)
        except asyncio.CancelledError:  # deadline: stays in self.inflight so sweep() can commit it
            raise
        except Exception as e:
            if self.wd and self.engine_error(key, e, rec):  # v7.3 watchdog: kept in self.inflight for a recommit
                return
            self.inflight.pop(key, None)
            rec.update(error=repr(e)[:200])
            self.records.append(rec)

    # ---- v7.3 TB: the in-stream commit
    def tp_of(self, prompt):
        """Thinking tokens already in the prompt after its last '<think>' (they count against the budget; 1 for
        version 7's template, which ends '<think>\\n')."""
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        for i in range(len(ids) - 1, -1, -1):
            if ids[i] == self.open_id:
                return len(ids) - i - 1
        return 0

    def tb_off(self, why):
        if self.tb["on"]:
            self.tb["on"] = False
            log(f"inline commit OFF for every new request ({why}): version 7 two-stage commit")

    def tb_check(self, exact):
        """The runtime guard: a forced record without the phrase exactly at the budget among the first --tb-guard
        turns TB off for every new request (no restart; requests in flight finish and are classified as usual)."""
        g = getattr(self.a, "tb_guard", 3)
        self.tb["forced"] += 1
        self.tb["exact"] += bool(exact)
        self.tb["fallback"] += not exact
        if not exact and self.tb["forced"] <= g:
            self.tb_off(f"forced record {self.tb['forced']} has no phrase at the budget")
        elif exact and self.tb["forced"] == g and self.tb["on"]:
            log(f"inline commit: guard passed ({g}/{g} forced records exact)")

    def ends_phrase(self, ids, i):
        """ids[i] (a '</think>') is the last token of TB_PHRASE: the server's forced commit, wherever it landed"""
        n = len(self.tb_ids)
        return i >= n - 1 and ids[i - n + 1:i + 1] == self.tb_ids

    def tb_trim(self, st):
        """A budgeted trace cut inside the forced phrase (no '</think>' yet) goes back to the budget position, so a
        two-stage commit appends FORCE_COMMIT to the thinking, not to half a phrase. No-op for version 7's traces."""
        try:
            ids, p0 = st.get("ids"), st.get("p0")
            if p0 is not None and ids and len(ids) > p0 and "</think>" not in st["text"]:
                st["text"] = self.tok.decode(ids[:p0])
        except Exception:
            pass

    async def stream_tb(self, prompt, cap, st, watch, rec):
        """Stage 1 with the inline commit: ONE request, thinking_token_budget = version 7's cap, max_tokens = cap + the
        phrase + the answer cap (length_cap already reserves FORCE_COMMIT's 21 tokens). An HTTP error on it (a server
        that refuses budgets) turns TB off and redoes this key as version 7's stage 1; only if that fails too does the
        error record apply."""
        st["p0"] = cap - self.tp_of(prompt)  # output index where the server starts the phrase
        try:
            return await self.stream(prompt, cap + len(self.tb_ids) + self.a.answer_cap, st, watch, budget=cap)
        except RuntimeError as e:
            if isinstance(e, EngineLost) or not str(e).startswith("HTTP "):
                raise
            self.tb_off(f"{str(e)[:8]} on a budgeted request: {str(e)[10:120]}")
            rec.update(tb=False, tb_http=str(e)[:120])
            st.clear()
            st.update(text="", tokens=0)
            return await self.stream(prompt, cap, st, watch)

    async def classify_tb(self, key, prompt, cap, st, rec, fin):
        """A budgeted request -> version 7's modes, on token ids (A3 merge rule: only 'natural' displaces a 3+-vote NVARC
        attempt_2). p0 = cap - tp, first = the first '</think>'.
          natural    first < p0 and the whole output within cap tokens and finished (version 7: 'stop' inside cap);
                     also a trace that stopped while thinking before p0 (version 7 books that 'natural' too)
          continued  first < p0 but longer than cap: version 7 would have continued the answer cut at cap with
                     answer_cap more tokens; this request already carried exactly that room (+20), so it is final
          forced     the phrase exactly at p0, ending in the first '</think>': the in-stream commit, final (a cut
                     answer included, as version 7's forced commit)
          fallback   anything else (phrase missing or misplaced, no '</think>'): the trace is cut at p0 (version 7's
                     stage-1 text at the cap; at the phrase's start when it ended before p0, so a first '</think>'
                     before p0 that ends TB_PHRASE is never 'natural') and committed with version 7's two-stage commit
                     (one re-prefill).
        stage1 / stage2 split the tokens where version 7's two requests would have (the readout's empty-stage-2 check)."""
        ids = st.get("ids") or []
        if not ids and st["text"]:  # no token_ids from the server: re-tokenize (placement may be off by one -> fallback)
            ids = self.tok(st["text"], add_special_tokens=False)["input_ids"]
            rec["tb_ids"] = "retokenized"
        p0, n_tb, n = st["p0"], len(self.tb_ids), st["tokens"] or len(ids)
        first = next((i for i, t in enumerate(ids) if t == self.close_id), None)
        stop = fin != "length"
        # a '</think>' before p0 that ENDS TB_PHRASE is the server's phrase forced too early (misplaced), not the model's
        # own close: no 'natural' / 'continued' (the guard and the A3 rule would never see it), fallback cut at its start
        early = first is not None and first < p0 and self.ends_phrase(ids, first)
        if first is not None and first < p0 and not early:  # the model closed its thinking itself, before the budget
            if stop and len(ids) <= cap:
                rec["mode"] = "natural"
            else:
                rec.update(mode="continued", stage1=cap, stage2=max(0, n - cap))
            return st["text"]
        if first is None and stop and len(ids) <= p0:  # stopped while thinking, before the budget
            rec["mode"] = "natural"
            return st["text"]
        if first is not None and ids[p0:p0 + n_tb] == self.tb_ids and first == p0 + n_tb - 1:
            rec.update(mode="forced", tb_exact=True, tb_p0=p0, stage1=p0 + n_tb, stage2=max(0, n - p0 - n_tb))
            self.tb_check(True)
            return st["text"]
        rec.update(tb_exact=False, tb_p0=p0, tb_fallback=True, tb_first=first)
        cut = first - n_tb + 1 if early else p0  # version 7's stage-1 text: the thinking before any forced phrase
        if len(ids) >= cut:
            st["text"] = self.tok.decode(ids[:cut])
        rec["stage1"] = n
        self.tb_check(False)
        text, n2 = await self.commit(prompt, st, self.a.answer_cap, key, "tb_fallback")
        rec.update(stage2=n2, mode="continued" if "</think>" in st["text"] else "forced")
        return text

    # ---- v7.3 engine-death watchdog (main_async with srv; TB only)
    def engine_error(self, key, e, rec):
        """A stream lost to the engine (EngineLost, a reset / refused / timed-out connection, HTTP 5xx) keeps its key in
        self.inflight with the stage-1 text streamed so far, for watchdog() (server alive: recommit) or recover()
        (dead: restart, requeue). At most twice per key, then version 7's error record. -> True if kept."""
        import aiohttp
        lost = isinstance(e, (EngineLost, aiohttp.ClientError, ConnectionError, asyncio.TimeoutError)) or \
            (isinstance(e, RuntimeError) and str(e).startswith("HTTP 5"))
        if not lost or self.wd_tries.get(key, 0) >= 2:
            return False
        self.wd_tries[key] = self.wd_tries.get(key, 0) + 1
        rec["engine_error"] = repr(e)[:200]
        self.orphans.add(key)
        self.n_lost += 1
        return True

    def kept_tokens(self, st):
        return st["tokens"] or len(st.get("ids") or ()) or len(self.tok(st["text"], add_special_tokens=False)["input_ids"])

    async def recommit(self, key, via="restart"):
        """Version 7's two-stage commit on a kept stage-1 text: FORCE_COMMIT if the trace was still thinking, the
        answer continued if '</think>' was streamed (a TB request lost inside its answer). Never 'natural' (the A3 rule
        cannot let it displace an NVARC attempt); the rate estimator is not updated. The key stays in self.inflight
        while it runs, so a deadline sweep still commits it once."""
        prompt, st, rec = self.inflight[key]
        try:
            self.tb_trim(st)
            rec.update(requeued=True, stage1=self.kept_tokens(st))
            text, n2 = await self.commit(prompt, st, self.a.answer_cap, key, via)
            rec.update(stage2=n2, mode="continued" if "</think>" in st["text"] else "forced")
            self.inflight.pop(key, None)
            self.finish(key, text, rec)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if self.engine_error(key, e, rec):
                return
            self.inflight.pop(key, None)
            rec.update(error=repr(e)[:200])
            self.records.append(rec)

    def lose_inflight(self, why):
        """No server left: every key still in flight gets an error record (NVARC's attempts stay)."""
        for key, (prompt, st, rec) in list(self.inflight.items()):
            rec.update(error=why, stage1=rec.get("stage1", st["tokens"]))
            self.records.append(rec)
        self.inflight.clear()
        self.orphans.clear()

    def requeue(self, keys, pending, queue, qi, via):
        """keys in self.inflight -> >= 200 chars of trace (the sweep's threshold): recommit tasks in pending; shorter:
        back into the admission queue at qi (solved fresh). -> (two-stage commits, fresh)"""
        n_c, fresh = 0, []
        for key in keys:
            if key not in self.inflight:
                continue
            prompt, st, rec = self.inflight[key]
            if len(st["text"]) >= 200:
                pending.add(asyncio.create_task(self.recommit(key, via)))
                n_c += 1
            else:
                self.inflight.pop(key, None)
                fresh.append((key, rec["votes"], rec["prompt_tokens"]))
        queue[qi:qi] = fresh
        return n_c, len(fresh)

    async def watchdog(self, srv, pending, queue, qi):
        """One tick: proc.poll() + GET /health every WD_TICK s, and at once after a lost stream. Process exited: dead
        at once; /health down: dead at the 2nd failed check in a row -> recover(). Server alive: lost streams are
        recommitted (or re-admitted). Never raises. -> (pending, qi)"""
        try:
            if srv.get("dead") or (self.n_lost == srv["lost_seen"] and time.time() - srv["last"] < WD_TICK):
                return pending, qi
            srv["last"], srv["lost_seen"] = time.time(), self.n_lost
            proc = srv.get("proc")
            rc = proc.poll() if proc is not None else None
            alive = rc is None and await engine_alive(self.s, self.a.url)
            if not alive and rc is None and proc is not None:  # it may have exited while /health was failing
                rc = proc.poll()
            srv["fails"] = 0 if alive else srv["fails"] + (2 if rc is not None else 1)
            if srv["fails"] >= 2:
                return await self.recover(srv, pending, queue, qi, rc)
            if alive and self.orphans:
                keys = sorted(self.orphans)
                self.orphans.clear()
                n_c, n_f = self.requeue(keys, pending, queue, qi, "orphan")
                log(f"watchdog: {len(keys)} streams lost on a live server: {n_c} two-stage commits, {n_f} fresh")
        except Exception as e:
            log("watchdog error (ignored):", repr(e)[:200])
        return pending, qi

    async def recover(self, srv, pending, queue, qi, rc):
        """The engine died: cancel every running task (their keys stay in self.inflight with the stage-1 text kept), put
        the stock holder back and restart the server ONCE as plain version 7 (no --reasoning-config) if RESTART_S still
        fit before admit_until; then requeue every in-flight key (recommit, or fresh). No restart: nothing more is
        admitted or swept (no server), the caller's final merge keeps every answer so far plus NVARC's. Never raises.
        -> (pending, qi)"""
        a = self.a
        try:
            log(f"ENGINE_DEATH: rc {rc}, /health down, {len(pending)} tasks, {len(self.inflight)} in flight, "
                f"+{(time.time() - T0) / 60:.1f} min")
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            pending = set()
            self.tb_off("engine death")
            self.orphans.clear()
            srv["fails"] = 0
            stop_server(srv.get("proc"))
            kill_group(srv.get("proc"))
            if srv.get("sp") and not restore_tb_patch(srv["sp"]):
                log("ENGINE_RESTART: the stock holder could not be restored (untracked requests are unaffected)")
            a.inline_commit = False  # every later start_server builds version 7's exact command
            why = ("second death" if srv.get("restarts") else "no server process (--no-server)" if srv.get("proc") is None
                   else f"less than {RESTART_S} s before the admission deadline" if time.time() >= a.admit_until - RESTART_S
                   else None)
            up, t0 = False, time.time()
            if why is None:
                srv["restarts"] = 1
                try:
                    import shutil
                    shutil.copyfile(a.server_log, a.server_log + ".died")  # start_server truncates the log
                except Exception:
                    pass
                used = await asyncio.to_thread(wait_gpu_free, 120)
                srv["proc"] = start_server(a)
                while time.time() < a.admit_until:
                    if await engine_alive(self.s, a.url):
                        up = True
                        break
                    if srv["proc"].poll() is not None:
                        break
                    await asyncio.sleep(RESTART_POLL)
                why = None if up else f"the plain server did not come up (GPU memory before: {used} MiB)"
            if not up:
                log(f"ENGINE_RESTART skipped/failed ({why}): {len(self.inflight)} in-flight keys lost, NVARC's "
                    f"attempts kept there")
                self.lose_inflight(f"engine lost, no restart ({why})")
                srv["dead"] = True
                return set(), len(queue)
            n_c, n_f = self.requeue(list(self.inflight), pending, queue, qi, "restart")
            srv.update(last=time.time(), lost_seen=self.n_lost, fails=0)
            log(f"ENGINE_RESTART ok in {time.time() - t0:.0f} s, inline commit OFF; requeued {n_c + n_f} ({n_c} two-stage "
                f"commits, {n_f} fresh)")
            return pending, qi
        except Exception as e:
            log("ENGINE_RESTART failed:", repr(e)[:300])
            try:
                for t in pending:
                    t.cancel()
                self.lose_inflight("engine lost, restart failed")
            except Exception:
                pass
            srv["dead"] = True
            return set(), len(queue)

    async def sweep(self):
        """Deadline: cut every in-flight trace and force-commit it from what it has."""
        self.wd = False  # v7.3: the watchdog covers admission only; a commit lost here is version 7's (fin None)
        jobs = []
        for key, (prompt, st, rec) in list(self.inflight.items()):
            if len(st["text"]) < 200:
                continue
            async def one(key=key, prompt=prompt, st=st, rec=rec):
                try:
                    self.tb_trim(st)  # v7.3 TB: a trace cut inside the forced phrase; no-op for version 7's traces
                    text, n2 = await self.commit(prompt, st, self.a.sweep_answer_cap, key, "sweep")
                    rec.update(mode="swept", stage1=st["tokens"], stage2=n2)
                    self.finish(key, text, rec)
                except Exception as e:
                    rec.update(error="sweep " + repr(e)[:200])
                    self.records.append(rec)
            jobs.append(one())
        log(f"sweep: force-committing {len(jobs)} in-flight traces")
        if jobs:
            try:
                await asyncio.wait_for(asyncio.gather(*jobs), timeout=max(30, self.a.end_time - 90 - time.time()))
            except asyncio.TimeoutError:
                log("sweep timed out; keeping what finished")


async def probe_stage2(run, key):
    """Commit-mode check of the longest-context path the short smoke test never reaches (v5): the longest
    routed prompt + a full-cap filler trace + the forced commit must be accepted and produce tokens."""
    prompt = run.prompt(key)
    cap = max(512, min(run.a.think_cap, run.length_cap(prompt)))
    ids = run.tok(" ok" * (cap + 64), add_special_tokens=False)["input_ids"][:cap]
    st = {"text": run.tok.decode(ids), "tokens": cap}
    t0 = time.time()
    try:
        _, n2 = await run.commit(prompt, st, run.a.answer_cap, key, "probe")
        log(f"PROBE_STAGE2 {'OK' if n2 >= 1 else 'FAIL'}: key {key}, prompt+trace "
            f"{len(run.tok(prompt + st['text'])['input_ids'])} tokens, answer {n2} tokens, {time.time() - t0:.0f}s")
    except Exception as e:
        log(f"PROBE_STAGE2 FAIL: {e!r}"[:400])


async def probe_tb(run, key):
    """v7.3 TB, both modes: one budgeted request (thinking_token_budget TB_PROBE_BUDGET, room for the phrase and 256
    answer tokens) on the shortest routed prompt; the phrase must sit exactly at TB_PROBE_BUDGET - tp. At the real cap
    the first forced record arrives ~60 min in; this answers in ~30 s. FAIL turns TB off for every new request; a
    natural close before the budget proves nothing (the guard decides). It holds one slot. Never raises."""
    t0 = time.time()
    try:
        prompt = run.prompt(key)
        st = {"text": "", "tokens": 0, "p0": TB_PROBE_BUDGET - run.tp_of(prompt)}
        fin = await run.stream(prompt, TB_PROBE_BUDGET + len(run.tb_ids) + 256, st, budget=TB_PROBE_BUDGET)
        ids, p0, n = st.get("ids") or [], st["p0"], len(run.tb_ids)
        first = next((i for i, t in enumerate(ids) if t == run.close_id), None)
        if first is not None and first < p0 and not run.ends_phrase(ids, first):  # an early phrase is a FAIL below
            log(f"PROBE_TB SKIP: key {key} closed its thinking at token {first} < {p0} by itself; the guard decides")
            return
        ok = ids[p0:p0 + n] == run.tb_ids and first == p0 + n - 1
        log(f"PROBE_TB {'OK' if ok else 'FAIL'}: key {key}, phrase expected at {p0}, first '</think>' at {first}, "
            f"{len(ids)} ids, finish {fin}, {time.time() - t0:.0f}s")
        if not ok:
            run.tb_off("PROBE_TB FAIL")
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log(f"PROBE_TB FAIL: {e!r}"[:400])
        run.tb_off("PROBE_TB FAIL")


async def engine_alive(s, url):
    """v7.3 watchdog: GET /health within WD_HEALTH_S; any failure = not alive"""
    import aiohttp
    try:
        async with s.get(url + "/health", timeout=aiohttp.ClientTimeout(total=WD_HEALTH_S)) as r:
            return r.status == 200
    except Exception:
        return False


# ---------------------------------------------------------------- v7.3 logging (commit-test readout only)
def read_uptime(path="/proc/uptime"):
    """Seconds since the VM booted (the rerun's clock origin, for a later qwen_end decision); None if unreadable."""
    try:
        with open(path) as f:
            return float(f.read().split()[0])
    except Exception:
        return None


def timing_path(records):
    return os.path.splitext(records)[0] + "_timing.jsonl"


def write_timing(args, run):
    """<records>_timing.jsonl, read by v8_commit_readout.py: a start line (epoch of qwen_phase start, /proc/uptime when
    it was readable), one line per commit (Runner.note_commit) and one per garbage trace (Runner.note_garbage). A
    separate file, so records and log lines stay version 7's; never raises."""
    try:
        start = {"type": "start", "t0_epoch": round(T0, 3)}
        up = getattr(args, "uptime0", None)
        if up is not None:
            start.update(uptime_s=up[0], uptime_epoch=round(up[1], 3))
        with open(timing_path(args.records), "w") as f:
            f.write(json.dumps(start) + "\n")
            for e in run.timing:
                f.write(json.dumps(dict(e, type=e.get("type", "commit"))) + "\n")
    except Exception:
        pass


async def main_async(args, tok, tasks, votes, queue, srv=None):
    """srv (v7.3, --inline-commit only): {"proc", "sp", "restarts"} of the server main() started; turns on the
    engine-death watchdog (Runner.watchdog / recover). None = version 7's loop, unchanged."""
    import aiohttp
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=args.concurrency + 8)) as s:
        run = Runner(args, tok, tasks, votes, s)
        run.wd = srv is not None
        if args.probe and queue:
            await probe_stage2(run, max(queue, key=lambda q: q[2])[0])
        pending, last_merge, n_merged = set(), time.time(), 0
        if run.tb["on"] and queue:  # v7.3 TB: early check of the in-stream commit (holds one slot, ~30 s)
            pending.add(asyncio.create_task(probe_tb(run, min(queue, key=lambda q: q[2])[0])))
        if srv is not None:
            srv.update(last=time.time(), lost_seen=0, fails=0)
        t_client = time.time()
        qi = 0
        while True:
            now = time.time()
            # v7.3 watchdog: no admission while a lost stream waits for the next check (a dead server would fail every
            # new request at once and the loop would run through the whole queue)
            hold = srv is not None and bool(run.orphans) and not srv.get("dead")
            while not hold and qi < len(queue) and len(pending) < args.concurrency and now < args.admit_until:
                k, v, n = queue[qi]
                qi += 1
                pending.add(asyncio.create_task(run.solve(k, n)))
            if (not pending and not hold) or now >= args.sweep_at:
                break
            if pending:
                done, pending = await asyncio.wait(pending, timeout=30 if srv is None else WD_TICK,
                                                   return_when=asyncio.FIRST_COMPLETED)
            else:
                await asyncio.sleep(WD_TICK)
            if srv is not None:
                pending, qi = await run.watchdog(srv, pending, queue, qi)
            if len(run.answers) > n_merged and (time.time() - last_merge > 300 or len(run.answers) - n_merged >= 10):
                ch = merge(args.submission, run.answers, votes, run.modes)
                n_merged, last_merge = len(run.answers), time.time()
                ok = sum(1 for r in run.records if r.get("parsed"))
                log(f"merged {n_merged} answers ({ch} attempts changed); finished {len(run.records)}, "
                    f"parsed {ok}, admitted {qi}/{len(queue)}, in flight {len(pending)}, seq rate {run.rate:.1f} tok/s")
        # v7.3 watchdog: lost streams still waiting for a check at the deadline are swept too (version 7: no pending task
        # = nothing in flight)
        if pending or (srv is not None and run.inflight):
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await run.sweep()
        ch = merge(args.submission, run.answers, votes, run.modes) if run.answers else 0
        toks = sum(r.get("stage1", 0) + r.get("stage2", 0) for r in run.records)
        span = max(1.0, time.time() - t_client)
        log(f"final merge: {len(run.answers)} Qwen answers, {ch} attempts changed, {len(run.records)} records, "
            f"admitted {qi}/{len(queue)}, aborted {run.n_abort}; {toks} completion tokens in {span / 60:.1f} min = "
            f"{toks / span:.0f} tok/s")
        if run.tb_used or srv is not None:  # v7.3 TB: G-C reads these counts
            log(f"inline commit: forced {run.tb['forced']}, exact {run.tb['exact']}, fallbacks {run.tb['fallback']}, "
                f"guard {'on' if run.tb['on'] else 'off'}; watchdog: {run.n_lost} lost streams, "
                f"{(srv or {}).get('restarts', 0)} restarts")
        with open(args.records, "w") as f:
            for r in run.records:
                f.write(json.dumps({k: v for k, v in r.items() if k != "t0"}) + "\n")
        write_timing(args, run)
        return run


# ================================================================ v8: Mode R code harness (--harness R)
# Nothing in this section runs with --harness off. With --harness R (GOLD_TRACK_PLAN_2026-10-24 1.2-1.9):
#  * routing (plan 1.2): a task with a routed output (NVARC top votes < --route-votes, the v7 rule) whose expected
#    output (expected_shape rules) has >= --code-min-cells cells gets ONE Mode R chain covering all its routed outputs;
#    every other routed output keeps the v7 direct path (Runner.solve, unchanged);
#  * scheduling (D8): chains and direct jobs share the --concurrency slots through one priority queue keyed
#    (iteration, tier, -best train score, prompt tokens), so every job's iteration 1 is admitted before any chain's
#    iteration 2; tiers as v7 (NVARC 1 vote, 2 votes, then no candidate);
#  * D6: each iteration's thinking cap is also bounded by the time left (cap_time = (sweep_at - now - 60) x per-seq
#    rate x 0.85, as Runner.solve, minus the --code-answer-cap code answer); an in-flight registry lets the sweep
#    force-commit code for chains still thinking (FORCE_COMMIT_CODE, --sweep-answer-cap tokens), continue cut answers,
#    wait for programs already in the sandbox, and evaluate them;
#  * failure isolation (plan 1.9, D7): every iteration is wrapped (HTTP errors, generator errors, sandbox failures cost
#    that iteration; CHAIN_MAX_ERRORS lost iterations end the chain); an exception of the phase itself falls back to
#    the v7 direct path for the outputs nothing answered yet; the harness is used only if the sandbox self-check passes;
#  * merge (plan 1.8): the submission is rebuilt every time from NVARC's file as read at the start (a sandboxed program
#    cannot damage it): v7's rule (A3 included) for direct answers, arc_code_harness.merge_attempts (NVARC attempts +
#    verified programs first) for the code outputs; atomic writes as before. Records: v7's direct records unchanged,
#    then one {"type": "chain"} record per chain in the same qwen_records.jsonl.
import collections, copy, heapq, itertools, threading, traceback  # noqa: E401,E402

TIER = {1: 0, 2: 1, 3: 2, 0: 3}  # plan 1.3; 4+ votes -> 4 (not routed at --route-votes 3)
CHAIN_MAX_ERRORS = 2             # lost iterations (HTTP / generator / harness errors) after which a chain stops


def tier_of(v):
    return TIER.get(min(v, 4), 4)


def harness_plan(args, H, tasks, routed):
    """-> (chains [(tid, routed keys, tier)], direct queue [(key, votes, n)]), both in v7 priority order. --max-outputs
    counts outputs as in v7 (a chain counts its routed outputs); --min-code-tasks adds the next code tasks in v7 order
    when fewer are among the first --max-outputs outputs (commit smoke test)."""
    by_task, order = {}, []
    for k, v, n in routed:
        tid = k.rsplit("_", 1)[0]
        if tid not in by_task:
            by_task[tid] = []
            order.append(tid)
        by_task[tid].append((k, v, n))
    code = [t for t in order if H.route_mode(tasks[t], [int(k.rsplit("_", 1)[1]) for k, _, _ in by_task[t]],
                                             args.code_min_cells) == "code"]
    first = {k.rsplit("_", 1)[0] for k, _, _ in routed[:args.max_outputs]}
    chosen = {t for t in code if t in first}
    for t in code:
        if len(chosen) >= args.min_code_tasks:
            break
        chosen.add(t)
    chains = [(t, [k for k, _, _ in by_task[t]], min(tier_of(v) for _, v, _ in by_task[t])) for t in code if t in chosen]
    n_code = sum(len(keys) for _, keys, _ in chains)
    code_set = set(code)
    direct = [q for q in routed if q[0].rsplit("_", 1)[0] not in code_set][:max(0, args.max_outputs - n_code)]
    return chains, direct


class HFTokens:
    """arc_code_harness token-counter interface over the transformers tokenizer (fallback only)."""
    exact = True

    def __init__(self, tok):
        self.tok, self.path = tok, getattr(tok, "name_or_path", None)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count(self, text):
        return len(self.encode(text))

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def truncate(self, text, n_tokens):
        ids = self.encode(text)
        return text if len(ids) <= n_tokens else self.decode(ids[:max(0, n_tokens)])


def harness_text_tools(H, model_dir, tok, effort):
    """Chain prompt renderer + token counter: arc_code_harness's own (chat_template.jinja through jinja2, tokenizer.json
    through `tokenizers`; both thread-safe, exactly what EXP-1 runs), else the transformers tokenizer."""
    how = []
    try:
        render0 = H.make_renderer(os.path.join(model_dir, "chat_template.jinja"))

        def render(messages, tools=None, **kw):
            return render0(messages, tools=tools, reasoning_effort=effort, **kw)
        msg = [{"role": "user", "content": "ping"}]
        same = render(msg) == tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=True, reasoning_effort=effort)
        how.append(f"renderer jinja (== HF apply_chat_template: {same})")
    except Exception as e:
        def render(messages, tools=None, **kw):
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                           reasoning_effort=effort)
        how.append(f"renderer HF ({e!r:.80})")
    try:
        tk = H.Tokens(os.path.join(model_dir, "tokenizer.json"))
        how.append("tokens tokenizer.json")
    except Exception as e:
        tk = HFTokens(tok)
        how.append(f"tokens HF ({e!r:.80})")
    return tk, render, ", ".join(how)


def sandbox_selfcheck(H, repl=False):
    """The sandbox must run a numpy program, kill an endless loop and (POSIX) refuse a 6 GB allocation (RLIMIT_AS);
    with repl (Mode A) a persistent session must also see the task. Otherwise the harness stays off. One log line
    for the commit read-out."""
    try:
        info = H.sandbox_info()
        res, _ = H.run_program_ex("import numpy as np\ndef transform(g):\n    return np.array(g).T.tolist()\n",
                                  [[[1, 2]]])
        ok_np = bool(res[0]["ok"] and res[0]["grid"] == [[1], [2]])
        res, st = H.run_program_ex("def transform(g):\n    while True:\n        pass\n", [[[1]]], per_input_s=2,
                                   total_s=6)
        ok_loop = (not res[0]["ok"]) and "Timeout" in (res[0]["error"] or "")
        ok_mem = None
        if os.name == "posix":
            res, _ = H.run_program_ex("def transform(g):\n    x = bytearray(6 * 2 ** 30)\n    return g\n", [[[1]]])
            ok_mem = (not res[0]["ok"]) and "MemoryError" in (res[0]["error"] or "")
        ok_repl = None
        if repl:
            r = H.Repl({"train": [{"input": [[1, 2]], "output": [[2, 1]]}], "test": [{"input": [[3]]}]})
            try:
                ok_repl = r.run("x = len(train)") == "(no output)" and r.run("print(x + len(test))") == "2"
            finally:
                r.close()
        ok = ok_np and ok_loop and ok_mem is not False and ok_repl is not False
        log(f"SANDBOX_CHECK {'OK' if ok else 'FAIL'}: python {info['python']}, numpy program {ok_np}, loop killed "
            f"{ok_loop} ({st['seconds']} s), 6 GB allocation refused {ok_mem}, repl {ok_repl}, network: "
            f"{info['network']}, prefix {info['prefix']}, user {info.get('user')}")
        return ok
    except Exception as e:
        log(f"SANDBOX_CHECK FAIL: {e!r}"[:300])
        return False


class CodeChain:
    """One Mode R chain: one task, all of its routed outputs."""

    def __init__(self, tid, keys, tier, ptoks):
        self.tid, self.keys, self.tier, self.ptoks = tid, keys, tier, ptoks
        self.cands, self.iters, self.log = [], [], []
        self.tokens = self.prompt_tokens = self.requests = self.errors = self.sandbox_crashes = 0
        self.it, self.done, self.stop_reason, self.t0, self.t1 = 0, False, "", None, None

    def best_score(self):
        return max((c.train_score for c in self.cands), default=0.0)

    def verified(self):
        return any(c.verified for c in self.cands)


def strip_fence(text):
    """A forced commit already opened ```python; the model may open it again (arc_code_harness.think_then_code)."""
    return re.sub(r"^\s*```(?:python|py)?[ \t]*\n", "", text)


class Harness:
    def __init__(self, run, H, chains, tk, render):
        self.run, self.H, self.a = run, H, run.a
        self.chains = {c.tid: c for c in chains}
        self.tk, self.render = tk, render
        self.ctx = self.a.max_model_len - H.CTX_SLACK
        self.caps = tuple(int(x) for x in self.a.code_caps.split(","))
        self.code_cap = self.a.code_answer_cap  # tokens for the code after the thinking (EXP-1: 6144)
        self.inflight = {}  # tid -> registry entry of the running iteration (what sweep() needs)
        self.heap, self.seq = [], itertools.count()
        self.n_cands = self.n_swept = self.n_iters = 0
        self.kinds = collections.Counter()

    def push(self, kind, ident, key):
        heapq.heappush(self.heap, key + (next(self.seq), kind, ident))

    async def gen(self, prompt, max_tokens, meta=None):
        """arc_code_harness's generator contract over Runner.stream (the v7 client). The stream state is put into the
        chain's registry entry first, so a cancelled request leaves its partial text for sweep()."""
        H = self.H
        meta = dict(meta or {})
        n_prompt = meta.get("prompt_tokens")
        if n_prompt is None:
            n_prompt = await H.acount(self.tk, prompt)
        max_tokens = min(int(max_tokens), self.ctx - n_prompt)  # vLLM rejects prompt + max_tokens > max_model_len
        if max_tokens < 1:
            raise H.GenError("prompt of %d tokens leaves no room" % n_prompt, status=400)
        st = {"text": "", "tokens": 0}
        ent = self.inflight.get(meta.get("task"))
        if ent is not None:
            ent.update(stage=meta.get("kind") or "think", prompt=prompt, st=st, st_done=False,
                       sent=ent.get("sent", 0) + 1, prefill=ent.get("prefill", 0) + n_prompt)
        t0 = time.time()
        try:
            fin = await self.run.stream(prompt, max_tokens, st)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # Runner.stream raises RuntimeError("HTTP <status>: ...") on a rejected request
            m = re.search(r"HTTP (\d{3})", str(e))
            raise H.GenError(repr(e)[:300], partial_tokens=st["tokens"], status=int(m.group(1)) if m else None)
        if not st.get("usage") and st["text"]:  # no usage from the server: count locally
            st["tokens"] = await H.acount(self.tk, st["text"])
        if ent is not None:
            ent["st_done"] = True
            ent["done_tokens"] = ent.get("done_tokens", 0) + st["tokens"]
        if fin not in ("stop", "length"):  # dropped / aborted stream: the text may end anywhere
            raise H.GenError("stream ended with finish_reason %r" % (fin,), partial_tokens=st["tokens"])
        el = time.time() - t0
        if st["tokens"] > 2000 and el > 60:
            self.run.rate = 0.8 * self.run.rate + 0.2 * (st["tokens"] / el)
        return H.GenResult(H.clean_completion(st["text"]), st["tokens"], fin, prompt_tokens=n_prompt, seconds=el)

    async def evaluate(self, ch, code, ent):
        """Sandbox run in arc_code_harness's own pool, shielded: a deadline cancel leaves it running for sweep()."""
        fut = asyncio.ensure_future(self.H.evaluate_async(code, self.run.tasks[ch.tid]))
        ent.update(stage="eval", fut=fut)
        return await asyncio.shield(fut)

    def add(self, ch, cand, it, tokens, rec):
        kind = (cand.sandbox or {}).get("kind", "ok")
        self.kinds[kind] += 1
        rec.update(sandbox=kind, sandbox_s=(cand.sandbox or {}).get("seconds"))
        if kind == "sandbox_error":  # the harness side failed: no feedback from it
            ch.sandbox_crashes += 1
            rec["sandbox_detail"] = (cand.sandbox or {}).get("detail", "")[:200]
            return
        cand.source, cand.tokens, cand.iteration, cand.cum_tokens = "R%d" % it, tokens, it, ch.tokens
        ch.cands.append(cand)
        self.n_cands += 1
        rec.update(score=round(cand.train_score, 4), verified=cand.verified)

    async def step(self, ch):
        """One Mode R iteration (arc_code_harness.solve_refine's loop body). Never raises, except CancelledError at the
        deadline: then the registry entry stays for sweep()."""
        H, a = self.H, self.a
        it = ch.it + 1
        task = self.run.tasks[ch.tid]
        ch.t0 = ch.t0 or time.time()
        rec = {"iteration": it, "t0": round(time.time(), 1)}
        ch.iters.append(rec)
        ent = {"stage": "prompt", "it": it, "rec": rec}
        self.inflight[ch.tid] = ent
        cancelled = False
        try:
            cap_time = int(max(0, a.sweep_at - time.time() - 60) * self.run.rate * 0.85) - self.code_cap  # D6
            cap = min(self.caps[it - 1], a.code_budget - ch.tokens, cap_time)
            rec.update(cap_cfg=self.caps[it - 1], cap_time=cap_time, cap=cap)
            if cap < H.MIN_THINK_CAP:
                ch.done, ch.stop_reason = True, "deadline" if cap == cap_time else "budget"
                rec["skipped"] = ch.stop_reason
                return
            req = await H.run_in(H.token_executor(), H.build_refine_request, task, list(ch.cands), self.render,
                                 self.tk, cap, self.ctx, 2 * self.code_cap)
            rec.update(prompt_tokens_local=req.prompt_tokens, cap_eff=req.cap, feedback_level=req.level, kept=req.keep,
                       compact=req.compact)
            if req.cap < min(H.MIN_THINK_CAP, cap):
                ch.done, ch.stop_reason = True, "no_room"
                rec["skipped"] = "no room: prompt %d tokens" % req.prompt_tokens
                return
            ch.it = it
            self.n_iters += 1
            ent["base"] = req.prompt
            r = await H.think_then_code(self.gen, req.prompt, req.cap, self.code_cap,
                                        meta={"task": ch.tid, "iteration": it}, tk=self.tk,
                                        prompt_tokens=req.prompt_tokens, ctx_limit=self.ctx)
            ch.tokens += r.n_tokens
            ch.prompt_tokens += r.prompt_tokens
            ch.requests += r.requests
            rec.update(mode=r.mode, finish=r.finish, tokens=r.n_tokens, prefill=r.prompt_tokens, requests=r.requests,
                       cum_tokens=ch.tokens, stage2_clamped=r.clamped)
            if r.error:  # stage 2 failed; stage 1 may still hold code
                ch.errors += 1
                rec.update(error=r.error[:300], error_status=r.error_status)
            code = H.extract_code(H.split_think(r.text)[1])
            rec["has_code"] = code is not None
            if code is not None:
                rec["compiles"] = H.compiles(code)
                try:
                    cand = await self.evaluate(ch, code, ent)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    ch.sandbox_crashes += 1
                    rec.update(sandbox="sandbox_error", sandbox_detail=repr(e)[:200])
                else:
                    self.add(ch, cand, it, r.n_tokens, rec)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except H.GenError as e:
            ch.tokens += e.partial_tokens
            ch.errors += 1
            rec.update(error="http: %s" % str(e)[:300], error_status=e.status, tokens=e.partial_tokens,
                       cum_tokens=ch.tokens, has_code=False)
        except Exception as e:  # e.g. the prompt build: the iteration counts as sent and lost
            ch.it = max(ch.it, it)
            ch.errors += 1
            rec.update(error="harness: %r" % (e,), has_code=False)
        finally:
            if not cancelled:
                self.inflight.pop(ch.tid, None)
                rec["seconds"] = round(time.time() - rec["t0"], 1)
                self.after(ch, it, rec)

    async def step_agent(self, ch):
        """v8-A: one Mode A session for the whole task (arc_code_harness.solve_agent, compaction on). It holds one
        slot throughout (one request at a time); no new turn starts --a-final-margin s before the sweep, so the forced
        final submit lands in time; a session the sweep cancels keeps the programs it submitted (out is filled in
        place). Never raises, except CancelledError at the deadline."""
        H, a = self.H, self.a
        ch.t0, ch.it = time.time(), 1
        self.n_iters += 1
        out = H.TaskOutcome(ch.tid)
        try:
            await H.solve_agent(ch.tid, self.run.tasks[ch.tid], self.gen, self.render, a.sweep_at - a.a_final_margin,
                                max_turns=a.a_turns, budget=a.a_budget, tk=self.tk, ctx_limit=self.ctx, out=out)
            ch.stop_reason = "verified" if any(c.verified for c in out.candidates) else "unverified"
        except asyncio.CancelledError:
            ch.stop_reason = "deadline"
            raise
        except Exception as e:
            ch.errors += 1
            ch.stop_reason = "error"
            out.log.append("session error: %r" % (e,))
        finally:
            ch.done, ch.t1 = True, time.time()
            for c in out.candidates:
                self.kinds[(c.sandbox or {}).get("kind", "ok")] += 1
            self.n_cands += len(out.candidates)
            ch.cands, ch.log = list(out.candidates), out.log
            ch.tokens, ch.prompt_tokens, ch.requests = out.tokens, out.prompt_tokens, out.requests
            ch.errors += out.errors
            ch.sandbox_crashes += out.sandbox_crashes
            log(f"[agent] {ch.tid}: {ch.stop_reason}, {out.requests} requests, {out.tokens} tok, "
                f"{len(out.candidates)} programs, verified {ch.verified()}"
                + (f" | {out.log[-1][:120]}" if out.log else ""))

    def after(self, ch, it, rec):
        if not ch.done:
            if ch.verified():
                ch.done, ch.stop_reason = True, "verified"
            elif ch.errors >= CHAIN_MAX_ERRORS:
                ch.done, ch.stop_reason = True, "errors"
            elif it >= len(self.caps):
                ch.done, ch.stop_reason = True, "max_iters"
            elif ch.tokens + self.caps[it] // 2 > self.a.code_budget:
                ch.done, ch.stop_reason = True, "budget"
            else:
                self.push("chain", ch.tid, (it + 1, ch.tier, -ch.best_score(), ch.ptoks))
        if ch.done:
            ch.t1 = time.time()
        if "skipped" in rec:
            log(f"[chain] {ch.tid} it{it} not sent: {rec['skipped']} (cap {rec.get('cap')}, time cap {rec.get('cap_time')})")
        else:
            log(f"[chain] {ch.tid} it{it}: {rec.get('mode', '-')} {rec.get('tokens', 0)} tok (cap {rec.get('cap_eff')}), "
                f"code {rec.get('has_code')}, sandbox {rec.get('sandbox', '-')}, score {rec.get('score', '-')}, "
                f"verified {rec.get('verified', False)}" + (f", error {rec['error'][:120]}" if rec.get("error") else "")
                + f" -> {ch.stop_reason or 'next iteration queued'}")

    async def sweep(self):
        """Deadline (D6): every chain iteration still running is cut. A trace still thinking is force-committed into a
        code block (FORCE_COMMIT_CODE, --sweep-answer-cap tokens), a cut answer is continued, a program already in the
        sandbox is waited for; every program is then evaluated like any other."""
        ents = [(self.chains[t], e) for t, e in list(self.inflight.items())]
        log(f"harness sweep: {len(ents)} chain iterations in flight")
        if ents:
            try:
                await asyncio.wait_for(asyncio.gather(*(self.sweep_one(ch, e) for ch, e in ents)),
                                       timeout=max(30, self.a.end_time - 90 - time.time()))
            except asyncio.TimeoutError:
                log("harness sweep timed out; keeping what finished")
        self.inflight.clear()

    async def sweep_one(self, ch, ent):
        H, rec, it = self.H, ent["rec"], ent["it"]
        self.n_swept += 1
        ch.stop_reason = ch.stop_reason or "deadline"
        ch.done = True
        try:
            stage, st = ent.get("stage"), ent.get("st")
            if stage == "eval" and ent.get("fut") is not None:
                rec["swept"] = "eval"
                cand = await asyncio.wait_for(asyncio.shield(ent["fut"]), timeout=H.SANDBOX_TOTAL_S + 30)
                self.add(ch, cand, it, rec.get("tokens", 0), rec)
                return
            if stage not in ("think", "force_commit", "continue") or st is None or "base" not in ent:
                rec["swept"] = "nothing (%s)" % stage
                return
            cut = 0  # the cancelled request's tokens (usage arrives only at the end of a stream: count locally)
            if not ent.get("st_done"):
                cut = st["tokens"] or (await H.acount(self.tk, st["text"]) if st["text"] else 0)
            done = ent.get("done_tokens", 0) + cut
            ch.tokens += done
            ch.requests += ent.get("sent", 0)
            ch.prompt_tokens += ent.get("prefill", 0)
            base = ent["base"]
            if stage == "think":
                text, prev = st["text"], ""
                if len(text) < 200:
                    rec["swept"] = "empty"
                    return
                forced = "</think>" not in text
                tail = text + H.FORCE_COMMIT_CODE if forced else text
            else:  # stage 2 was running: base + tail is its prompt, st its partial answer
                tail, prev, forced = ent["prompt"][len(base):], st["text"], stage == "force_commit"
            mode = "swept-" + ("forced" if forced else "continued")
            code = H.extract_code(H.split_think(tail + (strip_fence(prev) if forced else prev))[1], allow_open=False)
            n2 = 0
            if code is None:
                prompt = base + tail + prev
                n = await H.acount(self.tk, prompt)
                if stage == "think" and self.ctx - n < H.STAGE2_MIN_ROOM:  # as think_then_code: drop the trace's end
                    keep = max(0, await H.acount(self.tk, text) - (H.STAGE2_MIN_ROOM - (self.ctx - n)) - 64)
                    text = await H.run_in(H.token_executor(), self.tk.truncate, text, keep)
                    forced = "</think>" not in text
                    tail = text + H.FORCE_COMMIT_CODE if forced else text
                    prompt = base + tail
                    n = await H.acount(self.tk, prompt)
                r2 = await self.gen(prompt, max(64, min(self.a.sweep_answer_cap, self.ctx - n)),
                                    meta={"prompt_tokens": n})
                n2 = r2.n_tokens
                ch.tokens += n2
                ch.prompt_tokens += n
                ch.requests += 1
                cont = prev + r2.text
                code = H.extract_code(H.split_think(tail + (strip_fence(cont) if forced else cont))[1])
            rec.update(swept=mode, tokens=rec.get("tokens", 0) + done + n2, cum_tokens=ch.tokens, has_code=code is not None)
            if code is None:
                return
            rec["compiles"] = H.compiles(code)
            cand = await H.evaluate_async(code, self.run.tasks[ch.tid])
            self.add(ch, cand, it, done + n2, rec)
        except Exception as e:
            rec["error"] = "sweep: %r" % (e,)
        finally:
            ch.t1 = time.time()
            log(f"[chain] {ch.tid} it{it} swept ({rec.get('swept')}): code {rec.get('has_code')}, sandbox "
                f"{rec.get('sandbox', '-')}, score {rec.get('score', '-')}, verified {rec.get('verified', False)}"
                + (f", error {rec['error'][:120]}" if rec.get("error") else ""))

    def code_attempts(self, base, votes):
        """{routed output key: [attempt_1, attempt_2]} from arc_code_harness.merge_attempts over NVARC's two attempts
        (by its top votes) and the chain's programs (verified first); only where a program's grid made the pair."""
        H, out = self.H, {}
        for ch in self.chains.values():
            if not ch.cands:
                continue
            o = H.TaskOutcome(ch.tid, candidates=list(ch.cands))
            for k in ch.keys:
                idx = int(k.rsplit("_", 1)[1])
                rk = H.code_ranked([o], idx)
                try:
                    e = base[ch.tid][idx]
                except Exception:
                    continue
                if not rk or not isinstance(e, dict):
                    continue
                nv = [g if valid_grid(g) else None for g in (e.get("attempt_1"), e.get("attempt_2"))]
                att = H.merge_attempts(nv, votes.get(k, 0), rk, None)
                mine = {json.dumps(g) for g, _, _, _ in rk}
                if all(valid_grid(g) for g in att) and any(json.dumps(g) in mine for g in att):
                    out[k] = att
        return out

    def records(self):
        out = []
        for ch in self.chains.values():
            out.append({"type": "chain", "task": ch.tid, "keys": ch.keys, "votes": [self.run.votes.get(k, 0) for k in ch.keys],
                        "tier": ch.tier, "ptoks": ch.ptoks, "tokens": ch.tokens, "prompt_tokens": ch.prompt_tokens,
                        "requests": ch.requests, "iterations": ch.it,
                        "stop_reason": ch.stop_reason or ("not_admitted" if ch.t0 is None else "deadline"),
                        "verified": ch.verified(), "best_score": round(ch.best_score(), 4), "errors": ch.errors,
                        "sandbox_crashes": ch.sandbox_crashes,
                        "seconds": round((ch.t1 or time.time()) - ch.t0, 1) if ch.t0 else 0.0,
                        "iters": ch.iters, "candidates": [self.H.cand_record(c) for c in ch.cands],
                        **({"mode": "A", "log": ch.log[-40:]} if getattr(self.a, "harness", "R") == "A" else {})})
        return out


def merge_v8(sub_path, base, answers, votes, modes, code_att):
    """v8 merge: NVARC's submission as read at the start + v7's rule for the direct answers + the code attempts, written
    atomically. Returns the number of attempts changed against NVARC's file."""
    sub = copy.deepcopy(base)
    changed = apply_answers(sub, answers, votes, modes)
    for k, att in code_att.items():
        tid, idx = k.rsplit("_", 1)
        idx = int(idx)
        if tid not in sub or idx >= len(sub[tid]) or not isinstance(sub[tid][idx], dict):
            continue
        e = sub[tid][idx]
        changed += (e.get("attempt_1") != att[0]) + (e.get("attempt_2") != att[1])
        e["attempt_1"], e["attempt_2"] = att[0], att[1]
    with open(sub_path + ".qtmp", "w") as f:
        json.dump(sub, f)
    os.replace(sub_path + ".qtmp", sub_path)
    return changed


async def main_async_harness(args, tok, tasks, votes, hp, state):
    import aiohttp
    H = hp["H"]
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=args.concurrency + 8)) as s:
        run = Runner(args, tok, tasks, votes, s)
        hz = Harness(run, H, hp["chains"], hp["tk"], hp["render"])
        state.update(run=run, hz=hz)
        base = hp["base"]
        direct = hp["direct"]
        if args.probe and direct:
            await probe_stage2(run, max(direct, key=lambda q: q[2])[0])
        for k, v, n in direct:
            hz.push("direct", (k, n), (1, tier_of(v), 0.0, n))
        for ch in hz.chains.values():
            hz.push("chain", ch.tid, (1, ch.tier, 0.0, ch.ptoks))
        pending, last_merge, n_seen, n_direct = set(), time.time(), 0, 0
        t_client = time.time()
        err = None
        try:
            while True:
                now = time.time()
                while hz.heap and len(pending) < args.concurrency and now < args.admit_until:
                    *_, kind, ident = heapq.heappop(hz.heap)
                    if kind == "direct":
                        n_direct += 1
                        pending.add(asyncio.create_task(run.solve(*ident)))
                    elif not hz.chains[ident].done:
                        ch = hz.chains[ident]
                        agent = getattr(args, "harness", "R") == "A"
                        pending.add(asyncio.create_task(hz.step_agent(ch) if agent else hz.step(ch)))
                if not pending or now >= args.sweep_at:
                    break
                # wake up for the sweep on time (D6), not up to 30 s late
                wait = max(1.0, min(30.0, args.sweep_at - time.time()))
                done, pending = await asyncio.wait(pending, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
                for t in done:  # solve() and step() catch everything themselves
                    if not t.cancelled() and t.exception() is not None:
                        log("job failed:", repr(t.exception())[:300])
                seen = len(run.answers) + hz.n_cands
                if seen > n_seen and (time.time() - last_merge > 300 or seen - n_seen >= 10):
                    ch_ = merge_v8(args.submission, base, run.answers, votes, run.modes, hz.code_attempts(base, votes))
                    n_seen, last_merge = seen, time.time()
                    ok = sum(1 for r in run.records if r.get("parsed"))
                    log(f"merged {len(run.answers)} answers + {hz.n_cands} programs ({ch_} attempts changed); finished "
                        f"{len(run.records)} direct, parsed {ok}, chain iterations {hz.n_iters}, verified "
                        f"{sum(c.verified() for c in hz.chains.values())}/{len(hz.chains)}, in flight {len(pending)}, "
                        f"queued {len(hz.heap)}, seq rate {run.rate:.1f} tok/s")
            if pending:
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                pending = set()
                await asyncio.gather(run.sweep(), hz.sweep())
        except Exception as e:  # the phase itself failed: keep what we have, the caller falls back to the v7 path
            err = e
            log("harness phase error:", "".join(traceback.format_exception(type(e), e, e.__traceback__))[-1500:])
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        code_att = {}
        try:
            code_att = hz.code_attempts(base, votes)
            ch_ = merge_v8(args.submission, base, run.answers, votes, run.modes, code_att)
        except Exception as e:
            ch_ = 0
            log("harness final merge failed:", repr(e)[:300])
        state["code_att"] = code_att
        chains = list(hz.chains.values())
        ctoks = sum(c.tokens for c in chains)
        toks = sum(r.get("stage1", 0) + r.get("stage2", 0) for r in run.records) + ctoks
        span = max(1.0, time.time() - t_client)
        started = sum(1 for c in chains if c.t0 is not None)
        log(f"final merge: {len(run.answers) + len(code_att)} Qwen answers, {ch_} attempts changed, "
            f"{len(run.records) + len(chains)} records, admitted {n_direct + started}/{len(direct) + len(chains)}, "
            f"aborted {run.n_abort}; {toks} completion tokens in {span / 60:.1f} min = {toks / span:.0f} tok/s")
        log(f"harness final: {len(chains)} chains ({started} started), {hz.n_iters} iterations, "
            f"{sum(c.verified() for c in chains)} verified, {hz.n_cands} programs evaluated (sandbox {dict(hz.kinds)}), "
            f"{sum(c.errors for c in chains)} lost iterations, {sum(c.sandbox_crashes for c in chains)} sandbox failures, "
            f"{hz.n_swept} swept; {ctoks} chain tokens; stop {dict(collections.Counter(c.stop_reason or 'not_admitted' for c in chains))}; "
            f"code outputs merged {len(code_att)}; direct {len(run.answers)} answers")
        try:
            with open(args.records, "w") as f:
                for r in run.records:
                    f.write(json.dumps({k: v for k, v in r.items() if k != "t0"}) + "\n")
                for r in hz.records():
                    f.write(json.dumps(r) + "\n")
        except Exception as e:
            log("records not written:", repr(e)[:200])
        write_timing(args, run)
        if err is not None:
            raise err
        return run


def harness_setup(args, tasks, routed, tok):
    """--harness R/A: import arc_code_harness, split the routed outputs into chains (A: sessions) and direct jobs,
    prepare the EXP-1 renderer / token counter and start the sandbox self-check (a thread, while the server loads).
    None -> v7 path."""
    hn = getattr(args, "harness", "R")
    try:
        import arc_code_harness as H
        caps = tuple(int(x) for x in args.code_caps.split(","))
        if hn == "A" and not hasattr(H, "_drop_reasoning"):
            raise ValueError("arc_code_harness without Mode A compaction (EXP-2b)")
        if hn == "R" and (not caps or min(caps) < H.MIN_THINK_CAP or args.code_answer_cap < 256):
            raise ValueError(f"bad --code-caps {args.code_caps!r} (each >= {H.MIN_THINK_CAP}) or --code-answer-cap "
                             f"{args.code_answer_cap}")
        chains, direct = harness_plan(args, H, tasks, routed)
        if not chains:
            log(f"harness {hn}: no routed task is code-routed, v7 direct path")
            return None
        tk, render, how = harness_text_tools(H, args.model_dir, tok, args.effort)
        out = [CodeChain(t, keys, tier, tk.count(H.refine_prompt(tasks[t], [], render))) for t, keys, tier in chains]
        res = {}
        th = threading.Thread(target=lambda: res.update(ok=sandbox_selfcheck(H, repl=hn == "A")), daemon=True)
        th.start()
        cfg = (f"caps {caps}, code {args.code_answer_cap}, budget {args.code_budget}" if hn == "R" else
               f"turns {args.a_turns}, budget {args.a_budget}, final margin {args.a_final_margin:.0f} s, "
               f"compaction room {H.A_COMPACT_ROOM}")
        log(f"harness {hn}: {len(out)} code tasks ({sum(len(c.keys) for c in out)} routed outputs, expected >= "
            f"{args.code_min_cells} cells) + {len(direct)} direct outputs; {cfg}, "
            f"{args.concurrency} slots shared; {how}; arc_code_harness {getattr(H, '__file__', '?')}")
        return {"H": H, "chains": out, "direct": direct, "tk": tk, "render": render, "check": th, "check_res": res}
    except Exception as e:
        log(f"harness {hn} unavailable, v7 direct path:", repr(e)[:300])
        return None


def run_harness(args, tok, tasks, votes, queue, hp):
    """Run the v8 phase; if the sandbox self-check failed, or the phase itself raised, the v7 direct path takes the
    outputs nothing has answered yet (plan 1.9). NVARC's submission.json is never left half-written."""
    hp["check"].join(timeout=180)
    if not hp["check_res"].get("ok"):
        log(f"harness {getattr(args, 'harness', 'R')} off: sandbox self-check failed or timed out, v7 direct path")
        return asyncio.run(main_async(args, tok, tasks, votes, queue))
    try:
        with open(args.submission) as f:
            hp["base"] = json.load(f)
    except Exception as e:
        log(f"harness {getattr(args, 'harness', 'R')} off: cannot read the NVARC submission:", repr(e)[:200])
        return asyncio.run(main_async(args, tok, tasks, votes, queue))
    state = {}
    try:
        return asyncio.run(main_async_harness(args, tok, tasks, votes, hp, state))
    except Exception as e:
        log("harness phase FAILED, falling back to the v7 direct path:", repr(e)[:300])
    run = state.get("run")
    done = set(run.answers) if run is not None else set()
    done |= set(state.get("code_att") or {})
    rest = [q for q in queue if q[0] not in done]
    if rest and time.time() < args.admit_until - 60:
        args.probe = False
        args.records = os.path.splitext(args.records)[0] + "_fallback.jsonl"
        return asyncio.run(main_async(args, tok, tasks, votes, rest))
    return None


def main():
    up = read_uptime()  # v7.3 logging: /proc/uptime at qwen_phase start (None off Linux / unreadable)
    up0 = None if up is None else (up, time.time())
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-time", type=float, required=True, help="epoch by which everything must be written")
    ap.add_argument("--submission", default="/kaggle/working/submission.json")
    ap.add_argument("--tasks", default=None, help="challenges JSON (default: competition test or eval file)")
    ap.add_argument("--dumps", default="/kaggle/inference_outputs")
    ap.add_argument("--model-glob", default="/kaggle/input/**/layers-0.safetensors")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--route-votes", type=int, default=3)  # v5: 3-vote outputs mostly displace NVARC's attempt_2
    ap.add_argument("--route-order", choices=["v7", "r1"], default="v7", help="v7.3: r1 = big-output candidates last, "
                    "single-test blanks (long prompts first) before multi-test ones (route_key_r1); same routed set")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--think-cap", type=int, default=61440)  # G2c: 31% at 60K vs ~22% at 45K, same tokens/solve; capped by --max-model-len
    ap.add_argument("--answer-cap", type=int, default=6144)
    ap.add_argument("--sweep-answer-cap", type=int, default=3072)
    ap.add_argument("--max-model-len", type=int, default=81920)  # v5: room for a true 61440 think cap
    ap.add_argument("--max-num-batched-tokens", type=int, default=0, help="0 = vLLM default (v6 tests 8192)")
    ap.add_argument("--probe", action="store_true", help="commit mode: check the long stage-2 path first")
    ap.add_argument("--abort-at", type=int, default=0, help="v6 A1: thinking tokens at which a no-progress trace "
                    "is aborted (0 = off)")
    ap.add_argument("--abort-min-rows", type=int, default=1, help="v6 A1: new rows of the expected width needed")
    ap.add_argument("--no-abort-commit-blank", action="store_true",
                    help="v6 A1: no forced commit for aborted outputs without an NVARC candidate")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--nspec", type=int, default=2)
    ap.add_argument("--gpu-mem", type=float, default=0.94)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seq-rate-prior", type=float, default=15.0)
    ap.add_argument("--sweep-margin", type=float, default=12 * 60, help="seconds before end-time to cut traces")
    ap.add_argument("--admit-margin", type=float, default=20 * 60, help="no new request this close to the sweep")
    ap.add_argument("--min-start", type=float, default=40 * 60, help="skip Qwen if less time than this remains")
    ap.add_argument("--max-outputs", type=int, default=10 ** 9)
    ap.add_argument("--server-log", default="/kaggle/working/vllm_server.log")
    ap.add_argument("--server-env", default="{}", help="JSON dict of extra env vars for the vLLM server")
    ap.add_argument("--prefix-cache", action="store_true", help="v7.2: serve with prefix caching (mamba align), so a "
                    "forced commit (prompt + trace + FORCE_COMMIT) reuses the trace's KV instead of re-prefilling ~69K "
                    "tokens (EXP-P); a server that does not come up this way restarts without it")
    ap.add_argument("--fp8-configs", default="", help="v7.1: directory of L4-tuned block-FP8 GEMM configs to install "
                    "into the venv's vLLM before the server starts ('' = vLLM defaults, as version 7)")
    ap.add_argument("--records", default="/kaggle/working/qwen_records.jsonl")
    ap.add_argument("--no-server", action="store_true", help="use an already running server at --url")
    ap.add_argument("--url", default=None)
    ap.add_argument("--harness", choices=["off", "R", "A"], default="off", help="v8: R = Mode R code chains, "
                    "A = Mode A sessions (arc_code_harness.py) for routed tasks with a large expected output; off = v7")
    ap.add_argument("--a-turns", type=int, default=12, help="v8-A: assistant turns per session (EXP-2b)")
    ap.add_argument("--a-budget", type=int, default=96_000, help="v8-A: generated tokens per session")
    ap.add_argument("--a-final-margin", type=float, default=600.0, help="v8-A: no new turn this many s before the "
                    "sweep (the forced final submit, thinking off, still fits)")
    ap.add_argument("--code-min-cells", type=int, default=600, help="v8: code route at this expected output size")
    ap.add_argument("--code-caps", default="32768,24576,24576,16384", help="v8: thinking cap per chain iteration")
    ap.add_argument("--code-budget", type=int, default=110_000, help="v8: generated tokens per chain")
    ap.add_argument("--code-answer-cap", type=int, default=6144, help="v8: tokens for the code after the thinking "
                    "(request 1 asks cap + this, a forced commit this many more)")
    ap.add_argument("--min-code-tasks", type=int, default=0, help="v8 commit: code tasks to run even when "
                    "--max-outputs cuts them off")
    ap.add_argument("--inline-commit", action="store_true", help="v7.3 TB: commit inside the stage-1 request "
                    "(thinking_token_budget + --reasoning-config, patched holder): no re-prefill; off = version 7")
    ap.add_argument("--tb-patch", default="/kaggle/working/thinking_budget_state_patched.py",
                    help="v7.3 TB: the patched vllm/v1/sample/thinking_budget_state.py (sha-checked before install)")
    ap.add_argument("--tb-guard", type=int, default=3, help="v7.3 TB: forced records that must show the phrase at "
                    "the budget before TB stays on")
    args = ap.parse_args()
    args.uptime0 = up0
    args.url = args.url or f"http://localhost:{args.port}"
    args.sweep_at = args.end_time - args.sweep_margin
    args.admit_until = args.sweep_at - args.admit_margin

    if args.end_time - time.time() < args.min_start:
        log(f"only {(args.end_time - time.time()) / 60:.0f} min left, skipping Qwen")
        return
    if not os.path.exists(args.submission):
        log("no NVARC submission.json, skipping Qwen")
        return
    rerun = os.getenv("KAGGLE_IS_COMPETITION_RERUN")
    comp = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/"
    tasks_path = args.tasks or comp + ("arc-agi_test_challenges.json" if rerun else "arc-agi_evaluation_challenges.json")
    tasks = json.load(open(tasks_path))
    # NVARC's own base model also has config.json + safetensors, so match the Qwen3.8 mirror's layout
    model_dir = args.model_dir or find_model(args.model_glob)
    if model_dir is None:
        log("Qwen weights not found, skipping")
        return
    args.model_dir = model_dir
    log(f"model {model_dir}; tasks {tasks_path} ({len(tasks)}); {(args.end_time - time.time()) / 60:.0f} min left")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    votes = nvarc_votes(args.dumps)
    rstats = {}
    routed = route(tasks, votes, args.route_votes, tok, args.route_order, rstats)
    queue = routed[:args.max_outputs]
    n_out = sum(len(t["test"]) for t in tasks.values())
    log(f"routing: {len(queue)} of {n_out} outputs to Qwen ({sum(1 for q in queue if q[1] == 0)} without an NVARC "
        f"candidate); NVARC dumps for {len(votes)} outputs")
    if args.route_order != "v7":  # v7.3: G-C reads this line (routed count as v7's, 0 route() exceptions)
        log(f"route order {args.route_order}: {len(routed)} routed outputs, {rstats.get('errors', 0)} route() "
            f"exceptions (v7 key kept); first {[q[0] for q in queue[:6]]}")
    if not queue:
        return
    hplan = harness_setup(args, tasks, routed, tok) if args.harness in ("R", "A") else None
    args.prefix_cache = args.prefix_cache or (args.harness == "A" and hplan is not None)
    sp = None  # v7.3 TB: the venv site-packages the patched holder went into
    if args.inline_commit:  # before any server start: every engine process imports the holder once
        why = ("--prefix-cache (branch P and branch T are exclusive)" if args.prefix_cache else
               f"--harness {args.harness} (the watchdog and PROBE_TB run in the version 7 loop only)"
               if hplan is not None else None)
        if why is None:
            try:
                sp = vllm_site_packages()
                why = None if install_tb_patch(sp, args.tb_patch) else "patched holder not installed"
            except Exception as e:
                why = "patch install raised " + repr(e)[:200]
        args.inline_commit = why is None
        log(f"inline commit: {'ON' if args.inline_commit else 'OFF (' + why + '; version 7 commit)'}")

    proc, srv = None, None
    try:
        if not args.no_server:
            # NVARC's workers are hard-stopped just before this; give the driver time to free their memory
            t_wait = time.time()
            while time.time() - t_wait < 180:
                try:
                    used = [int(x) for x in subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=30).stdout.split()]
                except Exception:
                    used = []
                if used and max(used) < 1500:
                    break
                time.sleep(5)
            log(f"GPU memory used before server start: {used} MiB")
            import urllib.request
            while True:
                proc = start_server(args)
                up = False
                while time.time() < args.admit_until:
                    try:
                        urllib.request.urlopen(args.url + "/health", timeout=5)
                        up = True
                        break
                    except Exception:
                        if proc.poll() is not None:
                            break
                        time.sleep(5)
                if up or not (args.prefix_cache or args.inline_commit):
                    break
                # v8-A: the prefix-caching server did not come up; Mode A without it re-prefills every turn, so the
                # v7 direct path takes everything on a plain server
                try:
                    tail = "".join(open(args.server_log, errors="ignore").readlines()[-12:])
                except Exception:
                    tail = ""
                if args.inline_commit:  # v7.3 TB: the plain-restart fallback (stock holder, no --reasoning-config)
                    log("server with the inline commit did not come up; restarting as version 7. Log tail:", tail[-1500:])
                    stop_server(proc)
                    kill_group(proc)
                    if sp is not None and not restore_tb_patch(sp):
                        log("inline commit: the stock holder could not be restored (untracked requests are unaffected)")
                    args.inline_commit = False
                    # the dead server's GPU memory must be free first, or the plain server fails vLLM's memory check and
                    # the startup loop below ends the Qwen phase (version 7 would have run)
                    log(f"GPU memory used before the plain restart: {wait_gpu_free(120)} MiB")
                    time.sleep(10)
                    continue
                log("server with prefix caching did not come up; restarting without it, v7 direct path. Log tail:",
                    tail[-1500:])
                stop_server(proc)
                args.prefix_cache, hplan = False, None
                time.sleep(10)
            if not up:
                log("server did not come up; error lines of its log, then its tail:")
                try:
                    L = open(args.server_log, errors="ignore").readlines()
                    err = [l for l in L if re.search(r"Error|error:|Exception|CUDA|NCCL|driver|Traceback", l)
                           and "Warning" not in l and "warn(" not in l]
                    print("".join(err[:60]) + "\n....\n" + "".join(L[-25:]), flush=True)
                except Exception:
                    pass
                return
            log("server up")
        if args.inline_commit:  # v7.3: the engine-death watchdog runs with the inline commit only
            srv = {"proc": proc, "sp": sp, "restarts": 0}
        if hplan is not None:
            run_harness(args, tok, tasks, votes, queue, hplan)
        else:
            asyncio.run(main_async(args, tok, tasks, votes, queue, srv))
    finally:
        try:
            lines = [l.rstrip() for l in open(args.server_log) if "Avg generation throughput" in l]
            for l in lines[-3:]:
                log("server:", l[l.find("Avg prompt"):][:200])
        except Exception:
            pass
        stop_server(srv["proc"] if srv is not None else proc)  # v7.3: a restarted server is the one to stop
        log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never let the Qwen phase raise: NVARC's submission must survive
        log("FAILED, keeping submission.json as is:", repr(e))
