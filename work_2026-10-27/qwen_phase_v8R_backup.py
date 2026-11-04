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


def route(tasks, votes, route_votes, tok):
    """Outputs for Qwen, best expected gain first. G2 (98 NVARC-failed eval2 outputs, 45K cap): Qwen solves
    32% where NVARC has a low-vote candidate (47% at 1 vote) but only 18% where NVARC has none, in both
    prompt-size halves. So: NVARC candidate with fewest votes first, then no-candidate outputs (which on
    the hidden set also include the tasks NVARC never reached), shortest prompt first within each tier."""
    items = []
    for tid, t in tasks.items():
        for i in range(len(t["test"])):
            k = f"{tid}_{i}"
            v = votes.get(k, 0)
            if v < route_votes:
                n = len(tok(build_text(t, i))["input_ids"])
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


def start_server(args):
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


# ---------------------------------------------------------------- client
class Runner:
    def __init__(self, args, tok, tasks, votes, session):
        self.a, self.tok, self.tasks, self.votes, self.s = args, tok, tasks, votes, session
        self.answers, self.records, self.inflight = {}, [], {}
        self.modes, self.n_abort = {}, 0  # v6: finish mode per answered key (A3 merge), A1 abort count
        self.rate = args.seq_rate_prior  # tokens/s per sequence, refined from finished requests
        self.fc = len(tok(FORCE_COMMIT, add_special_tokens=False)["input_ids"])

    def length_cap(self, prompt):
        """Thinking tokens that fit: the TEMPLATED prompt (what the server counts; route() counts ~52 fewer)
        + thinking + the forced-commit text + the answer budget + slack must stay within max_model_len (v5)."""
        return self.a.max_model_len - len(self.tok(prompt)["input_ids"]) - self.a.answer_cap - self.fc - 128

    def prompt(self, key):
        tid, idx = key.rsplit("_", 1)
        msg = [{"role": "user", "content": build_text(self.tasks[tid], int(idx))}]
        return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True, reasoning_effort=self.a.effort)

    async def stream(self, prompt, max_tokens, st, watch=None):
        """v6 A1: with `watch`, usage comes on every chunk and, once st["tokens"] reaches --abort-at while the
        trace is still running, watch(text) is asked once; False -> close the stream (vLLM aborts the request
        on disconnect, as at the sweep) and return A1_ABORT."""
        opts = {"include_usage": True}
        if watch:
            opts["continuous_usage_stats"] = True
        body = {"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
                "top_k": 20, "skip_special_tokens": False, "stream": True, "stream_options": opts}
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
                if ev.get("usage"):
                    st["tokens"] = ev["usage"].get("completion_tokens", st["tokens"])
                    st["usage"] = True
                for ch in ev.get("choices", []):
                    st["text"] += ch.get("text") or ""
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
        return fin

    async def commit(self, prompt, st, budget):
        """Finish an answer from a (possibly partial) trace: continue if thinking closed, else force."""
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
        await self.stream(prompt + tail, budget, st2)
        return tail + st2["text"], st2["tokens"]

    def finish(self, key, text, rec):
        g = parse_grid(text.rsplit("</think>", 1)[-1])
        rec.update(parsed=g is not None, seconds=round(time.time() - rec["t0"], 1))
        self.modes[key] = rec.get("mode")  # v6 A3: merge() lets only a natural finish displace a 3+-vote attempt_2
        if g is not None:
            self.answers[key] = g
        self.records.append(rec)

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
        try:
            fin = await self.stream(prompt, cap, st, watch)
            rec.update(stage1=st["tokens"], finish=fin)
            text = st["text"]
            if fin == A1_ABORT:  # NVARC candidate: keep its attempts; blank: a cheap forced commit
                self.n_abort += 1
                rec["mode"] = "aborted"
                if rec["votes"] == 0 and not self.a.no_abort_commit_blank:
                    text, n2 = await self.commit(prompt, st, self.a.sweep_answer_cap)
                    rec["stage2"] = n2
                    self.inflight.pop(key, None)
                    self.finish(key, text, rec)
                else:
                    self.inflight.pop(key, None)
                    rec.update(parsed=False, seconds=round(time.time() - rec["t0"], 1))
                    self.records.append(rec)
                return
            if fin == "length":
                text, n2 = await self.commit(prompt, st, self.a.answer_cap)
                rec.update(stage2=n2, mode="continued" if "</think>" in st["text"] else "forced")
            else:
                rec["mode"] = "natural"
            el = time.time() - rec["t0"]
            if st["tokens"] > 2000 and el > 60:
                self.rate = 0.8 * self.rate + 0.2 * (st["tokens"] / el)
            self.inflight.pop(key, None)
            self.finish(key, text, rec)
        except asyncio.CancelledError:  # deadline: stays in self.inflight so sweep() can commit it
            raise
        except Exception as e:
            self.inflight.pop(key, None)
            rec.update(error=repr(e)[:200])
            self.records.append(rec)

    async def sweep(self):
        """Deadline: cut every in-flight trace and force-commit it from what it has."""
        jobs = []
        for key, (prompt, st, rec) in list(self.inflight.items()):
            if len(st["text"]) < 200:
                continue
            async def one(key=key, prompt=prompt, st=st, rec=rec):
                try:
                    text, n2 = await self.commit(prompt, st, self.a.sweep_answer_cap)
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
        _, n2 = await run.commit(prompt, st, run.a.answer_cap)
        log(f"PROBE_STAGE2 {'OK' if n2 >= 1 else 'FAIL'}: key {key}, prompt+trace "
            f"{len(run.tok(prompt + st['text'])['input_ids'])} tokens, answer {n2} tokens, {time.time() - t0:.0f}s")
    except Exception as e:
        log(f"PROBE_STAGE2 FAIL: {e!r}"[:400])


async def main_async(args, tok, tasks, votes, queue):
    import aiohttp
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=args.concurrency + 8)) as s:
        run = Runner(args, tok, tasks, votes, s)
        if args.probe and queue:
            await probe_stage2(run, max(queue, key=lambda q: q[2])[0])
        pending, last_merge, n_merged = set(), time.time(), 0
        t_client = time.time()
        qi = 0
        while True:
            now = time.time()
            while qi < len(queue) and len(pending) < args.concurrency and now < args.admit_until:
                k, v, n = queue[qi]
                qi += 1
                pending.add(asyncio.create_task(run.solve(k, n)))
            if not pending or now >= args.sweep_at:
                break
            done, pending = await asyncio.wait(pending, timeout=30, return_when=asyncio.FIRST_COMPLETED)
            if len(run.answers) > n_merged and (time.time() - last_merge > 300 or len(run.answers) - n_merged >= 10):
                ch = merge(args.submission, run.answers, votes, run.modes)
                n_merged, last_merge = len(run.answers), time.time()
                ok = sum(1 for r in run.records if r.get("parsed"))
                log(f"merged {n_merged} answers ({ch} attempts changed); finished {len(run.records)}, "
                    f"parsed {ok}, admitted {qi}/{len(queue)}, in flight {len(pending)}, seq rate {run.rate:.1f} tok/s")
        if pending:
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
        with open(args.records, "w") as f:
            for r in run.records:
                f.write(json.dumps({k: v for k, v in r.items() if k != "t0"}) + "\n")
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


def sandbox_selfcheck(H):
    """The sandbox must run a numpy program, kill an endless loop and (POSIX) refuse a 6 GB allocation (RLIMIT_AS);
    otherwise the harness stays off. One log line for the commit read-out."""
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
        ok = ok_np and ok_loop and ok_mem is not False
        log(f"SANDBOX_CHECK {'OK' if ok else 'FAIL'}: python {info['python']}, numpy program {ok_np}, loop killed "
            f"{ok_loop} ({st['seconds']} s), 6 GB allocation refused {ok_mem}, network: {info['network']}, "
            f"prefix {info['prefix']}, user {info.get('user')}")
        return ok
    except Exception as e:
        log(f"SANDBOX_CHECK FAIL: {e!r}"[:300])
        return False


class CodeChain:
    """One Mode R chain: one task, all of its routed outputs."""

    def __init__(self, tid, keys, tier, ptoks):
        self.tid, self.keys, self.tier, self.ptoks = tid, keys, tier, ptoks
        self.cands, self.iters = [], []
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
                        "iters": ch.iters, "candidates": [self.H.cand_record(c) for c in ch.cands]})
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
                        pending.add(asyncio.create_task(hz.step(hz.chains[ident])))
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
        if err is not None:
            raise err
        return run


def harness_setup(args, tasks, routed, tok):
    """--harness R: import arc_code_harness, split the routed outputs into chains and direct jobs, prepare the EXP-1
    renderer / token counter and start the sandbox self-check (a thread, while the server loads). None -> v7 path."""
    try:
        import arc_code_harness as H
        caps = tuple(int(x) for x in args.code_caps.split(","))
        if not caps or min(caps) < H.MIN_THINK_CAP or args.code_answer_cap < 256:
            raise ValueError(f"bad --code-caps {args.code_caps!r} (each >= {H.MIN_THINK_CAP}) or --code-answer-cap "
                             f"{args.code_answer_cap}")
        chains, direct = harness_plan(args, H, tasks, routed)
        if not chains:
            log("harness R: no routed task is code-routed, v7 direct path")
            return None
        tk, render, how = harness_text_tools(H, args.model_dir, tok, args.effort)
        out = [CodeChain(t, keys, tier, tk.count(H.refine_prompt(tasks[t], [], render))) for t, keys, tier in chains]
        res = {}
        th = threading.Thread(target=lambda: res.update(ok=sandbox_selfcheck(H)), daemon=True)
        th.start()
        log(f"harness R: {len(out)} code tasks ({sum(len(c.keys) for c in out)} routed outputs, expected >= "
            f"{args.code_min_cells} cells) + {len(direct)} direct outputs; caps {caps}, code {args.code_answer_cap}, "
            f"budget {args.code_budget}, "
            f"{args.concurrency} slots shared; {how}; arc_code_harness {getattr(H, '__file__', '?')}")
        return {"H": H, "chains": out, "direct": direct, "tk": tk, "render": render, "check": th, "check_res": res}
    except Exception as e:
        log("harness R unavailable, v7 direct path:", repr(e)[:300])
        return None


def run_harness(args, tok, tasks, votes, queue, hp):
    """Run the v8 phase; if the sandbox self-check failed, or the phase itself raised, the v7 direct path takes the
    outputs nothing has answered yet (plan 1.9). NVARC's submission.json is never left half-written."""
    hp["check"].join(timeout=180)
    if not hp["check_res"].get("ok"):
        log("harness R off: sandbox self-check failed or timed out, v7 direct path")
        return asyncio.run(main_async(args, tok, tasks, votes, queue))
    try:
        with open(args.submission) as f:
            hp["base"] = json.load(f)
    except Exception as e:
        log("harness R off: cannot read the NVARC submission:", repr(e)[:200])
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-time", type=float, required=True, help="epoch by which everything must be written")
    ap.add_argument("--submission", default="/kaggle/working/submission.json")
    ap.add_argument("--tasks", default=None, help="challenges JSON (default: competition test or eval file)")
    ap.add_argument("--dumps", default="/kaggle/inference_outputs")
    ap.add_argument("--model-glob", default="/kaggle/input/**/layers-0.safetensors")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--route-votes", type=int, default=3)  # v5: 3-vote outputs mostly displace NVARC's attempt_2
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
    ap.add_argument("--records", default="/kaggle/working/qwen_records.jsonl")
    ap.add_argument("--no-server", action="store_true", help="use an already running server at --url")
    ap.add_argument("--url", default=None)
    ap.add_argument("--harness", choices=["off", "R"], default="off", help="v8: R = Mode R code chains "
                    "(arc_code_harness.py) for routed tasks with a large expected output; off = v7")
    ap.add_argument("--code-min-cells", type=int, default=600, help="v8: code route at this expected output size")
    ap.add_argument("--code-caps", default="32768,24576,24576,16384", help="v8: thinking cap per chain iteration")
    ap.add_argument("--code-budget", type=int, default=110_000, help="v8: generated tokens per chain")
    ap.add_argument("--code-answer-cap", type=int, default=6144, help="v8: tokens for the code after the thinking "
                    "(request 1 asks cap + this, a forced commit this many more)")
    ap.add_argument("--min-code-tasks", type=int, default=0, help="v8 commit: code tasks to run even when "
                    "--max-outputs cuts them off")
    args = ap.parse_args()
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
    routed = route(tasks, votes, args.route_votes, tok)
    queue = routed[:args.max_outputs]
    n_out = sum(len(t["test"]) for t in tasks.values())
    log(f"routing: {len(queue)} of {n_out} outputs to Qwen ({sum(1 for q in queue if q[1] == 0)} without an NVARC "
        f"candidate); NVARC dumps for {len(votes)} outputs")
    if not queue:
        return
    hplan = harness_setup(args, tasks, routed, tok) if args.harness == "R" else None

    proc = None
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
            proc = start_server(args)
            import urllib.request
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
        if hplan is not None:
            run_harness(args, tok, tasks, votes, queue, hplan)
        else:
            asyncio.run(main_async(args, tok, tasks, votes, queue))
    finally:
        try:
            lines = [l.rstrip() for l in open(args.server_log) if "Avg generation throughput" in l]
            for l in lines[-3:]:
                log("server:", l[l.find("Avg prompt"):][:200])
        except Exception:
            pass
        stop_server(proc)
        log("done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never let the Qwen phase raise: NVARC's submission must survive
        log("FAILED, keeping submission.json as is:", repr(e))
