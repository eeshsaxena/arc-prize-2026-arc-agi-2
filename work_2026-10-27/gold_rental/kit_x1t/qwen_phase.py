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
    modes = modes or {}
    with open(sub_path) as f:
        sub = json.load(f)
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
    with open(sub_path + ".qtmp", "w") as f:
        json.dump(sub, f)
    os.replace(sub_path + ".qtmp", sub_path)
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
    queue = route(tasks, votes, args.route_votes, tok)[:args.max_outputs]
    n_out = sum(len(t["test"]) for t in tasks.values())
    log(f"routing: {len(queue)} of {n_out} outputs to Qwen ({sum(1 for q in queue if q[1] == 0)} without an NVARC "
        f"candidate); NVARC dumps for {len(votes)} outputs")
    if not queue:
        return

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
