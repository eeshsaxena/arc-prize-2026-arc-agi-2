"""Shared helpers for the v8 tests (CPU only, network only on 127.0.0.1, nothing pushed or submitted).

FakeServer: a real aiohttp OpenAI-compatible /v1/completions SSE server in a background thread (like vLLM: text chunks,
a final usage chunk with exact Qwen3.8 token counts, HTTP 400 for prompt + max_tokens > max_model_len). A test sets
`server.script(prompt, body) -> item` (or uses the default one); an item is a dict:
  {"text": str, "finish": "stop" | "length"}           stream the text (truncated to max_tokens like the engine)
  {"length": True}                                      exactly max_tokens filler tokens, finish "length", no </think>
  {"status": 400 | 500}                                 HTTP error, JSON body
  {"stall": str}                                        stream that text, then hang until the client disconnects
  {"delay": s, ...}                                     wait s seconds before the response
Every request is logged (arrival time, prompt, body, kind/key/stage/n from the classifier, status, sent text,
disconnect) and in-flight requests are counted.

v7.3 TB emulation (requests with thinking_token_budget, as vLLM 0.27.1 + --reasoning-config + the patched holder): the
item's text (filler for {"length"}, the stall text for {"stall"}) is the model's own output; unless it closes its thinking
before p0 = budget - tp (tp = prompt tokens after the last '<think>') or stops before reaching p0, it is cut at p0 and
TB_PHRASE + the item's "tb_answer" follow (tb_output). Streamed in id chunks (tb_chunk ids), each carrying its delta
"token_ids" when the body asks for return_token_ids. Knobs (server attribute, or the same key in the item):
  tb_shift n     the phrase lands at p0 + n (misplaced)        tb_drop     no phrase at all (the model keeps going)
  tb_cut n       a stall item hangs after n ids                tb_no_ids   no token_ids in the chunks (server-level)
  tb_reject_keys {key: status}: budgeted requests for these keys get that HTTP status (server-level)
Fault knobs (server-level, counted over SSE chunks of all streams): die_after_chunks (the engine dies: os._exit(1) with
exit_on_death, else connections reset and /health 503), hang_after_chunks (alive, /health 503, streams stall),
error_after_chunks (vLLM's error event + [DONE] on every open stream, then the death), reset_after_chunks (that one
stream's connection is reset; the server stays healthy). req_log: every request (and its end) appended as JSON lines.
"""
from __future__ import annotations

import asyncio
import bz2
import contextlib
import importlib.util
import io
import json
import os
import pickle
import re
import socket
import sys
import threading
import time

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
HY = ROOT + "/work_2026-10-07/hybrid"
QP_V8 = HY + "/qwen_phase.py"
V7 = ROOT + "/work_2026-10-27/v7_snapshot"
QP_V7 = V7 + "/qwen_phase.py"
PORT = ROOT + "/work_2026-10-24/gold/duck_harness/port"
HARNESS_SRC = PORT + "/arc_code_harness.py"
TOKDIR = ROOT + "/work_2026-10-23/qwen38_tokenizer"
REH = ROOT + "/work_2026-10-07/hybrid/rehearsal"
CH, SOL, NVARC = REH + "/ev2_ch.json", REH + "/ev2_sol.json", REH + "/nvarc_submission.json"
ROUTE_FEATS = ROOT + "/work_2026-10-07/qwen38/route_feats_eval2.json"
MOCK = ROOT + "/work_2026-10-24/gold/port_tests/mock_vllm_server.py"

os.environ.setdefault("ARC_SANDBOX_TOTAL_S", "4")   # CPU tests: the endless-loop program is killed after 4 s
if PORT not in sys.path:
    sys.path.insert(0, PORT)

FAILS: list = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + str(detail)[:600] if detail != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(TOKDIR + "/tokenizer.json")
    return _TOK


def ntok(text):
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def jgrid(g):
    return "[" + ",\n".join(json.dumps(r) for r in g) + "]"


FORCE_COMMIT = "\n\nI am out of thinking time, so I will commit to my best answer now.\n</think>\n\n"
FORCE_COMMIT_CODE = ("\n\nI am out of thinking time, so I will now write my best transform function.\n</think>\n\n"
                     "```python\n")
R_HEAD = "You are an expert at solving ARC-AGI puzzles by writing Python code."
TB_PHRASE = FORCE_COMMIT.rstrip("\n")
THINK_ID, CLOSE_ID = 248068, 248069
TB_ANSWER = "\n\nThe answer:\n[[6, 6], [6, 6]]"


def tb_output(prompt, item, budget, max_tokens, shift=0, drop=False):
    """What a TB server streams for a scripted item -> (ids, finish, p0)."""
    tk = tokenizer()
    pids = tk.encode(prompt, add_special_tokens=False).ids
    last = max((i for i, t in enumerate(pids) if t == THINK_ID), default=None)
    p0 = budget - (0 if last is None else len(pids) - last - 1)
    if item.get("length"):
        own = tk.encode(" ok" * (max_tokens + 8), add_special_tokens=False).ids[:max_tokens]
    else:
        own = tk.encode(item.get("stall", item.get("text", "")), add_special_tokens=False).ids
    first = next((i for i, t in enumerate(own) if t == CLOSE_ID), None)
    if (first is not None and first < p0) or (first is None and len(own) <= p0) or item.get("tb_drop", drop):
        out = own
    else:
        pos = p0 + item.get("tb_shift", shift)
        think = own[:first] if first is not None else own
        if len(think) < pos:
            think = think + tk.encode(" ok" * (pos - len(think) + 8), add_special_tokens=False).ids
        out = (think[:pos] + tk.encode(TB_PHRASE, add_special_tokens=False).ids
               + tk.encode(item.get("tb_answer", TB_ANSWER), add_special_tokens=False).ids)
    if item.get("tb_cut") is not None:
        out = out[:item["tb_cut"]]
    if len(out) > max_tokens:
        return out[:max_tokens], "length", p0
    return out, "stop", p0


class FakeServer:
    def __init__(self, tasks: dict, max_model_len: int = 81920, chunk_chars: int = 400, port=None,
                 exit_on_death=False, req_log=None):
        self.tasks, self.max_model_len, self.chunk_chars = tasks, max_model_len, chunk_chars
        self.exit_on_death, self.req_log = exit_on_death, req_log
        self.fp = {t: jgrid(task["train"][0]["input"]) for t, task in tasks.items()}
        self.by_input = {}
        for t, task in tasks.items():
            for i, p in enumerate(task["test"]):
                self.by_input.setdefault(jgrid(p["input"]), f"{t}_{i}")
        self.script = None
        self.reset()
        if port is None:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
        self.port = port
        self.url = f"http://127.0.0.1:{self.port}"
        ready = threading.Event()
        threading.Thread(target=self._serve, args=(ready,), daemon=True).start()
        if not ready.wait(20):
            raise RuntimeError("fake server did not start")

    def reset(self):
        self.log, self.calls, self.inflight, self.max_inflight = [], {}, 0, 0
        self.lock = threading.Lock()
        self.tb_shift, self.tb_drop, self.tb_no_ids, self.tb_reject_keys, self.tb_chunk = 0, False, False, {}, 16
        self.die_after_chunks = self.hang_after_chunks = self.error_after_chunks = self.reset_after_chunks = 0
        self.chunks, self.dead, self.health_log, self.chunk_delay = 0, None, [], None

    def note(self, rec):
        """req_log (subprocess mock): one JSON line, file closed at once so a later os._exit loses nothing"""
        if self.req_log:
            with open(self.req_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    async def _fault(self, request, resp, ent):
        """Before each SSE chunk: count it, fire the fault knobs. -> True if this stream must end now."""
        with self.lock:
            self.chunks += 1
            n = self.chunks
        if self.reset_after_chunks and n == self.reset_after_chunks:
            ent["reset"] = True
            self.note({"fault": "reset", "i": ent.get("i"), "t": time.time()})
            request.transport.close()
            raise ConnectionResetError("scripted reset")
        for name, after in (("exit", self.die_after_chunks), ("hang", self.hang_after_chunks),
                            ("error", self.error_after_chunks)):
            if after and n >= after and self.dead is None:
                self.dead = name
                self.note({"fault": name, "t": time.time(), "chunks": n})
                if name == "error" and self.exit_on_death:
                    asyncio.get_running_loop().call_later(0.3, os._exit, 1)
        if self.dead == "exit":
            if self.exit_on_death:
                os._exit(1)
            request.transport.close()
            raise ConnectionResetError("engine died")
        if self.dead == "error":
            ent["error_event"] = True
            self.note({"error_event": ent.get("i"), "t": time.time()})
            err = {"object": "error", "message": "EngineCore encountered an issue. See stack trace (above) for the "
                   "root cause.", "type": "EngineDeadError", "param": None, "code": 500}
            await resp.write(b"data: " + json.dumps(err).encode() + b"\n\n")
            await resp.write(b"data: [DONE]\n\n")
            return True
        if self.dead == "hang":
            ent["hung"] = True
            while request.transport is not None and not request.transport.is_closing():
                await asyncio.sleep(0.05)
            raise ConnectionResetError("client went away from a hung engine")
        return False

    # ---- request classification
    def classify(self, prompt):
        """-> (kind, ident, stage): kind chain|direct|probe, ident task id (chain) or output key (direct)."""
        if R_HEAD in prompt:
            tid = next((t for t, f in self.fp.items() if f in prompt.split("## Test input", 1)[0]), "?")
            k = prompt.rfind("<|im_start|>assistant\n")
            if prompt.endswith(FORCE_COMMIT_CODE):
                stage = "force"
            elif FORCE_COMMIT_CODE in prompt[k:]:
                stage = "force_cont"      # sweep continuation of a cut forced-commit answer
            elif k >= 0 and "</think>" in prompt[k:]:
                stage = "continue"
            else:
                stage = "think"
            return "chain", tid, stage
        if "--Test Input--\n" in prompt:
            ti = prompt.split("--Test Input--\n", 1)[1].split("\n--End of Test Input--", 1)[0]
            key = self.by_input.get(ti, "?")
            k = prompt.rfind("<|im_start|>assistant\n")
            stage = "commit" if (FORCE_COMMIT in prompt or (k >= 0 and "</think>" in prompt[k:])) else "think"
            return "direct", key, stage
        return "other", "?", "?"

    # ---- server
    def _serve(self, ready):
        from aiohttp import web

        async def completions(request):
            body = await request.json()
            prompt, mt = body["prompt"], int(body.get("max_tokens", 16))
            kind, ident, stage = self.classify(prompt)
            with self.lock:
                n = self.calls.get((kind, ident, stage), 0)
                self.calls[(kind, ident, stage)] = n + 1
            ent = {"t": time.time(), "kind": kind, "id": ident, "stage": stage, "n": n, "max_tokens": mt,
                   "body": body, "prompt": prompt, "status": 200, "sent": "", "disconnected": False, "done": False}
            self.log.append(ent)
            ent["i"] = len(self.log) - 1
            budget = body.get("thinking_token_budget")
            if self.dead in ("exit", "error"):  # a dying engine refuses new requests
                ent["status"] = 500
                return web.json_response({"object": "error", "message": "EngineDeadError"}, status=500)
            n_prompt = ntok(prompt)
            ent["prompt_tokens"] = n_prompt
            if n_prompt + mt > self.max_model_len:
                ent["status"] = 400
                return web.json_response({"object": "error", "message": "maximum context length is %d tokens, you "
                                          "requested %d" % (self.max_model_len, n_prompt + mt)}, status=400)
            if budget is not None and ident in self.tb_reject_keys:
                ent["status"] = self.tb_reject_keys[ident]
                return web.json_response({"object": "error", "message": "thinking_token_budget is not supported"},
                                         status=ent["status"])
            item = (self.script(self, ent) if self.script else None) or default_item(self, ent)
            if item.get("delay"):
                await asyncio.sleep(item["delay"])
            if item.get("status"):
                ent["status"] = item["status"]
                return web.json_response({"object": "error", "message": "scripted HTTP %d" % item["status"]},
                                         status=item["status"])
            with self.lock:
                self.inflight += 1
                self.max_inflight = max(self.max_inflight, self.inflight)
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            try:
                await resp.prepare(request)
                if budget is not None:  # v7.3 TB emulation: id chunks with their token_ids
                    tk = tokenizer()
                    ids, fin, p0 = tb_output(prompt, item, budget, mt, self.tb_shift, self.tb_drop)
                    ent.update(tb_p0=p0, tb_text=tk.decode(ids, skip_special_tokens=False), sent_ids=[])
                    self.note({"i": ent["i"], "t": ent["t"], "kind": kind, "id": ident, "stage": stage, "body": body,
                               "tb_p0": p0, "tb_text": ent["tb_text"]})
                    stall = "stall" in item
                    step = self.tb_chunk
                    pieces = [ids[i:i + step] for i in range(0, len(ids), step)] or [[]]
                    for j, piece in enumerate(pieces):
                        if await self._fault(request, resp, ent):
                            return resp
                        last = j == len(pieces) - 1
                        text = tk.decode(piece, skip_special_tokens=False)
                        ch = {"index": 0, "text": text, "finish_reason": fin if (last and not stall) else None}
                        if body.get("return_token_ids") and not self.tb_no_ids:
                            ch["token_ids"] = piece
                        await resp.write(b"data: " + json.dumps({"choices": [ch]}).encode() + b"\n\n")
                        ent["sent"] += text
                        ent["sent_ids"] += piece
                        await asyncio.sleep(item.get("chunk_delay", self.chunk_delay or 0.001))
                    if stall:
                        while True:
                            await asyncio.sleep(0.05)
                            await resp.write(b": keepalive\n\n")
                    n_out = len(ent["sent_ids"])
                    usage = {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}
                    if (body.get("stream_options") or {}).get("include_usage"):
                        await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
                    await resp.write(b"data: [DONE]\n\n")
                    ent["done"] = True
                    self.note({"done": ent["i"], "t": time.time()})
                    return resp
                if self.req_log:
                    self.note({"i": ent["i"], "t": ent["t"], "kind": kind, "id": ident, "stage": stage, "body": body})
                if item.get("length"):
                    ids = tokenizer().encode(" ok" * (mt + 8), add_special_tokens=False).ids[:mt]
                    text, fin = tokenizer().decode(ids, skip_special_tokens=False), "length"
                elif "stall" in item:
                    text, fin = item["stall"], None
                else:
                    text, fin = item["text"], item.get("finish", "stop")
                    ids = tokenizer().encode(text, add_special_tokens=False).ids
                    if len(ids) > mt:
                        text, fin = tokenizer().decode(ids[:mt], skip_special_tokens=False), "length"
                pieces = [text[i:i + self.chunk_chars] for i in range(0, len(text), self.chunk_chars)] or [""]
                for j, piece in enumerate(pieces):
                    if await self._fault(request, resp, ent):
                        return resp
                    last = j == len(pieces) - 1
                    ch = {"index": 0, "text": piece, "finish_reason": fin if (last and fin) else None}
                    await resp.write(b"data: " + json.dumps({"choices": [ch]}).encode() + b"\n\n")
                    ent["sent"] += piece
                    await asyncio.sleep(item.get("chunk_delay", self.chunk_delay or 0.001))
                if fin is None:  # stall: hang until the client goes away
                    while True:
                        await asyncio.sleep(0.05)
                        await resp.write(b": keepalive\n\n")
                usage = {"prompt_tokens": n_prompt, "completion_tokens": ntok(ent["sent"]),
                         "total_tokens": n_prompt + ntok(ent["sent"])}
                if (body.get("stream_options") or {}).get("include_usage"):
                    await resp.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
                await resp.write(b"data: [DONE]\n\n")
                ent["done"] = True
                if self.req_log:
                    self.note({"done": ent["i"], "t": time.time()})
            except (ConnectionError, asyncio.CancelledError, RuntimeError):
                ent["disconnected"] = True
            finally:
                with self.lock:
                    self.inflight -= 1
            return resp

        async def health(request):
            self.health_log.append(time.time())
            self.note({"health": time.time(), "dead": self.dead})
            if self.dead is not None:
                return web.Response(status=503, text="engine dead")
            return web.Response(text="ok")

        async def run():
            app = web.Application(client_max_size=64 * 2 ** 20)
            app.router.add_post("/v1/completions", completions)
            app.router.add_get("/health", health)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", self.port, reuse_address=True if self.exit_on_death else None)
            await site.start()
            ready.set()
            while True:
                await asyncio.sleep(3600)
        asyncio.run(run())


def default_item(srv, ent):
    """Unscripted requests: a direct trace answers its test input's own shape with 3s; a chain writes identity."""
    if ent["kind"] == "direct":
        return {"text": "Looking at it.\n</think>\n\n[[3, 3], [3, 3]]", "finish": "stop"}
    if ent["kind"] == "chain":
        if ent["stage"] == "think":
            return {"text": "Guess.\n</think>\n\n```python\ndef transform(grid):\n    return [row[:] for row in grid]\n```",
                    "finish": "stop"}
        return {"text": "def transform(grid):\n    return [row[:] for row in grid]\n```", "finish": "stop"}
    return {"text": "ok", "finish": "stop"}


# ------------------------------------------------------------------ data
def eval2():
    ch = json.load(open(CH))
    sol = json.load(open(SOL))
    nv = json.load(open(NVARC))
    rf = {r["key"]: r for r in json.load(open(ROUTE_FEATS))}
    return ch, sol, nv, rf


def write_dumps(d, keys, nv, rf):
    """NVARC dumps with the route_feats top votes: `votes` copies of attempt_1 (+1 of attempt_2 if it differs)."""
    os.makedirs(d, exist_ok=True)
    for k in keys:
        v = rf[k]["top_votes"] if k in rf else 0
        if v <= 0:
            continue
        t, i = k.rsplit("_", 1)
        e = nv[t][int(i)]
        outs = [{"solution": e["attempt_1"]}] * v
        if e["attempt_2"] != e["attempt_1"]:
            outs.append({"solution": e["attempt_2"]})
        with bz2.BZ2File(os.path.join(d, k + ".pkl.bz2"), "w") as f:
            pickle.dump(outs, f)


def run_main(mod, argv, tag=""):
    """mod.main() in-process with sys.argv; returns the captured stdout."""
    old = sys.argv
    sys.argv = ["qwen_phase.py"] + [str(a) for a in argv]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def norm_log(out):
    """Log lines without clock, elapsed minutes, durations and rates (they differ between two runs)."""
    lines = []
    for l in out.splitlines():
        l = re.sub(r"^\d\d:\d\d:\d\d \[qwen \+[\d.]+m\] ", "", l)
        l = re.sub(r"\d+(\.\d+)?s\b", "<s>", l)
        l = re.sub(r"in [\d.]+ min = \d+ tok/s", "in <m> min = <r> tok/s", l)
        l = re.sub(r"seq rate [\d.]+ tok/s", "seq rate <r>", l)
        l = re.sub(r"\d+ min left", "<n> min left", l)
        lines.append(l)
    return lines


def lookup_program(task, sol_outputs, wrong_test=False):
    """A program that is right on every train pair by construction (zlib table keyed by the input), and on the test
    inputs returns the real solution (or, with wrong_test, a recoloured one): the verifier suite's trick."""
    import base64
    import hashlib
    import zlib
    table = {}
    for p in task["train"]:
        table[hashlib.sha1(json.dumps(p["input"]).encode()).hexdigest()[:16]] = p["output"]
    for p, g in zip(task["test"], sol_outputs):
        if wrong_test:
            g = [[(c + 1) % 10 for c in r] for r in g]
        table[hashlib.sha1(json.dumps(p["input"]).encode()).hexdigest()[:16]] = g
    blob = base64.b64encode(zlib.compress(json.dumps(table).encode(), 9)).decode()
    return ("import base64, hashlib, json, zlib\n_T = json.loads(zlib.decompress(base64.b64decode(\"%s\")))\n\n"
            "def transform(grid):\n    return _T[hashlib.sha1(json.dumps(grid).encode()).hexdigest()[:16]]\n" % blob)


def real_program_981571dc():
    src = open(MOCK, encoding="utf-8").read()
    m = re.search(r"PROG\[\"981571dc\"\] = '''(.*?)'''", src, re.S)
    return m.group(1)


def fence(code, thought="Let me write the program."):
    return thought + "\n</think>\n\n```python\n" + code.rstrip("\n") + "\n```"
