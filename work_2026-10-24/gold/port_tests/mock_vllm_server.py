"""Fake OpenAI-compatible vLLM server for CPU dry runs of the Mode R port (no model, no network beyond localhost).

Endpoints: POST /v1/completions (SSE streaming with stream_options.include_usage, or plain JSON), GET /health,
GET /metrics (Prometheus text with vllm:* counters and a histogram that the poller must drop), GET /stats (what the
tests assert on), POST /reset.

Completions are scripted for three REAL eval2 tasks (rehearsal ev2_ch.json indexing), chosen by task fingerprint
(the first train input as JSON rows in the prompt), stage (fresh iteration / forced commit / continuation) and the
n-th call of that stage for that task:
  7b5033c1 (direct bucket): it1 wrong program (identity, natural); it2 the correct program, but the FIRST attempt of
           that request gets HTTP 500 when --inject-errors (client retry path, D7)
  1ae2feb7 (direct bucket): it1 over-long: finish_reason "length" with exactly max_tokens filler tokens and no
           </think>; the forced commit re-opens the code fence and writes the correct program (also in phase B)
  981571dc (code bucket, 30x30): it1 no code block (malformed, grid answer); it2 syntax error; it3 infinite loop
           (sandbox timeout); it4 the correct numpy program
Any other task: a natural finish with the identity program. With --tokenizer, usage counts are exact (Qwen3.8
tokenizer.json); requests with prompt + max_tokens > --max-model-len get vLLM's HTTP 400, and /stats counts them.

  python mock_vllm_server.py --port 18000 --challenges ev2_ch.json --tokenizer tokenizer.json [--delay 0.2]
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json

from aiohttp import web

FORCE_COMMIT_CODE = ("\n\nI am out of thinking time, so I will now write my best transform function.\n</think>\n\n"
                     "```python\n")

PROG = {}
PROG["7b5033c1"] = '''from collections import Counter

def transform(grid):
    H, W = len(grid), len(grid[0])
    bg = Counter(v for row in grid for v in row).most_common(1)[0][0]
    cells = {(r, c) for r in range(H) for c in range(W) if grid[r][c] != bg}

    def nb(p):
        r, c = p
        return [q for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if q in cells]

    ends = [p for p in cells if len(nb(p)) <= 1]
    cur = min(ends) if ends else min(cells)
    order, seen = [], set()
    while cur is not None:
        order.append(cur)
        seen.add(cur)
        nxt = [q for q in nb(cur) if q not in seen]
        cur = min(nxt) if nxt else None
    return [[grid[r][c]] for r, c in order]
'''
PROG["1ae2feb7"] = '''def transform(grid):
    H, W = len(grid), len(grid[0])
    best = None
    for c in range(W):
        vals = [grid[r][c] for r in range(H) if grid[r][c] != 0]
        if not vals:
            continue
        n = max(vals.count(v) for v in set(vals))
        if best is None or n > best[0]:
            best = (n, c)
    wc = best[1]
    left = sum(1 for r in range(H) for c in range(wc) if grid[r][c] != 0)
    right = sum(1 for r in range(H) for c in range(wc + 1, W) if grid[r][c] != 0)
    src_cols = list(range(wc - 1, -1, -1)) if left >= right else list(range(wc + 1, W))
    dst_cols = list(range(wc + 1, W)) if left >= right else list(range(wc - 1, -1, -1))
    out = [row[:] for row in grid]
    for r in range(H):
        segs, i = [], 0
        while i < len(src_cols):
            v = grid[r][src_cols[i]]
            if v == 0:
                i += 1
                continue
            j = i
            while j < len(src_cols) and grid[r][src_cols[j]] == v:
                j += 1
            segs.append((v, j - i))
            i = j
        for v, n in reversed(segs):
            for k in range(0, len(dst_cols), n):
                out[r][dst_cols[k]] = v
    return out
'''
PROG["981571dc"] = '''import numpy as np

def transform(grid):
    o = np.array(grid)
    n = o.shape[0]
    for _ in range(4):
        m = o == 0
        if not m.any():
            break
        o[m] = o.T[m]
        for i in range(n):
            for j in range(n):
                if o[i, j] == 0:
                    for a, b in ((n + 1 - i, j), (i, n + 1 - j), (j, i)):
                        if 0 <= a < n and 0 <= b < n and o[a, b] != 0:
                            o[i, j] = o[a, b]
                            break
    return o.tolist()
'''
IDENTITY = "def transform(grid):\n    return [row[:] for row in grid]\n"


def natural(thought: str, code: str | None, tail: str = "") -> dict:
    ans = ("```python\n" + code + "```" if code is not None else "") + tail
    return {"text": thought + "\n</think>\n\n" + ans, "finish": "stop"}


SCRIPTS = {
    "7b5033c1": {"think": [natural("The path colours are listed top to bottom; maybe the grid is unchanged.", IDENTITY),
                           dict(natural("Follow the path from its top end and list each cell's colour.",
                                        PROG["7b5033c1"]), fail_first=500)]},
    "1ae2feb7": {"think": [{"text": None, "finish": "length"}],
                 "force": [{"text": "```python\n" + PROG["1ae2feb7"] + "```", "finish": "stop"}]},
    "981571dc": {"think": [natural("The answer grid:", None, "[[1, 2], [3, 4]]"),
                           natural("Fill the holes by symmetry.", "def transform(grid)\n    return grid\n"),
                           natural("Iterate until stable.", "def transform(grid):\n    while True:\n        pass\n"),
                           natural("The grid is symmetric about the main diagonal and about row/column 15.5.",
                                   PROG["981571dc"])]},
}
DEFAULT = {"think": [natural("Unknown puzzle.", IDENTITY)], "force": [{"text": IDENTITY + "```", "finish": "stop"}],
           "continue": [{"text": "\n```", "finish": "stop"}]}


class Mock:
    def __init__(self, a):
        self.a = a
        self.tok = None
        if a.tokenizer:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(a.tokenizer)
        self.fp = {}
        if a.challenges:
            ch = json.load(open(a.challenges, encoding="utf-8"))
            for tid in SCRIPTS:
                if tid in ch:
                    g = ch[tid]["train"][0]["input"]
                    self.fp[tid] = "[" + ",\n".join(json.dumps(r) for r in g) + "]"
        self.reset()

    def reset(self):
        self.calls = collections.Counter()
        self.failed_once = set()
        self.inflight = 0
        self.max_inflight = 0
        self.n_requests = 0
        self.violations = 0
        self.max_total = 0
        self.gen_tokens = 0
        self.prompt_tokens = 0
        self.by_kind = collections.Counter()
        self.log = []

    def count(self, text: str) -> int:
        if self.tok is None:
            return max(1, len(text) // 3)
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def classify(self, prompt: str) -> tuple[str, str]:
        task = next((t for t, f in self.fp.items() if f in prompt), "?")
        if prompt.endswith(FORCE_COMMIT_CODE):
            return task, "force"
        k = prompt.rfind("<|im_start|>assistant\n")
        return task, ("continue" if k >= 0 and "</think>" in prompt[k:] else "think")

    def respond(self, prompt: str, max_tokens: int) -> tuple[dict, str, str, int]:
        task, kind = self.classify(prompt)
        scr = SCRIPTS.get(task, DEFAULT)
        seq = scr.get(kind) or DEFAULT[kind]
        n = self.calls[(task, kind)]
        item = dict(seq[min(n, len(seq) - 1)])
        return item, task, kind, n

    async def completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        prompt, max_tokens = body["prompt"], int(body.get("max_tokens", 16))
        n_prompt = self.count(prompt)
        self.n_requests += 1
        total = n_prompt + max_tokens
        self.max_total = max(self.max_total, total)
        if total > self.a.max_model_len:
            self.violations += 1
            return web.json_response({"object": "error", "type": "BadRequestError", "code": 400, "message": (
                "This model's maximum context length is %d tokens. However, you requested %d tokens (%d in the "
                "messages, %d in the completion)." % (self.a.max_model_len, total, n_prompt, max_tokens))}, status=400)
        item, task, kind, n = self.respond(prompt, max_tokens)
        key = (task, kind, n)
        if self.a.inject_errors and item.get("fail_first") and key not in self.failed_once:
            self.failed_once.add(key)
            self.log.append({"task": task, "kind": kind, "n": n, "status": item["fail_first"]})
            return web.json_response({"object": "error", "message": "injected failure"}, status=item["fail_first"])
        self.calls[(task, kind)] += 1
        self.by_kind[kind] += 1
        if item["text"] is None:  # over-long: exactly max_tokens filler tokens, never closes </think>
            text = " ok" * max_tokens if self.tok is not None else "ok " * max_tokens
            n_comp = max_tokens
        else:
            text = item["text"]
            n_comp = self.count(text)
            if n_comp > max_tokens:  # honour the cap like the engine would
                text, n_comp = (self.tok.decode(self.tok.encode(text, add_special_tokens=False).ids[:max_tokens],
                                                skip_special_tokens=False) if self.tok else text[:max_tokens * 3],
                                max_tokens)
                item["finish"] = "length"
        self.gen_tokens += n_comp
        self.prompt_tokens += n_prompt
        self.log.append({"task": task, "kind": kind, "n": n, "status": 200, "prompt_tokens": n_prompt,
                         "max_tokens": max_tokens, "completion_tokens": n_comp, "finish": item["finish"]})
        usage = {"prompt_tokens": n_prompt, "completion_tokens": n_comp, "total_tokens": n_prompt + n_comp}
        self.inflight += 1
        self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.a.delay:
                await asyncio.sleep(self.a.delay)
            if not body.get("stream"):
                return web.json_response({"id": "cmpl-mock", "object": "text_completion", "model": body.get("model"),
                                          "choices": [{"index": 0, "text": text, "finish_reason": item["finish"]}],
                                          "usage": usage})
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            pieces = [text[i:i + 2000] for i in range(0, len(text), 2000)] or [""]
            for i, piece in enumerate(pieces):
                ch = {"index": 0, "text": piece, "logprobs": None,
                      "finish_reason": item["finish"] if i == len(pieces) - 1 else None}
                await resp.write(("data: " + json.dumps({"id": "cmpl-mock", "object": "text_completion",
                                                         "choices": [ch]}) + "\n\n").encode())
                if self.a.chunk_delay:
                    await asyncio.sleep(self.a.chunk_delay)
            if (body.get("stream_options") or {}).get("include_usage"):
                await resp.write(("data: " + json.dumps({"id": "cmpl-mock", "object": "text_completion",
                                                         "choices": [], "usage": usage}) + "\n\n").encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        finally:
            self.inflight -= 1

    async def metrics(self, request):
        lab = '{engine="0",model_name="qwen38"}'
        lines = ["# HELP vllm:generation_tokens_total Number of generation tokens processed.",
                 "# TYPE vllm:generation_tokens_total counter",
                 "vllm:generation_tokens_total%s %.1f" % (lab, self.gen_tokens),
                 "vllm:prompt_tokens_total%s %.1f" % (lab, self.prompt_tokens),
                 "vllm:num_requests_running%s %.1f" % (lab, self.inflight),
                 "vllm:num_requests_waiting%s 0.0" % lab,
                 "vllm:kv_cache_usage_perc%s %.3f" % (lab, min(1.0, 0.04 * self.inflight)),
                 "vllm:num_preemptions_total%s 0.0" % lab,
                 'vllm:e2e_request_latency_seconds_bucket{engine="0",le="1.0",model_name="qwen38"} 3.0',
                 "vllm:e2e_request_latency_seconds_count%s %d" % (lab, self.n_requests)]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def stats(self, request):
        return web.json_response({"requests": self.n_requests, "max_inflight": self.max_inflight,
                                  "violations": self.violations, "max_total": self.max_total,
                                  "by_kind": dict(self.by_kind),
                                  "calls": {"%s|%s" % k: v for k, v in self.calls.items()}, "log": self.log})

    async def do_reset(self, request):
        self.reset()
        return web.json_response({"ok": True})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--challenges")
    ap.add_argument("--tokenizer")
    ap.add_argument("--max-model-len", type=int, default=81920)
    ap.add_argument("--delay", type=float, default=0.0, help="seconds per request (concurrency tests)")
    ap.add_argument("--chunk-delay", type=float, default=0.0)
    ap.add_argument("--inject-errors", action="store_true")
    a = ap.parse_args()
    m = Mock(a)
    app = web.Application(client_max_size=64 * 2 ** 20)
    app.router.add_post("/v1/completions", m.completions)
    app.router.add_get("/health", lambda r: web.Response(text="ok"))
    app.router.add_get("/metrics", m.metrics)
    app.router.add_get("/stats", m.stats)
    app.router.add_post("/reset", m.do_reset)
    print("mock vLLM on %s:%d (tokenizer %s, fingerprints %s)" % (a.host, a.port, bool(m.tok), sorted(m.fp)),
          flush=True)
    web.run_app(app, host=a.host, port=a.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
