"""Offline check: does version 7's client (work_2026-10-07/hybrid/qwen_phase.py, Runner.stream / Runner.solve) read a
tabbyAPI /v1/completions SSE stream correctly?

The fake streams below copy the chunk layout of tabbyAPI commit 8abf805 (kibuna's qw-runtime-e snapshot, 2026-10-17):
endpoints/OAI/utils/completion.py _compose_serialize_stream_chunk / _compose_serialize_stream_usage_chunk
(raw copies in ../raw/tabby/). With stream_options.include_usage and n = 1, tabby SUPPRESSES finish_reason in the last
content chunk and sends it in a separate usage chunk whose choices[0] carries finish_reason and text "". sse_starlette
also interleaves ": ping" comment lines. There is no per-chunk usage (no continuous_usage_stats). An error inside the
stream is one data line with an {"error": ...} object and no [DONE].

Run: python -P test_tabby_sse_compat.py   (no network, no GPU; prints PASS/FAIL per case)
"""
import asyncio, importlib.util, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
QP = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "work_2026-10-07", "hybrid", "qwen_phase.py"))
spec = importlib.util.spec_from_file_location("qwen_phase", QP)
qp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qp)


def chunk(text, finish=None, rid="abc"):
    return {"id": f"chatcmpl-{rid}", "object": "text_completion",
            "choices": [{"index": 0, "text": text, "finish_reason": finish}], "created": 0, "model_name": "fn"}


def usage_chunk(finish, n_prompt, n_comp, rid="abc"):
    return {"id": f"chatcmpl-{rid}", "object": "text_completion",
            "choices": [{"index": 0, "text": "", "finish_reason": finish}], "created": 0,
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_comp, "total_tokens": n_prompt + n_comp}}


def sse(objs, done=True, pings=True):
    out = []
    for i, o in enumerate(objs):
        if pings and i % 3 == 1:
            out.append(b": ping - 2026-10-31 00:00:00\r\n\r\n")
        out.append(b"data: " + json.dumps(o).encode() + b"\r\n\r\n")
    if done:
        out.append(b"data: [DONE]\r\n\r\n")
    # aiohttp's StreamReader iterates line by line
    lines = []
    for b in out:
        lines += [l + b"\n" for l in b.split(b"\n") if l]
    return lines


class FakeResp:
    def __init__(self, lines, status=200):
        self.status, self._lines, self.closed = status, lines, False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def text(self):
        return "".join(l.decode() for l in self._lines)

    def close(self):
        self.closed = True

    @property
    def content(self):
        async def gen():
            for l in self._lines:
                yield l
        return gen()


class FakeSession:
    def __init__(self, lines, status=200):
        self.lines, self.status, self.bodies = lines, status, []

    def post(self, url, json=None):
        self.bodies.append((url, json))
        return FakeResp(self.lines, self.status)


def fake_tok(text, add_special_tokens=True):
    return {"input_ids": list(range(max(1, len(text) // 4)))}


def make_runner(lines, status=200, abort_at=0):
    args = types.SimpleNamespace(url="http://localhost:8000", seq_rate_prior=15.0, abort_at=abort_at,
                                 inline_commit=False, max_model_len=81920, answer_cap=6144, think_cap=61440,
                                 effort="xhigh", sweep_answer_cap=3072)
    s = FakeSession(lines, status)
    r = qp.Runner(args, fake_tok, {}, {}, s)
    return r, s


async def run_stream(lines, watch=None, status=200, abort_at=0):
    r, s = make_runner(lines, status, abort_at)
    st = {"text": "", "tokens": 0}
    try:
        fin = await r.stream("PROMPT", 1000, st, watch)
    except Exception as e:  # noqa: BLE001
        fin = "EXC " + repr(e)[:80]
    return fin, st, s


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" :: " + detail if detail else ""))
    return cond


async def main():
    ok = True
    think = "<think>\nrows 0 0 0\n" * 3
    # 1 natural finish: '</think>' visible (tabby decodes with decode_special_tokens=True), finish in the usage chunk
    objs = [chunk(think), chunk("</think>\n\n"), chunk("[[1, 2], [3, 4]]"), chunk("", None), usage_chunk("stop", 900, 456)]
    fin, st, s = await run_stream(sse(objs))
    ok &= check("natural: finish_reason read from the usage chunk", fin == "stop", f"fin={fin}")
    ok &= check("natural: completion_tokens from the final usage", st["tokens"] == 456, str(st["tokens"]))
    ok &= check("natural: grid parsed after </think>", qp.parse_grid(st["text"].rsplit("</think>", 1)[-1]) == [[1, 2], [3, 4]])
    body = s.bodies[0][1]
    ok &= check("request: /v1/completions, raw string prompt, stream + include_usage",
                s.bodies[0][0].endswith("/v1/completions") and isinstance(body["prompt"], str) and body["stream"]
                and body["stream_options"]["include_usage"], json.dumps(body)[:160])
    ok &= check("request: no loop_detect_window in v7's body (tabby default 800 = loop stop ON)",
                "loop_detect_window" not in body, "client change needed: send loop_detect_window 0")
    # 2 length: the cap was hit while thinking -> Runner.solve would run the two-stage commit
    objs = [chunk(think), chunk("still thinking"), usage_chunk("length", 900, 1000)]
    fin, st, _ = await run_stream(sse(objs))
    ok &= check("length: finish 'length' -> two-stage commit path", fin == "length" and "</think>" not in st["text"], f"fin={fin}")
    # 3 no usage requested / missing usage chunk but finish_reason in the last content chunk (include_usage off)
    objs = [chunk(think), chunk("</think>\n\n[[5]]", "stop")]
    fin, st, _ = await run_stream(sse(objs))
    ok &= check("no usage chunk: finish read from content chunk, tokens stay 0 (rate estimator skips it)",
                fin == "stop" and st["tokens"] == 0, f"fin={fin} tokens={st['tokens']}")
    # 4 error inside the stream (tabby get_generator_error), no [DONE]: version 7 (watchdog off) returns fin None
    objs = [chunk(think), {"error": {"message": "Completion aborted. Please check the server console.", "code": 500}}]
    fin, st, _ = await run_stream(sse(objs, done=False))
    ok &= check("in-stream error, watchdog off: fin None (booked 'natural', no grid; silent)", fin is None, f"fin={fin}")
    # 5 HTTP error before streaming (tabby check_context_length -> HTTPException): RuntimeError 'HTTP 4xx'
    fin, st, _ = await run_stream([b'{"detail": "context length"}\n'], status=400)
    ok &= check("HTTP 400 before the stream: RuntimeError('HTTP 400 ...') -> error record", str(fin).startswith("EXC RuntimeError('HTTP 400"), str(fin))
    # 6 A1 watch without per-chunk usage (commit mode --abort-at 6144): local token counting kicks in
    long = "x" * 20000
    objs = [chunk(long), chunk(long), usage_chunk("length", 10, 9000)]
    seen = []
    fin, st, _ = await run_stream(sse(objs), watch=lambda t: seen.append(len(t)) or False, abort_at=1000)
    ok &= check("A1 watch with no per-chunk usage: local count reaches abort_at and aborts", fin == qp.A1_ABORT and bool(seen), f"fin={fin} seen={seen[:2]}")
    print("ALL PASS (the loop_detect_window line PASSES by confirming v7 does not send it: a client change is needed)" if ok else "SOME FAIL")


asyncio.run(main())
