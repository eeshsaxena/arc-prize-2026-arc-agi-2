"""Glue between work_2026-10-07/hybrid/qwen_phase.py (Runner) and arc_code_harness (Mode R / Mode A).

Reference sketch for v8, NOT yet run on Kaggle: copy into qwen_phase.py (or import it from the notebook bundle).
It reuses Runner.stream (the aiohttp streaming /v1/completions client with usage counting) as the harness generator
and Runner.tok as both the renderer and the token counter, so no server change is needed for Mode R.

Updated 2026-10-24 for the EXP-1 port (critic D3/D4/D5/D7):
  * gen(prompt, max_tokens, meta) clamps max_tokens to the window with the real tokenizer (prompt + max_tokens <=
    max_model_len - 16); the solver itself already keeps prompt + cap + 12288 inside it (build_refine_request);
  * a failed request becomes H.GenError with the HTTP status parsed from Runner.stream's message, so a 4xx loses
    that iteration only (D7) and a 5xx / dropped stream stops the chain (stop_reason "server");
  * every request can be appended to a records list with the D3 fields (prompt sha1, raw text, tokens, finish,
    cap, iteration, task, timing);
  * the sandbox runs in the harness's own executor (H.sandbox_executor), never asyncio's default one (D4).
Still missing for v8 (critic D6, D8): time-aware caps (Runner.solve's cap_time), an in-flight registry that sweep()
can force-commit, and the iteration-major scheduler that mixes chains with direct jobs.

Plan inside Runner.main loop (v8 sketch):
    routed = route(tasks, votes, route_votes, tok)                  # existing: low-vote outputs, best gain first
    code_tasks = {k.rsplit("_", 1)[0] for k, _, _ in routed
                  if H.route_mode(tasks[k.rsplit("_", 1)[0]], [int(k.rsplit("_", 1)[1])]) == "code"}
    direct_keys = [k for k, _, _ in routed if k.rsplit("_", 1)[0] not in code_tasks]
    -> run direct_keys through the existing solve(); run code_tasks through solve_code_task(); same deadline.
    -> merge: per output, H.merge_attempts(nvarc_ranked, votes, H.code_ranked([outcome], idx), direct_grid).
"""
import asyncio
import hashlib
import re
import time

import arc_code_harness as H

_HTTP_STATUS = re.compile(r"HTTP (\d{3})")


class HFTokens:
    """H.Tokens interface over a transformers tokenizer (Runner.tok)."""
    exact = True

    def __init__(self, tok):
        self.tok = tok
        self.path = getattr(tok, "name_or_path", None)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count(self, text):
        return len(self.encode(text))

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def truncate(self, text, n_tokens):
        ids = self.encode(text)
        return text if len(ids) <= n_tokens else self.decode(ids[:max(0, n_tokens)])


def make_gen(runner, records=None):
    tk = HFTokens(runner.tok)
    ctx = runner.a.max_model_len - H.CTX_SLACK

    async def gen(prompt: str, max_tokens: int, meta=None) -> H.GenResult:
        meta = dict(meta or {})
        n_prompt = meta.get("prompt_tokens")
        if n_prompt is None:
            n_prompt = await H.acount(tk, prompt)
        req = int(max_tokens)
        max_tokens = min(req, ctx - n_prompt)
        rec = {"task": meta.get("task"), "iteration": meta.get("iteration"), "kind": meta.get("kind"),
               "cap": meta.get("cap"), "max_tokens": max_tokens, "max_tokens_requested": req,
               "prompt_sha1": hashlib.sha1(prompt.encode("utf-8")).hexdigest(), "prompt_tokens_local": n_prompt,
               "ts": time.time()}
        st = {"text": "", "tokens": 0}
        try:
            if max_tokens < 1:
                raise RuntimeError("prompt of %d tokens leaves no room" % n_prompt)
            fin = await runner.stream(prompt, max_tokens, st)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # D7: a 4xx loses this iteration only; anything else stops the chain (H.infra_error)
            rec.update(status="error", error=repr(e)[:300], text=st["text"], usage_completion_tokens=st["tokens"],
                       seconds=round(time.time() - rec["ts"], 3))
            if records is not None:
                records.append(rec)
            m = _HTTP_STATUS.search(str(e))  # Runner.stream raises RuntimeError("HTTP <status>: ...")
            raise H.GenError(repr(e)[:300], partial_tokens=st["tokens"], status=int(m.group(1)) if m else None)
        rec.update(status="ok", finish_reason=fin, text=st["text"], usage_completion_tokens=st["tokens"],
                   seconds=round(time.time() - rec["ts"], 3))
        if records is not None:
            records.append(rec)
        return H.GenResult(H.clean_completion(st["text"]), st["tokens"], fin or "stop", prompt_tokens=n_prompt)
    return gen, tk


def make_render(runner):
    def render(messages, tools=None, enable_thinking=True, **kw):
        return runner.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=enable_thinking, reasoning_effort=runner.a.effort,
                                              preserve_thinking=True)
    return render


async def solve_code_task(runner, tid: str, mode: str = "R", records=None):
    gen, tk = make_gen(runner, records)
    render = make_render(runner)
    deadline = runner.a.sweep_at - 60
    if mode == "R":
        return await H.solve_refine(tid, runner.tasks[tid], gen, render, deadline, tk=tk,
                                    ctx_limit=runner.a.max_model_len - H.CTX_SLACK)
    # Mode A only with --enable-prefix-caching on the server; otherwise pass preserve_thinking=False
    return await H.solve_agent(tid, runner.tasks[tid], gen, render, deadline, preserve_thinking=True)
