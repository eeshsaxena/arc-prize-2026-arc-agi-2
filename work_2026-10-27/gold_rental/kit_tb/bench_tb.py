#!/usr/bin/env python3
"""EXP-TB bench (G-TB2 on a Kaggle 4xL4 commit run, kaggle_tb/build_kernel.py; its helpers are reused by the G-TB1
rental kit): version 7's Qwen workload, comparing
  OFF   = two-stage forced commit (stage 1 to --cap, then prompt + trace + FORCE_COMMIT re-prefilled), exactly
          as work_2026-10-27/exp_p_kaggle/bench_pc.py, and
  TB    = in-stream forced commit: ONE request with thinking_token_budget=--cap and
          max_tokens=--cap + len(end string) + --answer-cap; the server (started with --reasoning-config, see
          tb_server_args()) forces the end string at the budget inside the same sequence: no re-prefill.
          --end phrase = TB_PHRASE (FORCE_COMMIT minus its trailing blank line, 20 tokens ending in '</think>');
          --end think  = '</think>' only (the upstream-tested path, arm C).
The TB server must run with the patched vllm/v1/sample/thinking_budget_state.py (install_tb_patch(); the stock
0.27.1 file rescans each request's whole output every engine step and, under MTP k=2, lets the rejection sampler
replace phrase tokens: tb_patch_test_output.txt). restore_tb_patch() puts the original back for an OFF arm.

Every request asks for return_token_ids, so placement is checked on token ids, not on re-tokenized text. Records:
  --out     one summary line per arm: gen / prompt tok/s, outputs/h, preemptions, errors, garbage, forced count,
            phrase-at-budget fraction;
  --records one line per completed output (any time, not only the window): mode natural / forced / continued /
            no_end, phrase exact at the budget, phrase 4-grams outside the budget positions, parsed, garbage.
The phrase starts at output index cap - tp, tp = thinking tokens already in the prompt after '<think>' (1: the
template's newline), so cap - 1 for version 7's prompt.
  python bench_tb.py --model-dir M --tasks eval2.json --tag OFF --mode off
  python bench_tb.py --model-dir M --tasks eval2.json --tag TB  --mode tb --end phrase
"""
import argparse, asyncio, hashlib, json, os, random, re, shutil, sys, time

sys.path.insert(0, "/kaggle/working/kit")
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))  # python -I does not add the script's directory
from qwen_phase import build_text, FORCE_COMMIT, parse_grid  # noqa: E402  version 7's prompt, commit text, parser

# in-stream phrase = FORCE_COMMIT minus the trailing blank line, so it ENDS with '</think>' (20 tokens; the patched
# holder detects the end of thinking on that last token, natural or forced)
TB_PHRASE = FORCE_COMMIT.rstrip("\n")
assert TB_PHRASE.endswith("</think>")
UPSTREAM_SHA = "f73274268a72988a540e7e58ec5bdfb1515fcb689da4bf2e6b60017d8f28f99c"  # vLLM v0.27.1 file


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _holder_path(site_packages):
    return os.path.join(site_packages, "vllm", "v1", "sample", "thinking_budget_state.py")


def _clear_pyc(dst):
    d = os.path.join(os.path.dirname(dst), "__pycache__")
    if os.path.isdir(d):
        for pyc in os.listdir(d):
            if pyc.startswith("thinking_budget_state."):
                os.remove(os.path.join(d, pyc))


def install_tb_patch(site_packages, patched_src):
    """Copy the patched holder over the venv's file only if the venv has the exact v0.27.1 file (or already holds
    this patched file with the v0.27.1 original kept beside it as .orig). Returns bool; on False the venv keeps (or
    gets back) the original. Must run before the server starts: every engine process imports the module once."""
    dst = _holder_path(site_packages)
    try:
        cur = _sha(dst)
        if cur == _sha(patched_src) and os.path.exists(dst + ".orig") and _sha(dst + ".orig") == UPSTREAM_SHA:
            return True
        if cur != UPSTREAM_SHA:
            return False
        shutil.copyfile(dst, dst + ".orig")
        shutil.copyfile(patched_src, dst)
        _clear_pyc(dst)
        if _sha(dst) != _sha(patched_src):
            raise RuntimeError("patched copy differs")
        return True
    except Exception:
        restore_tb_patch(site_packages)
        return False


def restore_tb_patch(site_packages):
    """Put the v0.27.1 original back (no-op when it is already there). True if the venv file is the original."""
    dst = _holder_path(site_packages)
    try:
        if _sha(dst) != UPSTREAM_SHA and os.path.exists(dst + ".orig") and _sha(dst + ".orig") == UPSTREAM_SHA:
            shutil.copyfile(dst + ".orig", dst)
            _clear_pyc(dst)
        return _sha(dst) == UPSTREAM_SHA
    except Exception:
        return False


def end_string(end):
    return TB_PHRASE if end == "phrase" else "</think>"


def tb_server_args(end="phrase"):
    return ["--reasoning-config", json.dumps({"reasoning_start_str": "<think>", "reasoning_end_str": end_string(end)})]


class Ids:
    """token ids the checks need, from the model's own tokenizer (the server encodes reasoning_end_str with
    tokenizer.encode(s, add_special_tokens=False), vllm/config/reasoning.py)"""

    def __init__(self, tok, end):
        self.start = tok.convert_tokens_to_ids("<think>")
        self.close = tok.convert_tokens_to_ids("</think>")
        self.end = tok(end_string(end), add_special_tokens=False)["input_ids"] if end else []
        self.phrase = tok(TB_PHRASE, add_special_tokens=False)["input_ids"]
        assert self.phrase[-1] == self.close, "TB_PHRASE must tokenize to ... + '</think>'"
        self.grams = {tuple(self.phrase[i:i + 4]) for i in range(len(self.phrase) - 3)}

    def thinking_in_prompt(self, prompt_ids):
        """tokens after the prompt's last '<think>': they count against the budget (thinking_budget_state.py)"""
        last = max((i for i, t in enumerate(prompt_ids) if t == self.start), default=None)
        return 0 if last is None else len(prompt_ids) - last - 1

    def stray_grams(self, ids, lo=None, hi=None):
        """phrase 4-grams in ids that do not lie inside [lo, hi) (the forced phrase at the budget)"""
        n = 0
        for i in range(len(ids) - 3):
            if tuple(ids[i:i + 4]) in self.grams and not (lo is not None and lo <= i and i + 4 <= hi):
                n += 1
        return n


def classify_tb(ids, text, budget, tp, I):
    """record fields for one TB output (single request)"""
    p0 = budget - tp
    first = next((i for i, t in enumerate(ids) if t == I.close), None)
    if first is None:
        mode = "no_end"
    elif first < p0:
        mode = "natural"
    else:
        mode = "forced"
    exact = mode == "forced" and ids[p0:p0 + len(I.end)] == I.end and first == p0 + len(I.end) - 1
    answer = text.rsplit("</think>", 1)[-1] if "</think>" in text else ""
    return {"mode": mode, "p0": p0, "first_close": first, "exact": exact,
            "stray4": I.stray_grams(ids, p0, p0 + len(I.end)) if exact else I.stray_grams(ids),
            "parsed": parse_grid(answer) is not None if mode != "no_end" else False,
            "garbage": "!" * 32 in text or (mode == "forced" and not answer.strip())}


COUNTERS = ["vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:num_preemptions_total"]


async def metrics(s, url):
    async with s.get(url + "/metrics") as r:
        txt = await r.text()
    return {c: sum(float(m.group(1)) for m in re.finditer(r"^" + re.escape(c) + r"\{[^}]*\} ([0-9.e+]+)$", txt, re.M))
            for c in COUNTERS}


async def complete(s, url, prompt, max_tokens, budget=None):
    """-> (text, finish_reason, completion_tokens, output token ids, prompt token ids or None)"""
    body = {"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
            "top_k": 20, "skip_special_tokens": False, "return_token_ids": True}
    if budget is not None:
        body["thinking_token_budget"] = budget
    async with s.post(url + "/v1/completions", json=body) as r:
        js = await r.json()
    if "choices" not in js:
        raise RuntimeError(str(js)[:300])
    c, u = js["choices"][0], js.get("usage") or {}
    return c["text"], c.get("finish_reason"), u.get("completion_tokens", 0), c.get("token_ids") or [], \
        c.get("prompt_token_ids")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--mode", choices=["off", "tb"], required=True)
    ap.add_argument("--end", choices=["phrase", "think"], default="phrase", help="tb: the server's reasoning_end_str")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--cap", type=int, default=12288)
    ap.add_argument("--answer-cap", type=int, default=2048)
    ap.add_argument("--warmup", type=float, default=600)
    ap.add_argument("--window", type=float, default=1500)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="bench_tb.jsonl")
    ap.add_argument("--records", default="bench_tb_records.jsonl")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    I = Ids(tok, a.end if a.mode == "tb" else None)
    tasks = json.load(open(a.tasks))
    keys = [(t, i) for t in sorted(tasks) for i in range(len(tasks[t]["test"]))]
    random.Random(2026).shuffle(keys)
    nxt = iter(keys * 10)
    done, recs = [], []
    t_end = time.time() + a.warmup + a.window

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        async def worker():
            while time.time() < t_end:
                tid, idx = next(nxt)
                prompt = tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], idx)}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
                rec = {"tag": a.tag, "key": f"{tid}_{idx}", "t0": round(time.time(), 1)}
                try:
                    if a.mode == "off":
                        text, fin, n1, ids1, _ = await complete(s, a.url, prompt, a.cap)
                        rec.update(finish1=fin, n1=n1, mode="natural")
                        ids2 = []
                        if fin == "length":
                            rec["mode"] = "continued" if "</think>" in text else "forced"
                            tail = text if "</think>" in text else text + FORCE_COMMIT
                            text2, _, n2, ids2, _ = await complete(s, a.url, prompt + tail, a.answer_cap)
                            rec["n2"] = n2
                            text = tail + text2
                        answer = text.rsplit("</think>", 1)[-1] if "</think>" in text else ""
                        rec.update(stray4=I.stray_grams(ids1) + I.stray_grams(ids2),
                                   parsed=parse_grid(answer) is not None,
                                   garbage="!" * 32 in text or (rec["mode"] != "natural" and not answer.strip()))
                        if rec["mode"] == "natural" and "</think>" not in text:
                            rec["mode"] = "no_end"
                    else:
                        n_end = len(I.end)
                        text, fin, n1, ids, pids = await complete(s, a.url, prompt, a.cap + n_end + a.answer_cap,
                                                                  budget=a.cap)
                        if pids is None:
                            pids = tok(prompt)["input_ids"]
                        rec.update(finish1=fin, n1=n1, tp=I.thinking_in_prompt(pids))
                        rec.update(classify_tb(ids, text, a.cap, rec["tp"], I))
                    rec["t1"] = round(time.time(), 1)
                    recs.append(rec)
                    done.append((time.time(), "garbage" if rec["garbage"] else "output"))
                except Exception as e:
                    done.append((time.time(), "error"))
                    rec.update(error=repr(e)[:200], t1=round(time.time(), 1))
                    recs.append(rec)
                    print("[bench_tb] error", repr(e)[:200], flush=True)

        ws = [asyncio.create_task(worker()) for _ in range(a.concurrency)]
        await asyncio.sleep(a.warmup)
        m0, w0 = await metrics(s, a.url), time.time()
        while time.time() < t_end:
            await asyncio.sleep(30)
        m1, w1 = await metrics(s, a.url), time.time()
        for w in ws:
            w.cancel()
        await asyncio.gather(*ws, return_exceptions=True)

    dt = w1 - w0
    win = [d for d in done if w0 <= d[0] <= w1]
    forced = [r for r in recs if r.get("mode") == "forced"]
    rec = {"tag": a.tag, "mode": a.mode, "end": a.end if a.mode == "tb" else None, "cap": a.cap,
           "answer_cap": a.answer_cap, "concurrency": a.concurrency, "window_s": round(dt, 1),
           "gen_tok_s": round((m1[COUNTERS[0]] - m0[COUNTERS[0]]) / dt, 1),
           "prompt_tok_s": round((m1[COUNTERS[1]] - m0[COUNTERS[1]]) / dt, 1),
           "preemptions": m1[COUNTERS[2]] - m0[COUNTERS[2]],
           "outputs_per_h": round(3600 * sum(d[1] in ("output", "garbage") for d in win) / dt, 1),
           "completed": sum(1 for r in recs if "error" not in r),
           "garbage": sum(1 for r in recs if r.get("garbage")), "errors": sum(1 for r in recs if "error" in r),
           "forced": len(forced), "forced_parsed": sum(1 for r in forced if r.get("parsed")),
           "tb_phrase_at_budget_frac": (round(sum(1 for r in forced if r.get("exact")) / max(1, len(forced)), 3)
                                        if a.mode == "tb" else None),
           "stray4_records": sum(1 for r in recs if r.get("stray4")),
           "no_end": sum(1 for r in recs if r.get("mode") == "no_end")}
    print("[bench_tb]", json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    with open(a.records, "a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    import aiohttp  # noqa: E402  (here, so the kits can import the helpers above without aiohttp)
    asyncio.run(main())
