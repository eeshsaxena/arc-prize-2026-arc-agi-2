#!/usr/bin/env python3
"""G2c: where should Qwen's thinking cap be? Runs NVARC-failed eval2 outputs with a high cap, saving every
reasoning trace, then REPLAYS each trace truncated at lower caps with a forced commit (prefill + a short
answer, cheap). A request capped at c is distributed exactly like the first c tokens of an uncapped one, so
the replays give solves and tokens at every cap from one run.

  run:    python g2c.py run --targets keys.json --max-outputs 48 --think-cap 61440 --traces traces.jsonl
  replay: python g2c.py replay --traces traces.jsonl --caps 24576,32768,40960,49152,55296 --out replay.jsonl
"""
import argparse, asyncio, json, random, sys, time
import aiohttp
from transformers import AutoTokenizer

sys.path.insert(0, "/workspace/meas1")
from qwen_phase import build_text, parse_grid, FORCE_COMMIT  # same prompt and parser as the hybrid


async def completion(s, url, prompt, max_tokens):
    body = {"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
            "top_k": 20, "skip_special_tokens": False}
    async with s.post(url + "/v1/completions", json=body) as r:
        js = await r.json()
    if "choices" not in js:
        raise RuntimeError(str(js)[:300])
    return js["choices"][0]["text"], js["choices"][0].get("finish_reason"), js.get("usage", {}).get("completion_tokens", 0)


async def pool(n, jobs):
    sem = asyncio.Semaphore(n)

    async def one(j):
        async with sem:
            return await j()
    return await asyncio.gather(*[one(j) for j in jobs])


async def run(a, tok, tasks, sols):
    keys = json.load(open(a.targets))
    done = set()
    try:
        done = {json.loads(l)["key"] for l in open(a.traces)}
    except FileNotFoundError:
        pass
    keys = [k for k in keys if k not in done][:a.max_outputs]
    print(f"[g2c] run {len(keys)} outputs, cap {a.think_cap}", flush=True)
    t_start = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=4 * 3600),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        async def job(k):
            if time.time() - t_start > a.admit_minutes * 60:
                return
            tid, idx = k.rsplit("_", 1)
            prompt = tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], int(idx))}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
            n_p = len(tok(prompt)["input_ids"])
            cap = min(a.think_cap, a.max_model_len - n_p - a.answer_cap - 64)
            rec = {"key": k, "prompt_tokens": n_p, "cap": cap}
            t0 = time.time()
            try:
                text, fin, n1 = await completion(s, a.url, prompt, cap)
                rec.update(stage1_tokens=n1, finish=fin, closed="</think>" in text)
                full = text
                if fin == "length":
                    tail = text if "</think>" in text else text + FORCE_COMMIT
                    t2, _, n2 = await completion(s, a.url, prompt + tail, a.answer_cap)
                    full = tail + t2
                    rec.update(stage2_tokens=n2, mode="continued" if "</think>" in text else "forced")
                else:
                    rec["mode"] = "natural"
                g = parse_grid(full.rsplit("</think>", 1)[-1])
                rec.update(correct=g == sols[tid][int(idx)], parsed=g is not None, stage1_text=text)
            except Exception as e:
                rec.update(error=repr(e)[:300], correct=False)
            rec["seconds"] = round(time.time() - t0, 1)
            with open(a.traces, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[g2c] {time.strftime('%H:%M:%S')} {k} {rec.get('mode')} {rec.get('stage1_tokens')} ok={rec.get('correct')}", flush=True)
        await pool(a.concurrency, [lambda k=k: job(k) for k in keys])


async def replay(a, tok, tasks, sols):
    caps = [int(c) for c in a.caps.split(",")]
    T = [json.loads(l) for l in open(a.traces)]
    T = [t for t in T if "stage1_text" in t]
    jobs = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        for t in T:
            tid, idx = t["key"].rsplit("_", 1)
            ids = tok(t["stage1_text"], add_special_tokens=False)["input_ids"]
            for c in caps:
                if t["mode"] == "natural" and t["stage1_tokens"] <= c:
                    with open(a.out, "a") as f:  # finished inside this cap: same result as the real run
                        f.write(json.dumps({"key": t["key"], "cap": c, "correct": t["correct"], "tokens": t["stage1_tokens"],
                                            "kind": "natural"}) + "\n")
                    continue
                if len(ids) <= c:
                    continue

                async def job(t=t, c=c, ids=ids, tid=tid, idx=idx):
                    prompt = tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], int(idx))}],
                                                     tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                                     reasoning_effort="xhigh")
                    part = tok.decode(ids[:c])
                    tail = part if "</think>" in part else part + FORCE_COMMIT
                    try:
                        text, _, n2 = await completion(s, a.url, prompt + tail, a.answer_cap)
                        g = parse_grid((tail + text).rsplit("</think>", 1)[-1])
                        r = {"key": t["key"], "cap": c, "correct": g == sols[tid][int(idx)], "parsed": g is not None,
                             "tokens": c + n2, "kind": "replay"}
                    except Exception as e:
                        r = {"key": t["key"], "cap": c, "correct": False, "error": repr(e)[:200], "tokens": c, "kind": "replay"}
                    with open(a.out, "a") as f:
                        f.write(json.dumps(r) + "\n")
                jobs.append(job)
        print(f"[g2c] replay {len(jobs)} truncated traces over caps {caps}", flush=True)
        await pool(a.concurrency, jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "replay"])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model-dir", default="/workspace/models/Qwen3.8-27B-FP8")
    ap.add_argument("--tasks", default="/workspace/kit/arc-agi_evaluation2_challenges.json")
    ap.add_argument("--solutions", default="/workspace/kit/arc-agi_evaluation2_solutions.json")
    ap.add_argument("--targets", default="/workspace/kit/g2c_targets.json")
    ap.add_argument("--traces", default="/workspace/bench/g2c_traces.jsonl")
    ap.add_argument("--out", default="/workspace/bench/g2c_replay.jsonl")
    ap.add_argument("--caps", default="24576,32768,40960,49152,55296")
    ap.add_argument("--max-outputs", type=int, default=48)
    ap.add_argument("--think-cap", type=int, default=61440)
    ap.add_argument("--answer-cap", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=81920)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--admit-minutes", type=float, default=75)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    tasks, sols = json.load(open(a.tasks)), json.load(open(a.solutions))
    asyncio.run(run(a, tok, tasks, sols) if a.mode == "run" else replay(a, tok, tasks, sols))
    print("G2C_" + a.mode.upper() + "_DONE", flush=True)


if __name__ == "__main__":
    main()
