#!/usr/bin/env python3
"""G2: Qwen3.8-27B single-attempt accuracy on the eval2 outputs that NVARC fails.

One request per target output at the chosen reasoning effort, through /v1/completions with
the chat template applied client-side. That lets a trace which hits the thinking cap be forced
to commit: the trace is closed with </think> and a short answer budget is requested (stage 2).
A trace that finished thinking but ran out of tokens mid-answer is simply continued.

Targets are processed in a fixed shuffled order, so stopping early still leaves a random
sample. One JSON line per finished output goes to --out (the run resumes past finished keys),
and vLLM's decode counters are logged every 60 s to --metrics-out for sustained tok/s.
"""
import argparse, asyncio, json, random, re, time
import aiohttp
from transformers import AutoTokenizer

PROMPT_HEAD = (
    "You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or "
    "transformation in the training examples that maps the input to the output, then apply that pattern "
    "to the test input to give a final output.\n\n"
    "Respond in the format of the training output examples\n\n"
)
FORCE_COMMIT = "\n\nI am out of thinking time, so I will commit to my best answer now.\n</think>\n\n"


def jgrid(g):
    return "[" + ",\n".join(json.dumps(r) for r in g) + "]"


def build_text(task, test_idx):
    parts = [PROMPT_HEAD, "--Training Examples--"]
    for i, p in enumerate(task["train"]):
        parts.append(f"--Example {i}-- \n\n INPUT: \n\n{jgrid(p['input'])}\n\nOUTPUT: \n\n{jgrid(p['output'])}\n")
    parts += ["--End of Training Examples--\n", "--Test Input--", jgrid(task["test"][test_idx]["input"]),
              "--End of Test Input--\n", "Your response:"]
    return "\n".join(parts)


GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def parse_grid(text):
    """Last rectangular 2-D int grid in the answer: JSON first, then trailing rows of digits."""
    best = None
    for m in GRID_RE.finditer(text):
        try:
            g = json.loads(m.group(0))
        except Exception:
            continue
        if isinstance(g, list) and g and all(isinstance(r, list) and r for r in g) \
                and all(isinstance(c, int) and 0 <= c <= 9 for r in g for c in r) \
                and len({len(r) for r in g}) == 1 and len(g) <= 30 and len(g[0]) <= 30:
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
    if rows and len({len(r) for r in rows}) == 1:
        return rows
    return None


async def completion(session, args, prompt, max_tokens):
    body = {"model": args.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": args.temperature,
            "top_p": 0.95, "top_k": 20, "skip_special_tokens": False}
    async with session.post(args.url + "/v1/completions", json=body) as r:
        js = await r.json()
    if "choices" not in js:
        raise RuntimeError(str(js)[:300])
    ch = js["choices"][0]
    return ch["text"], ch.get("finish_reason"), js.get("usage", {}).get("completion_tokens", 0)


async def solve(session, args, tok, key, task, sol):
    tid, idx = key.rsplit("_", 1)
    idx = int(idx)
    prompt = tok.apply_chat_template([{"role": "user", "content": build_text(task, idx)}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True, reasoning_effort=args.effort)
    n_prompt = len(tok(prompt)["input_ids"])
    cap = max(1024, min(args.think_cap, args.max_model_len - n_prompt - args.answer_cap - 64))
    t0 = time.time()
    rec = {"key": key, "prompt_tokens": n_prompt, "think_cap": cap, "effort": args.effort}
    try:
        text, fin, n1 = await completion(session, args, prompt, cap)
        rec.update(stage1_tokens=n1, stage1_finish=fin, closed_think="</think>" in text)
        n2, mode = 0, "natural"
        if fin == "length":
            if "</think>" in text:          # thinking ended, answer cut: continue the answer
                text2, fin2, n2 = await completion(session, args, prompt + text, args.answer_cap)
                text, mode = text + text2, "continued"
            else:                           # still thinking at the cap: force a commit
                text2, fin2, n2 = await completion(session, args, prompt + text + FORCE_COMMIT, args.answer_cap)
                text, mode = text + FORCE_COMMIT + text2, "forced"
        answer = text.rsplit("</think>", 1)[-1]
        pred = parse_grid(answer)
        rec.update(stage2_tokens=n2, mode=mode, parsed=pred is not None, correct=pred == sol,
                   answer_tail=answer[-300:])
    except Exception as e:
        rec.update(error=repr(e)[:300], correct=False)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


async def metrics_loop(session, args, stop):
    while not stop.is_set():
        try:
            async with session.get(args.url + "/metrics") as r:
                txt = await r.text()
            row = {"t": round(time.time(), 1)}
            for line in txt.splitlines():
                for name in ("vllm:generation_tokens_total", "vllm:num_requests_running",
                             "vllm:kv_cache_usage_perc", "vllm:spec_decode_num_accepted_tokens_total",
                             "vllm:spec_decode_num_draft_tokens_total"):
                    if line.startswith(name + "{") or line.startswith(name + " "):
                        row[name.split(":")[1]] = row.get(name.split(":")[1], 0.0) + float(line.split()[-1])
            with open(args.metrics_out, "a") as f:
                f.write(json.dumps(row) + "\n")
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), 60)
        except asyncio.TimeoutError:
            pass


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen38")
    ap.add_argument("--model-dir", default="/workspace/models/Qwen3.8-27B-FP8")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--targets", required=True, help="JSON list of taskid_testidx keys")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--think-cap", type=int, default=45056)
    ap.add_argument("--answer-cap", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--admit-minutes", type=float, default=1e9, help="stop admitting new targets after this")
    ap.add_argument("--max-outputs", type=int, default=10 ** 9)
    ap.add_argument("--out", default="/workspace/bench/g2.jsonl")
    ap.add_argument("--metrics-out", default="/workspace/bench/g2_metrics.jsonl")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    tasks, sols = json.load(open(args.tasks)), json.load(open(args.solutions))
    keys = json.load(open(args.targets))

    def valid(k):  # the NVARC dumps came from an older eval2 copy; a few test indices no longer exist
        tid, idx = k.rsplit("_", 1)
        return tid in tasks and tid in sols and int(idx) < min(len(tasks[tid]["test"]), len(sols[tid]))
    dropped = [k for k in keys if not valid(k)]
    keys = [k for k in keys if valid(k)]
    if dropped:
        print(f"[g2] dropped {len(dropped)} keys missing from this eval2 copy: {dropped}", flush=True)
    random.Random(0).shuffle(keys)
    done = set()
    try:
        done = {json.loads(l)["key"] for l in open(args.out)}
    except FileNotFoundError:
        pass
    todo = [k for k in keys if k not in done][:max(0, args.max_outputs - len(done))]
    print(f"[g2] {len(keys)} targets, {len(done)} done, {len(todo)} to run, C={args.concurrency}, "
          f"effort={args.effort}, cap={args.think_cap}", flush=True)
    t_start = time.time()
    timeout = aiohttp.ClientTimeout(total=None, sock_read=4 * 3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=args.concurrency + 8)) as s:
        stop = asyncio.Event()
        mtask = asyncio.create_task(metrics_loop(s, args, stop))
        queue = list(todo)
        n_ok = [0, 0]

        async def worker():
            while queue and time.time() - t_start < args.admit_minutes * 60:
                key = queue.pop(0)
                tid, idx = key.rsplit("_", 1)
                rec = await solve(s, args, tok, key, tasks[tid], sols[tid][int(idx)])
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                n_ok[0] += 1
                n_ok[1] += int(bool(rec.get("correct")))
                print(f"[g2] {time.strftime('%H:%M:%S')} {n_ok[1]}/{n_ok[0]} {key} {rec.get('mode')} "
                      f"{rec.get('stage1_tokens')}+{rec.get('stage2_tokens')} ok={rec.get('correct')} "
                      f"{rec.get('error', '')}", flush=True)

        await asyncio.gather(*[worker() for _ in range(args.concurrency)])
        stop.set()
        await mtask
    print("G2_DONE", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
