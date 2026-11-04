#!/usr/bin/env python3
"""X1-T G2c runner (X1T_PREREG.md): meas1/g2c.py's `run` mode with the sampling temperature as a flag.

Everything else is the 15/48 G2c baseline's (work_2026-10-07/qwen_box/g2c.py + run_g2c.sh, 10-07):
  - the same 48 keys in the same order (g2c_targets.json = qwen_box/g2c_targets.json);
  - the same task copy (kaggle/combined eval2, see the pairing note in g2c_baseline_per_output.json);
  - the same prompt and parser: this kit's frozen qwen_phase.py, the copy MEAS-1 and EXP-T ran;
  - think cap 61,440, answer cap 4,096, max-model-len 81,920, forced commit on length, concurrency 24,
    top_p 0.95, top_k 20, non-streaming /v1/completions.
--temperature defaults to the baseline's 0.6 and applies to both stages, as v7's single request body would.

Additions (none of them changes a request's token distribution):
  - --control-temperature / --control-traces: a second arm of the same keys, queued AFTER the first in the same pool
    (design AB: one server session; T 1.0 is admitted first, so a deadline can only cut the control);
  - --seed-base N >= 0: per-request seed (N + crc32(key)) % 2^31 (stage 2: +1), the same in both arms. If the server
    rejects a seeded probe, the run logs SEED_OFF and goes on unseeded, both arms alike;
  - a prompt check before any long request: each key's prompt token count must equal the baseline's
    (PROMPT_MISMATCH, exit 4);
  - one retry of a request that raised, marked `retried`. Records also keep temperature, seed, arm and stage2_text;
  - --admit-until EPOCH: no new request after this time (run_x1t.sh derives it from the self-guard's deadline).
Replay mode is not part of X1-T and is left out.

  python g2c_x1t.py run --temperature 1.0 --traces /workspace/x1t/x1t_T100.jsonl --seed-base 20261028 \
      [--control-temperature 0.6 --control-traces /workspace/x1t/x1t_T060.jsonl]
"""
import argparse, asyncio, json, os, sys, time, zlib
import aiohttp
from transformers import AutoTokenizer

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)  # -I drops the script dir; the frozen qwen_phase.py sits next to this file
from qwen_phase import build_text, parse_grid, FORCE_COMMIT  # noqa: E402  same prompt and parser as the baseline

BASE_TEMPERATURE, TOP_P, TOP_K = 0.6, 0.95, 20


async def completion(s, url, prompt, max_tokens, temperature, seed=None):
    body = {"model": "qwen38", "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature, "top_p": TOP_P,
            "top_k": TOP_K, "skip_special_tokens": False}
    if seed is not None:
        body["seed"] = seed
    async with s.post(url + "/v1/completions", json=body) as r:
        js = await r.json()
    if "choices" not in js:
        raise RuntimeError(str(js)[:300])
    return js["choices"][0]["text"], js["choices"][0].get("finish_reason"), js.get("usage", {}).get("completion_tokens", 0)


async def pool(n, jobs):
    sem = asyncio.Semaphore(n)  # FIFO: jobs are admitted in list order

    async def one(j):
        async with sem:
            return await j()
    return await asyncio.gather(*[one(j) for j in jobs])


def key_seed(base, k, stage):
    return None if base < 0 else (base + zlib.crc32(k.encode()) + stage - 1) % 2 ** 31


def done_keys(path):
    """keys with a finished record (an errored record is redone on resume; the scorer keeps the last record)"""
    out = set()
    try:
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    out.add(r["key"])
    except FileNotFoundError:
        pass
    return out


async def run(a, tok, tasks, sols):
    keys = json.load(open(a.targets))[:a.max_outputs]
    prompts = {}
    for k in keys:
        tid, idx = k.rsplit("_", 1)
        prompts[k] = tok.apply_chat_template([{"role": "user", "content": build_text(tasks[tid], int(idx))}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                             reasoning_effort="xhigh")
    n_tok = {k: len(tok(p)["input_ids"]) for k, p in prompts.items()}
    if a.baseline and not a.no_prompt_check:
        base = json.load(open(a.baseline))["outputs"]
        bad = [(k, n_tok[k], base.get(k, {}).get("prompt")) for k in keys if n_tok[k] != base.get(k, {}).get("prompt")]
        if bad or set(keys) != set(base):
            print(f"PROMPT_MISMATCH {len(bad)} keys {bad[:4]}; key sets equal {set(keys) == set(base)}", flush=True)
            sys.exit(4)
        print(f"[x1t] PROMPT_CHECK ok: {len(keys)} prompts = the baseline's token counts "
              f"({sum(n_tok.values())} tokens)", flush=True)
    arms = [("T", a.temperature, a.traces)]
    if a.control_temperature is not None:
        assert a.control_traces and os.path.abspath(a.control_traces) != os.path.abspath(a.traces)
        arms.append(("C", a.control_temperature, a.control_traces))
    plan = []
    for arm, temp, path in arms:
        todo = [k for k in keys if k not in done_keys(path)]
        print(f"[x1t] arm {arm}: T {temp} top_p {TOP_P} top_k {TOP_K} -> {path}: {len(todo)}/{len(keys)} to run", flush=True)
        plan += [(arm, temp, path, k) for k in todo]
    t_start = time.time()
    t_admit = t_start + a.admit_minutes * 60
    if a.admit_until > 0:
        t_admit = min(t_admit, a.admit_until)
    print(f"[x1t] {len(plan)} requests, cap {a.think_cap}, answer {a.answer_cap}, concurrency {a.concurrency}, "
          f"admit until {time.strftime('%H:%M:%S', time.gmtime(t_admit))} UTC", flush=True)
    stats = {arm: {"n": 0, "ok": 0, "err": 0, "skip": 0} for arm, _, _ in arms}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=4 * 3600),
                                     connector=aiohttp.TCPConnector(limit=a.concurrency + 8)) as s:
        seed_base = a.seed_base
        if seed_base >= 0:  # one tiny seeded request: a server that rejects seeds runs both arms unseeded
            try:
                await completion(s, a.url, "Hello", 4, a.temperature, seed=key_seed(seed_base, "probe", 1))
                print(f"[x1t] SEED_ON base {seed_base}", flush=True)
            except Exception as e:
                seed_base = -1
                print(f"[x1t] SEED_OFF: the seeded probe failed ({repr(e)[:200]}); both arms run unseeded", flush=True)

        async def job(arm, temp, path, k):
            if time.time() > t_admit:
                stats[arm]["skip"] += 1
                return
            tid, idx = k.rsplit("_", 1)
            prompt, n_p = prompts[k], n_tok[k]
            cap = min(a.think_cap, a.max_model_len - n_p - a.answer_cap - 64)
            s1, s2 = key_seed(seed_base, k, 1), key_seed(seed_base, k, 2)
            t0 = time.time()
            for attempt in (0, 1):
                rec = {"key": k, "arm": arm, "temperature": temp, "top_p": TOP_P, "top_k": TOP_K, "seed": s1,
                       "prompt_tokens": n_p, "cap": cap}
                if attempt:
                    rec["retried"] = 1
                try:
                    text, fin, n1 = await completion(s, a.url, prompt, cap, temp, s1)
                    rec.update(stage1_tokens=n1, finish=fin, closed="</think>" in text)
                    full = text
                    if fin == "length":
                        tail = text if "</think>" in text else text + FORCE_COMMIT
                        t2, _, n2 = await completion(s, a.url, prompt + tail, a.answer_cap, temp, s2)
                        full = tail + t2
                        rec.update(stage2_tokens=n2, mode="continued" if "</think>" in text else "forced", stage2_text=t2)
                    else:
                        rec["mode"] = "natural"
                    g = parse_grid(full.rsplit("</think>", 1)[-1])
                    rec.update(correct=g == sols[tid][int(idx)], parsed=g is not None, stage1_text=text)
                    break
                except Exception as e:
                    rec.update(error=repr(e)[:300], correct=False)
                    print(f"[x1t] {k} arm {arm} attempt {attempt} raised {repr(e)[:160]}", flush=True)
            rec["seconds"] = round(time.time() - t0, 1)
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            st = stats[arm]
            st["n"] += 1
            st["ok"] += int(bool(rec.get("correct")))
            st["err"] += int("error" in rec)
            print(f"[x1t] {time.strftime('%H:%M:%S')} {arm} {k} {rec.get('mode')} {rec.get('stage1_tokens')} "
                  f"ok={rec.get('correct')} ({st['n']} done, {st['ok']} correct)", flush=True)
        await pool(a.concurrency, [lambda x=x: job(*x) for x in plan])
    for arm, temp, path in arms:
        st = stats[arm]
        print(f"[x1t] arm {arm} T {temp}: {st['n']} written, {st['ok']} correct, {st['err']} errors, "
              f"{st['skip']} not admitted (deadline)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run"])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model-dir", default="/workspace/models/Qwen3.8-27B-FP8")
    ap.add_argument("--tasks", default=os.path.join(KIT, "arc-agi_evaluation2_challenges.json"))
    ap.add_argument("--solutions", default=os.path.join(KIT, "arc-agi_evaluation2_solutions.json"))
    ap.add_argument("--targets", default=os.path.join(KIT, "g2c_targets.json"))
    ap.add_argument("--baseline", default=os.path.join(KIT, "g2c_baseline_per_output.json"),
                    help="per-output baseline json, for the prompt check ('' = no check)")
    ap.add_argument("--no-prompt-check", action="store_true")
    ap.add_argument("--traces", default="/workspace/x1t/x1t_T100.jsonl")
    ap.add_argument("--temperature", type=float, default=BASE_TEMPERATURE)
    ap.add_argument("--control-temperature", type=float, default=None)
    ap.add_argument("--control-traces", default="")
    ap.add_argument("--seed-base", type=int, default=-1, help="-1 = unseeded, as the baseline")
    ap.add_argument("--max-outputs", type=int, default=48)
    ap.add_argument("--think-cap", type=int, default=61440)
    ap.add_argument("--answer-cap", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=81920)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--admit-minutes", type=float, default=75)
    ap.add_argument("--admit-until", type=float, default=0.0, help="epoch; the earlier of this and --admit-minutes")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    tasks, sols = json.load(open(a.tasks)), json.load(open(a.solutions))
    asyncio.run(run(a, tok, tasks, sols))
    print("G2C_X1T_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
