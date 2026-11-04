"""Offline check of the v5 stage-2 fix with the real Qwen3.8 tokenizer (no GPU, no server).
1) v4 formula: does stage 2 overflow max_model_len (vLLM: prompt + max_tokens <= max_model_len)?
2) v5 formula: does every eval2 output fit, with the full answer budget?
3) real commit() code path through a fake server that rejects over-length requests.
4) re-tokenization drift of real traces (G2c)."""
import asyncio, importlib.util, json, sys, types
from transformers import AutoTokenizer
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
tok = AutoTokenizer.from_pretrained(ROOT + "/work_2026-10-23/qwen38_tokenizer")
spec = importlib.util.spec_from_file_location("qp", ROOT + "/work_2026-10-07/hybrid/qwen_phase.py")
qp = importlib.util.module_from_spec(spec); spec.loader.exec_module(qp)
tasks = json.load(open(ROOT + "/kaggle/combined/arc-agi_evaluation2_challenges.json"))
keys = [f"{t}_{i}" for t in tasks for i in range(len(tasks[t]["test"]))]
ANS, FC = 6144, len(tok(qp.FORCE_COMMIT, add_special_tokens=False)["input_ids"])

def templ(k):
    t, i = k.rsplit("_", 1)
    return tok.apply_chat_template([{"role": "user", "content": qp.build_text(tasks[t], int(i))}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
def filler(n):
    ids = tok(" ok" * (n + 64), add_special_tokens=False)["input_ids"][:n]
    return tok.decode(ids)

# 1) v4 as built (route count without template, max_len 65536, cap 61440)
over, gaps = 0, []
for k in keys:
    t, i = k.rsplit("_", 1)
    n_route = len(tok(qp.build_text(tasks[t], int(i)))["input_ids"])
    p = templ(k); n_t = len(tok(p)["input_ids"])
    cap = max(512, min(61440, 65536 - n_route - ANS - 64))
    n2 = len(tok(p + filler(cap) + qp.FORCE_COMMIT)["input_ids"])
    gaps.append(n_t - n_route)
    over += (n2 + ANS > 65536)
print(f"[1] v4 as built: {over}/{len(keys)} forced commits would exceed 65536 (template adds {min(gaps)}-{max(gaps)} tokens; FORCE_COMMIT = {FC} tokens)")

# 2) v5 formula at max_len 81920
args = types.SimpleNamespace(max_model_len=81920, answer_cap=ANS, think_cap=61440, effort="xhigh", url="", seq_rate_prior=15.0)
run = qp.Runner(args, tok, tasks, {}, None)
worst_room, bound61 = 10 ** 9, 0
for k in keys:
    p = run.prompt(k)
    cap = max(512, min(61440, run.length_cap(p)))
    bound61 += cap == 61440
    n2 = len(tok(p + filler(cap) + qp.FORCE_COMMIT)["input_ids"])
    worst_room = min(worst_room, 81920 - n2 - 16)
print(f"[2] v5: {bound61}/{len(keys)} outputs get the full 61440 cap; worst stage-2 room = {worst_room} tokens (need >= {ANS})")

# 3) the real commit() through a fake server that enforces vLLM's length check
class FakeResp:
    def __init__(self, status, body): self.status, self._b = status, body
    async def text(self): return self._b
    @property
    def content(self):
        async def gen():
            yield b'data: {"choices":[{"text":"[[1]]","finish_reason":"stop"}],"usage":{"completion_tokens":5}}'
            yield b"data: [DONE]"
        return gen()
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
class FakeSession:
    def __init__(self): self.calls = []
    def post(self, url, json):
        n = len(tok(json["prompt"])["input_ids"]); ok = n + json["max_tokens"] <= args.max_model_len
        self.calls.append((n, json["max_tokens"], ok))
        return FakeResp(200 if ok else 400, "" if ok else "This model's maximum context length is exceeded")
async def drive():
    s = FakeSession(); run.s = s
    res = []
    long_key = max(keys, key=lambda k: len(tok(run.prompt(k))["input_ids"]))
    for k in (keys[0], long_key):
        p = run.prompt(k); cap = max(512, min(61440, run.length_cap(p)))
        for extra in (0, 3000):  # extra = a trace LONGER than the cap (worst case, triggers the trim path)
            st = {"text": filler(cap + extra), "tokens": cap + extra}
            text, n2 = await run.commit(p, st, ANS)
            res.append((k, extra, s.calls[-1], n2))
    # an over-length request must now raise instead of returning an empty answer
    try:
        await run.stream("x " * 90000, 10, {"text": "", "tokens": 0}); raised = False
    except RuntimeError as e:
        raised = "HTTP 400" in str(e)
    return res, raised
res, raised = asyncio.run(drive())
for k, extra, (n, mt, ok), n2 in res:
    print(f"[3] commit({k}, trace = cap+{extra}): stage-2 prompt {n} + max_tokens {mt} -> accepted={ok}, answer tokens {n2}")
print(f"[3] over-length request raises HTTP 400 instead of returning '': {raised}")

# 4) re-tokenization drift on real traces
T = [json.loads(l) for l in open(ROOT + "/work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl")]
d = [len(tok(t["stage1_text"], add_special_tokens=False)["input_ids"]) - t["stage1_tokens"] for t in T if "stage1_text" in t]
print(f"[4] re-tokenized trace minus generated tokens over {len(d)} G2c traces: min {min(d)}, max {max(d)}, mean {sum(d)/len(d):.1f}")
