"""engine-layout EL8: does re-tokenizing the decoded stage-1 text reproduce the generated token count? (Prefix caching
for the forced commit only hits up to the first token where re-tokenization differs from what the model generated.)
Compares stage1_tokens (server usage) with len(tokenize(stage1_text)) on the 56 MEAS-1 holdout and 48 G2c traces, by
trace length. Equal counts are necessary (not sufficient) for an identical id sequence. Read-only inputs."""
import json, statistics as st
from tokenizers import Tokenizer
B = "C:/Users/eeshs/Downloads/arc-prize-2026/"
tok = Tokenizer.from_file(B + "work_2026-10-23/qwen38_tokenizer/tokenizer.json")
for name, p in (("holdout", "work_2026-10-27/meas1/holdout_traces.jsonl"), ("g2c", "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl")):
    rows = [json.loads(l) for l in open(B + p)]
    d = []
    for r in rows:
        t = r.get("stage1_text") or ""
        if not t:
            continue
        n = len(tok.encode(t, add_special_tokens=False).ids)
        d.append((r["stage1_tokens"], n, r["mode"], t[:40].replace("\n", " "), "</think>" in t))
    diffs = [b - a for a, b, *_ in d]
    print(f"{name}: {len(d)} traces with text; re-tokenized minus generated: median {st.median(diffs)}, "
          f"exact {sum(1 for x in diffs if x == 0)}, |diff|<=2 {sum(1 for x in diffs if abs(x) <= 2)}, "
          f"min {min(diffs)}, max {max(diffs)}")
    for lo, hi in ((0, 30000), (30000, 60000), (60000, 99999)):
        sub = [x for (a, b, *_), x in zip(d, diffs) if lo <= a < hi]
        if sub:
            print(f"   stage1 {lo // 1000}-{hi // 1000}K: n {len(sub)}, mean diff {st.mean(sub):+.1f}, exact {sum(1 for x in sub if x == 0)}")
    print("   first rows (gen, retok, mode, has </think>):", [(a, b, m, th) for a, b, m, _, th in d[:6]])
