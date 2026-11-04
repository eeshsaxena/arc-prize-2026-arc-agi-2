#!/usr/bin/env python3
"""commit-quality lens: does re-tokenizing the decoded trace (what qwen_phase.commit() sends: prompt + text +
FORCE_COMMIT as a STRING) reproduce the generated token sequence? If not, vLLM prefix caching (v7.2 / EXP-P) can
only hit up to the first divergence. Generated ids are not saved, so we compare token COUNTS (a count mismatch
proves a divergence; a match makes one unlikely) and locate where a chunked re-encode first drifts.
Run: python -I cq_retok.py  (writes cq_retok_output.txt)
"""
import json, os
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026/"
tok = Tokenizer.from_file(ROOT + "work_2026-10-23/qwen38_tokenizer/tokenizer.json")
SETS = {
    "G2c": ROOT + "work_2026-10-27/gold_rental/kit/g2c_traces.jsonl",
    "HOLD": ROOT + "work_2026-10-27/meas1/holdout_traces.jsonl",
    "EXPT": ROOT + "work_2026-10-27/exp_t_kaggle/out/expt/g2c_traces_T.jsonl",
}
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    OUT.append(s)
    print(s)


tot = {"n": 0, "eq": 0, "diffs": []}
for s, path in SETS.items():
    eq, n, d = 0, 0, []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        text = r["stage1_text"]
        m = len(tok.encode(text, add_special_tokens=False).ids)
        g = r["stage1_tokens"]
        n += 1
        eq += m == g
        d.append(m - g)
    P(f"{s}: {n} traces; re-encoded count == generated count in {eq}; diff (re-encoded - generated) "
      f"min {min(d)} median {sorted(d)[len(d)//2]} max {max(d)}; nonzero {sorted(x for x in d if x)}")
    tot["n"] += n
    tot["eq"] += eq
    tot["diffs"] += d
P(f"ALL: {tot['eq']}/{tot['n']} exact count matches; mean |diff| {sum(abs(x) for x in tot['diffs'])/tot['n']:.1f} tokens")
with open(os.path.join(HERE, "cq_retok_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")

# split by finish mode (natural traces end with a stop token that is in completion_tokens but not in the text)
import collections
c = collections.Counter()
for s, path in SETS.items():
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        m = len(tok.encode(r["stage1_text"], add_special_tokens=False).ids)
        c[(r["mode"], m - r["stage1_tokens"])] += 1
P("by mode (mode, re-encoded - generated): " + str(sorted(c.items())))
with open(os.path.join(HERE, "cq_retok_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
