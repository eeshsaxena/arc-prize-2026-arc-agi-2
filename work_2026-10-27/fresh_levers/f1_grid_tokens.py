"""F1: how much of a Qwen thinking trace is grid writing, and what a compact grid format would save.
Reads the 48 G2c traces (T 0.6) and EXP-T traces (T 1.0); tokenizes with the Qwen3.8 tokenizer (CPU)."""
import json, re, sys, collections
from tokenizers import Tokenizer
sys.path.insert(0, "../../work_2026-10-07/hybrid")
from qwen_phase import parse_row_line, build_text

tok = Tokenizer.from_file("../../work_2026-10-23/qwen38_tokenizer/tokenizer.json")
n = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
ch = json.load(open("../gold_rental/kit/ev2_ch.json"))

ROWISH = re.compile(r"^[\s\[\]\d,|:;.()\-=>A-Za-z#]*$")
def is_grid_line(ln):
    s = ln.strip()
    if not s:
        return False
    digits = sum(c.isdigit() for c in s)
    return parse_row_line(ln) is not None or (digits >= 3 and digits / len(s) >= 0.3 and ROWISH.match(s) is not None)

for f, tag in (("../gold_rental/kit/g2c_traces.jsonl", "T0.6"), ("../exp_t_kaggle/out/expt/g2c_traces_T.jsonl", "T1.0")):
    rows = [json.loads(l) for l in open(f)]
    tot = grid = 0
    fmt = collections.Counter()
    for r in rows:
        t = r["stage1_text"].split("</think>")[0]
        lines = t.split("\n")
        g = "\n".join(l for l in lines if is_grid_line(l))
        tot += n(t)
        grid += n(g)
        for l in lines:
            if parse_row_line(l):
                s = l.strip()
                fmt["json_spaced" if re.search(r"\d, \d", s) else "json_tight" if re.search(r"\d,\d", s) else
                    "space_sep" if re.search(r"\d \d", s) else "compact"] += 1
    print(f"{tag}: thinking tokens {tot:,}, in grid-like lines {grid:,} ({grid / tot:.1%}); row formats {dict(fmt)}")

# prompt tokens: JSON (ours) vs compact digit rows
ex = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
print("tokens per 10-cell row: json.dumps", n(json.dumps(ex[0])), "| tight", n("[0,1,2,3,4,5,6,7,8,9]"),
      "| compact", n("0123456789"), "| space", n("0 1 2 3 4 5 6 7 8 9"))
def compact(g):
    return "\n".join("".join(str(c) for c in r) for r in g)
keys = [json.loads(l)["key"] for l in open("../gold_rental/kit/g2c_traces.jsonl")]
pj = pc = 0
for k in keys:
    tid, i = k.rsplit("_", 1)
    t = ch[tid]
    pj += n(build_text(t, int(i)))
    pc += n(build_text(t, int(i)).replace("x", "x"))  # placeholder
    grids = [p["input"] for p in t["train"]] + [p["output"] for p in t["train"]] + [t["test"][int(i)]["input"]]
    js = sum(n("[" + ",\n".join(json.dumps(r) for r in g) + "]") for g in grids)
    cs = sum(n(compact(g)) for g in grids)
    pc += cs - js
print(f"48 G2c prompts: JSON {pj:,} tokens, compact-digit rows {pc:,} ({pc / pj:.2f}x)")
