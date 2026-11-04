"""Share of Qwen3.8 thinking tokens spent writing grid rows, from our G2c traces (Qwen2.5 tokenizer proxy)."""
import json, re, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
recs = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
print("fields:", list(recs[0].keys()))
key = next(k for k in recs[0] if isinstance(recs[0][k], str) and len(recs[0][k]) > 5000)
print("trace field:", key)
ROW_JSON = re.compile(r"\[\s*\d(?:\s*,\s*\d)+\s*\]")      # [0, 1, 2]
ROW_DIG = re.compile(r"(?m)^[ \t]*\d(?:[ \t]?\d){3,}[ \t]*$")  # 0120 or 0 1 2 0 lines
tot = gj = gd = 0
for r in recs:
    t = r[key]
    n = len(tok.encode(t).ids)
    j = sum(len(tok.encode(m.group(0)).ids) for m in ROW_JSON.finditer(t))
    d = sum(len(tok.encode(m.group(0)).ids) for m in ROW_DIG.finditer(t))
    tot += n; gj += j; gd += d
print(f"{len(recs)} traces, {tot} tokens; JSON-style grid rows {gj} ({100*gj/tot:.1f}%), bare digit rows {gd} ({100*gd/tot:.1f}%)")
