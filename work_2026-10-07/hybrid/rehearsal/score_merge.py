#!/usr/bin/env python3
"""Score NVARC-only vs merged (NVARC + Qwen) eval2 submissions against the solutions."""
import json, sys
sol = json.load(open(sys.argv[1])); a = json.load(open(sys.argv[2])); b = json.load(open(sys.argv[3]))
def score(s):
    n = ok = 0
    for t, outs in sol.items():
        for i, g in enumerate(outs):
            n += 1
            e = s[t][i]
            ok += (e["attempt_1"] == g or e["attempt_2"] == g)
    return ok, n
(oa, n), (ob, _) = score(a), score(b)
lost = [f"{t}_{i}" for t, outs in sol.items() for i, g in enumerate(outs)
        if (a[t][i]["attempt_1"] == g or a[t][i]["attempt_2"] == g) and not (b[t][i]["attempt_1"] == g or b[t][i]["attempt_2"] == g)]
print(f"NVARC only: {oa}/{n}   NVARC+Qwen: {ob}/{n}   (+{ob - oa}); outputs lost by the merge: {lost}")
