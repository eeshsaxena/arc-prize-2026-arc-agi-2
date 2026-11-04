# Read-only: keyword-filter ARC/LLM-serving assets per team from collected owner-asset JSON files.
import json, sys, re, csv
sys.stdout.reconfigure(encoding="utf-8")
R = "C:/Users/eeshs/Downloads/arc-prize-2026/"
files = [R + "work_2026-10-23/research2/top_band_forum/raw/owner_assets.json"] + sys.argv[1:]
KW = re.compile(r"flash.?next|flashnext|qwen3[.\-_]?8|qwen38|qwen3[.\-_]?6|27b|32b|a5b|merlin|vllm|sglang|pennyroyal|exl3|exllama|tabby|llama[.\-_]?cpp|gguf|trt|tensorrt|dflash|dspark|eagle|mtp|draft|nvfp4|w4a16|gptq|awq|autoround|int4|fp8|duck|taaf|nvarc|arc|ple|engram|flashinfer|wheel|cpython|thinkingcap|qwen", re.I)
lb = list(csv.DictReader(open(R + "work_2026-10-27/gold2/lb-evidence/raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv", encoding="utf-8-sig")))
u2team = {}
for r in lb[:160]:
    for u in r["TeamMemberUserNames"].split(","):
        u2team[u.strip()] = (int(r["Rank"]), r["TeamName"], float(r["Score"]))
agg = {}
for fp in files:
    d = json.load(open(fp, encoding="utf-8"))
    for u, rec in d.items():
        if u not in u2team: continue
        for kind in ("models", "datasets", "kernels"):
            for a in rec.get(kind, []):
                t = " ".join(str(a.get(k) or "") for k in ("ref", "title", "subtitle"))
                if KW.search(t):
                    date = a.get("updated") or a.get("update") or a.get("publish") or a.get("lastRun") or ""
                    if kind != "kernels" and date[:4] < "2026": continue
                    if kind == "kernels" and date[:7] < "2026-08": continue
                    extra = ""
                    if kind == "datasets": extra = " dl=%s views=%s bytes=%s" % (a.get("downloads"), a.get("views"), a.get("bytes") or a.get("size"))
                    agg.setdefault(u2team[u], {}).setdefault(u, set()).add("%s %s | %s | %s%s" % (kind[0].upper(), str(date)[:10], a.get("ref"), (a.get("title") or "")[:60], extra))
for (rank, team, score), us in sorted(agg.items()):
    print("#%d %s %.2f" % (rank, team, score))
    for u, items in us.items():
        for it in sorted(items, reverse=True)[:14]:
            print("   ", u, it)
