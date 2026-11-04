import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kapi
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
c = kapi.call("competitions.CompetitionService", "GetCompetition", {"competitionName": "arc-prize-2026-arc-agi-2"})
json.dump(c, open(os.path.join(out, "GetCompetition.json"), "w", encoding="utf-8"), indent=1)
keys = sorted(c.keys())
for k in keys:
    v = c[k]
    if isinstance(v, (str, int, float, bool)) or v is None:
        print(k, "=", str(v)[:200])
