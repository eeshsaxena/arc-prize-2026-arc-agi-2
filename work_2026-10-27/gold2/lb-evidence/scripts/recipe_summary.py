# Read-only: per-recipe score ranges from the curated class table + band composition of the fresh LB.
import csv, json, sys, statistics as st
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/lb-evidence/"
rows = list(csv.DictReader(open(B + "out/team_stack_class.csv", encoding="utf-8")))
lb = list(csv.DictReader(open(B + "raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv", encoding="utf-8-sig")))
out = {}
for r in rows:
    k = r["recipe_class"].split(":")[0]
    out.setdefault(k, []).append((float(r["score_1027T20"]), r["team"], r["attribution_confidence"]))
summ = {}
for k, v in sorted(out.items()):
    s = sorted(x[0] for x in v)
    summ[k] = {"n": len(s), "min": s[0], "median": st.median(s), "max": s[-1], "teams": [f"{t} {sc} ({c})" for sc, t, c in sorted(v, reverse=True)]}
    print(k, summ[k]["n"], s[0], st.median(s), s[-1], "|", "; ".join(summ[k]["teams"]))
band = [r for r in lb if 60 <= float(r["Score"]) < 75]
known = {r["rank_1027T20"]: r["recipe_class"].split(":")[0] for r in rows}
print("\n60-75 band now: %d teams" % len(band))
comp = {}
for r in band:
    c = known.get(r["Rank"], "no public ARC-2 stack evidence")
    comp[c] = comp.get(c, 0) + 1
print(comp)
summ["_band_60_75"] = {"n_teams": len(band), "composition": comp}
json.dump(summ, open(B + "out/recipe_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
