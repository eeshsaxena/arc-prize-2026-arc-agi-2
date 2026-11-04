# Read-only analysis of the public LB history (tonghuikang modal endpoint, comp=arc2): per-team best-score timeline.
# Each history entry = one scored submission: key = score time (UTC), [team best public score after it, minutes submission->score].
import json, sys, csv
sys.stdout.reconfigure(encoding="utf-8")
B = "C:/Users/eeshs/Downloads/arc-prize-2026/work_2026-10-27/gold2/lb-evidence/"
H = json.load(open(B + "raw/huikang_history_arc2_1027T2006.json", encoding="utf-8"))
pos, hist = H["positions"], H["history"]
lb = {r["TeamId"]: r for r in csv.DictReader(open(B + "raw/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-27T20_06_15.csv", encoding="utf-8-sig"))}
TOPN = int(sys.argv[1]) if len(sys.argv) > 1 else 140
out = {}
def best_at(entries, day):
    b = None
    for k, (sc, mn) in entries:
        if k[:10] <= day:
            v = float(sc); b = v if b is None or v > b else b
    return b
for tid, name, rank, subs, score in pos[:TOPN]:
    ents = sorted(hist.get(tid, {}).items())
    jumps = []; runmax = -1
    for k, (sc, mn) in ents:
        v = float(sc)
        if v > runmax + 1e-9:
            jumps.append((k[:16], v, mn)); runmax = v
    snap = {d: best_at(ents, d) for d in ("2026-09-30", "2026-10-07", "2026-10-12", "2026-10-16", "2026-10-20", "2026-10-23", "2026-10-25", "2026-10-27")}
    n_since = {d: sum(1 for k, _ in ents if k[:10] >= d) for d in ("2026-10-15", "2026-10-20", "2026-10-24")}
    mins_recent = [mn for k, (sc, mn) in ents if k[:10] >= "2026-10-20"]
    out[tid] = {"rank": rank, "team": name, "score": float(score), "subs": int(subs), "members": lb.get(tid, {}).get("TeamMemberUserNames", ""),
                "jumps": jumps, "best_at": snap, "n_scored_since": n_since, "mins_since_1020": mins_recent, "n_entries": len(ents)}
json.dump(out, open(B + "out/trajectories_top%d.json" % TOPN, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with open(B + "out/trajectories_top%d.txt" % TOPN, "w", encoding="utf-8") as f:
    for tid, r in out.items():
        js = " ".join("%s:%.2f(%s)" % (k[5:10], v, mn) for k, v, mn in r["jumps"] if k >= "2026-09-01")
        ba = r["best_at"]
        f.write("#%d %s [%.2f] subs=%d | 09-30 %s, 10-07 %s, 10-12 %s, 10-16 %s, 10-20 %s, 10-23 %s, 10-25 %s | jumps>=09-01: %s\n" % (
            r["rank"], r["team"], r["score"], r["subs"], ba["2026-09-30"], ba["2026-10-07"], ba["2026-10-12"], ba["2026-10-16"], ba["2026-10-20"], ba["2026-10-23"], ba["2026-10-25"], js))
print("wrote", len(out))
