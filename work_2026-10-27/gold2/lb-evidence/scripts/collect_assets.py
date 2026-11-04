# Read-only: list public Kaggle Models, Datasets and Kernels (metadata only) for all members of the top-N LB teams.
# Sequential + throttled (Kaggle API returns 429 under parallel load). Writes the JSON incrementally.
# Usage: python scripts/collect_assets.py <lb.csv> <topN> <out.json>
import csv, json, sys, time, os
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding="utf-8")
api = KaggleApi(); api.authenticate()
lb, topn, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows = list(csv.DictReader(open(lb, encoding="utf-8-sig")))[:topn]
res = json.load(open(outp, encoding="utf-8")) if os.path.exists(outp) else {}
def s(x): return None if x is None else str(x)
def call(fn):
    for i in range(8):
        try:
            time.sleep(1.3)
            return fn(), None
        except Exception as e:
            msg = str(e)
            if "429" in msg:
                time.sleep(30 + 15 * i); continue
            return None, msg[:150]
    return None, "429 retries exhausted"
for r in rows:
    for u in [x.strip() for x in r["TeamMemberUserNames"].split(",") if x.strip()]:
        if u.startswith("del=") or (u in res and not any(k.endswith("_err") for k in res[u])): continue
        rec = {"rank": int(r["Rank"]), "team": r["TeamName"], "score": float(r["Score"]), "models": [], "datasets": [], "kernels": []}
        ms, err = call(lambda: api.model_list(owner=u, page_size=50) or [])
        if err: rec["models_err"] = err
        else: rec["models"] = [{"ref": m.ref, "title": m.title, "subtitle": m.subtitle, "publish": s(m.publish_time), "update": s(m.update_time)} for m in ms if m]
        out = []
        for page in (1, 2):
            ds, err = call(lambda: api.dataset_list(user=u, sort_by="updated", page=page) or [])
            if err: rec["datasets_err"] = err; break
            out += [{"ref": d.ref, "title": d.title, "subtitle": d.subtitle, "bytes": d.total_bytes, "updated": s(d.last_updated),
                     "downloads": d.download_count, "views": d.view_count, "kernels": d.kernel_count, "id": d.id} for d in ds if d]
            if len(ds) < 20: break
        rec["datasets"] = out
        ks, err = call(lambda: api.kernels_list(user=u, page_size=100, sort_by="dateRun") or [])
        if err: rec["kernels_err"] = err
        else: rec["kernels"] = [{"ref": k.ref, "title": k.title, "lastRun": s(getattr(k, "last_run_time", None))} for k in ks if k]
        res[u] = rec
        json.dump(res, open(outp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(r["Rank"], u, len(rec["models"]), len(rec["datasets"]), len(rec["kernels"]), [k for k in rec if k.endswith("_err")], flush=True)
print("DONE", len(res))
