# Read-only: public Kaggle Models + Datasets (+ Kernels for 'full' targets) metadata for a target user list.
# Sequential, throttled, 429 backoff, incremental JSON. Usage: python scripts/collect_targets.py raw/targets.txt raw/assets_targets_1027.json
import json, sys, time, os
from kaggle.api.kaggle_api_extended import KaggleApi
sys.stdout.reconfigure(encoding="utf-8")
api = KaggleApi(); api.authenticate()
tp, outp = sys.argv[1], sys.argv[2]
res = json.load(open(outp, encoding="utf-8")) if os.path.exists(outp) else {}
def s(x): return None if x is None else str(x)
def call(fn):
    for i in range(10):
        try:
            time.sleep(2.0)
            return fn(), None
        except Exception as e:
            if "429" in str(e):
                time.sleep(20 + 10 * i); continue
            return None, str(e)[:150]
    return None, "429 retries exhausted"
for line in open(tp):
    rank, u, mode = line.split()
    if u in res: continue
    rec = {"rank": int(rank), "mode": mode}
    ms, err = call(lambda: api.model_list(owner=u, page_size=50) or [])
    rec["models"] = [] if err else [{"ref": m.ref, "title": m.title, "subtitle": m.subtitle, "publish": s(m.publish_time), "update": s(m.update_time)} for m in ms if m]
    if err: rec["models_err"] = err
    ds, err = call(lambda: api.dataset_list(user=u, sort_by="updated", page=1) or [])
    rec["datasets"] = [] if err else [{"ref": d.ref, "title": d.title, "bytes": d.total_bytes, "updated": s(d.last_updated),
                                       "downloads": d.download_count, "views": d.view_count, "kernels": d.kernel_count, "id": d.id} for d in ds if d]
    if err: rec["datasets_err"] = err
    if mode == "full":
        ks, err = call(lambda: api.kernels_list(user=u, page_size=60, sort_by="dateRun") or [])
        rec["kernels"] = [] if err else [{"ref": k.ref, "title": k.title, "lastRun": s(getattr(k, "last_run_time", None))} for k in ks if k]
        if err: rec["kernels_err"] = err
    res[u] = rec
    json.dump(res, open(outp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(rank, u, mode, len(rec["models"]), len(rec["datasets"]), len(rec.get("kernels", [])), [k for k in rec if k.endswith("_err")], time.strftime("%H:%M:%S"), flush=True)
print("DONE", len(res))
