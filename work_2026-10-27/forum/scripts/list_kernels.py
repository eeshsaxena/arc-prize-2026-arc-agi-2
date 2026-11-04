import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT = sys.argv[1]; sort = sys.argv[2]; stop = sys.argv[3]
allk = []; seen = set(); tok = None
for page in range(1, 60):
    lr = {"competitionId": 133469, "sortBy": sort, "pageSize": 100}
    if tok: lr["pageToken"] = tok
    else: lr["page"] = page
    body = {"kernelFilterCriteria": {"search": "", "listRequest": lr},
            "detailFilterCriteria": {"deletedAccessBehavior": "RETURN_NOTHING", "unauthorizedAccessBehavior": "RETURN_NOTHING",
                                     "excludeResultFilesOutputs": True, "wantOutputFiles": False, "kernelIds": [],
                                     "outputFileTypes": [], "includeInvalidDataSources": False},
            "readMask": "pinnedKernels"}
    d = call("kernels.KernelsService", "ListKernels", body)
    ks = d.get("kernels", [])
    new = [k for k in ks if k["id"] not in seen]
    for k in new: seen.add(k["id"])
    allk += new
    print(page, len(ks), len(new), ks[-1].get("lastRunTime") if ks else None, ks[-1].get("bestPublicScore") if ks else None, flush=True)
    tok = d.get("nextPageToken")
    if not ks or not new: break
    if sort == "DATE_RUN" and (ks[-1].get("lastRunTime") or "9") < stop: break
    if sort.startswith("SCORE") and (ks[-1].get("bestPublicScore") or 0) < float(stop): break
json.dump(allk, open(OUT, "w", encoding="utf-8"), indent=1)
print("total", len(allk))
