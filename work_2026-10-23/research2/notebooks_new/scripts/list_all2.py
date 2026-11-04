import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT = sys.argv[1]
sort = sys.argv[2] if len(sys.argv) > 2 else "DATE_RUN"
stop_date = sys.argv[3] if len(sys.argv) > 3 else "2026-10-14"
allk = []; seen=set()
page_token = None
for page in range(1, int(os.environ.get("MAXP","40"))):
    lr = {"competitionId": int(os.environ.get("COMPID","133469")), "sortBy": sort, "pageSize": 100}
    if page_token: lr["pageToken"] = page_token
    else: lr["page"] = page
    body = {"kernelFilterCriteria": {"search": "", "listRequest": lr},
            "detailFilterCriteria": {"deletedAccessBehavior": "RETURN_NOTHING", "unauthorizedAccessBehavior": "RETURN_NOTHING",
                                     "excludeResultFilesOutputs": True, "wantOutputFiles": False, "kernelIds": [],
                                     "outputFileTypes": [], "includeInvalidDataSources": False},
            "readMask": "pinnedKernels"}
    st, t = call("kernels.KernelsService", "ListKernels", body)
    if st != 200:
        print("err", st, t[:300]); break
    d = json.loads(t)
    ks = d.get("kernels", [])
    new = [k for k in ks if k["id"] not in seen]
    for k in new: seen.add(k["id"])
    allk += new
    print(page, len(ks), len(new), ks[-1].get("lastRunTime") if ks else None, ks[-1].get("bestPublicScore") if ks else None, flush=True)
    page_token = d.get("nextPageToken")
    if not ks or not new: break
    if sort == "DATE_RUN" and (ks[-1].get("lastRunTime") or "9") < stop_date: break
    if sort == "SCORE" and (ks[-1].get("bestPublicScore") or 0) < float(os.environ.get("MINSCORE","20")): break
json.dump(allk, open(OUT, "w"), indent=1)
print("total", len(allk))
