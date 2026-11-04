import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT = sys.argv[1]
sort = sys.argv[2] if len(sys.argv) > 2 else "DATE_RUN"
allk = []
page_token = None
for page in range(1, int(os.environ.get("MAXP","30"))):
    lr = {"competitionId": 133469, "sortBy": sort, "pageSize": 100}
    if page_token:
        lr["pageToken"] = page_token
    else:
        lr["page"] = page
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
    if page == 1:
        print("keys:", [k for k in d.keys() if k != "kernels"], d.get("nextPageToken"))
    new = [k for k in ks if k["id"] not in {x["id"] for x in allk}]
    allk += new
    print(page, len(ks), len(new), ks[-1].get("lastRunTime") if ks else None, flush=True)
    page_token = d.get("nextPageToken")
    if not ks or not new:
        break
    if sort == "DATE_RUN" and ks[-1].get("lastRunTime", "9") < "2026-09-15":
        break
json.dump(allk, open(OUT, "w"), indent=1)
print("total", len(allk))
