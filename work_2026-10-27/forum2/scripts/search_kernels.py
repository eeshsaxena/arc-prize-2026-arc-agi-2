"""Read-only keyword search of public kernels in the ARC-AGI-2 competition. Usage: python -P search_kernels.py OUT.json term1 term2 ..."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
OUT = sys.argv[1]; terms = sys.argv[2:]
res = {}
for t in terms:
    allk = []
    for sort in ["DATE_RUN", "DATE_CREATED"]:
        body = {"kernelFilterCriteria": {"search": t, "listRequest": {"competitionId": 133469, "sortBy": sort, "pageSize": 100, "page": 1}},
                "detailFilterCriteria": {"deletedAccessBehavior": "RETURN_NOTHING", "unauthorizedAccessBehavior": "RETURN_NOTHING",
                                         "excludeResultFilesOutputs": True, "wantOutputFiles": False, "kernelIds": [],
                                         "outputFileTypes": [], "includeInvalidDataSources": False},
                "readMask": "pinnedKernels"}
        try:
            d = call("kernels.KernelsService", "ListKernels", body)
        except Exception as e:
            print("ERR", t, sort, str(e)[:120]); continue
        for k in d.get("kernels", []):
            if k["id"] not in {x["id"] for x in allk}:
                allk.append(k)
    res[t] = allk
    print(t, len(allk), flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
