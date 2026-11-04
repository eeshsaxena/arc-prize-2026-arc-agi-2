import requests, json, sys
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
s = requests.Session(); s.headers["User-Agent"] = UA
s.get("https://www.kaggle.com/"); tok = s.cookies.get("XSRF-TOKEN")
def call(svc, m, body):
    r = s.post(f"https://www.kaggle.com/api/i/{svc}/{m}", json=body, headers={"x-xsrf-token": tok, "content-type": "application/json"})
    return r.status_code, r.text
allk=[]; pt=None
for page in range(1, 8):
    lr = {"competitionId": 133469, "sortBy": sys.argv[1], "pageSize": 100}
    if pt: lr["pageToken"]=pt
    body = {"kernelFilterCriteria": {"search": sys.argv[2] if len(sys.argv)>2 else "", "listRequest": lr},
            "detailFilterCriteria": {"deletedAccessBehavior": "RETURN_NOTHING", "unauthorizedAccessBehavior": "RETURN_NOTHING",
                                     "excludeResultFilesOutputs": True, "wantOutputFiles": False, "kernelIds": [], "outputFileTypes": [], "includeInvalidDataSources": False},
            "readMask": "pinnedKernels"}
    st,t = call("kernels.KernelsService","ListKernels",body)
    if st!=200: print("err",st,t[:300]); break
    d=json.loads(t); ks=d.get("kernels",[]); allk+=ks; pt=d.get("nextPageToken")
    if not ks or not pt: break
json.dump(allk, open(f"raw/kernels_{sys.argv[1]}{'_'+sys.argv[2] if len(sys.argv)>2 else ''}.json","w",encoding="utf-8"), indent=0)
print(len(allk))
if allk: print([k for k in allk[0].keys()])
