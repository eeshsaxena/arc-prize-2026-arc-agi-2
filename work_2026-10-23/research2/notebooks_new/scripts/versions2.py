import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
ks = {}
for f in ("raw/kernels_daterun_1623.json", "raw/kernels_score_1623.json"):
    for k in json.load(open(f)): ks[k["scriptUrl"].replace("/code/", "")] = k["id"]
out = {}
for ref in sys.argv[1:]:
    kid = ks.get(ref)
    if kid is None: print("no id for", ref); continue
    st, t = call("kernels.KernelsService", "ListKernelVersions", {"kernelId": kid})
    if st != 200: print(ref, st, t[:200]); continue
    d = json.loads(t); out[ref] = d
    print("==", ref, kid)
    for it in d.get("items", [])[:15]:
        v, r = it.get("version", {}), it.get("run", {})
        extra = {k: r[k] for k in r if any(s in k.lower() for s in ("score", "submission", "medal"))}
        print(f"  v{v.get('versionNumber')} id{v.get('id')} {v.get('versionType')} {r.get('status')} {r.get('dateCreated','')[:16]} up {r.get('workerUptimeSeconds')}s lines {v.get('linesTotal')} {v.get('title','')[:40]} {extra}")
json.dump(out, open("raw/versions_1623.json", "w"), indent=0)
