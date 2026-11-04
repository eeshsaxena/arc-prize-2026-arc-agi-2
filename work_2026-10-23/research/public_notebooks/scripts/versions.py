import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
ks = {k["scriptUrl"].replace("/code/", ""): k["id"] for f in ("kernels_daterun.json", "kernels_score.json") for k in json.load(open(f))}
out = {}
for ref in sys.argv[1:]:
    kid = ks.get(ref)
    if kid is None:
        print("no id for", ref); continue
    st, t = call("kernels.KernelsService", "ListKernelVersions", {"kernelId": kid})
    if st != 200:
        print(ref, st, t[:200]); continue
    d = json.loads(t)
    out[ref] = d
    print("==", ref, kid)
    for it in d.get("items", []):
        v, r = it.get("version", {}), it.get("run", {})
        extra = {k: r[k] for k in r if any(s in k.lower() for s in ("score", "submission", "medal"))}
        print(f"  v{v.get('versionNumber')} {v.get('versionType')} run {r.get('id')} {r.get('status')} {r.get('dateCreated','')[:16]} uptime {r.get('workerUptimeSeconds')}s lines {v.get('linesTotal')} {extra}")
json.dump(out, open("versions_raw.json", "a"), indent=0)
