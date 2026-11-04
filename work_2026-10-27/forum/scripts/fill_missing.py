import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kapi import call
D = sys.argv[1]
idx = json.load(open(os.path.join(D, "_index.json"), encoding="utf-8"))
for t in idx:
    p = os.path.join(D, "%d.json" % t["id"])
    if os.path.exists(p): continue
    for i in range(3):
        try:
            r = call("discussions.DiscussionsService", "GetForumTopicById", {"forumTopicId": t["id"], "includeComments": True})
            json.dump(r, open(p, "w", encoding="utf-8")); print("ok", t["id"]); break
        except Exception as e:
            print("err", t["id"], str(e)[:100]); time.sleep(5)
    time.sleep(1)
