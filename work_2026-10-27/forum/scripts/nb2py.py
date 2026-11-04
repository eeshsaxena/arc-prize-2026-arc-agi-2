import json, sys, os
for p in sys.argv[1:]:
    nb = json.load(open(p, encoding="utf-8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        s = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        out.append(f"# ===== cell {i} [{c['cell_type']}] =====\n{s}\n")
        if c.get("outputs"):
            txt = []
            for o in c["outputs"]:
                if "text" in o:
                    txt.append(o["text"] if isinstance(o["text"], str) else "".join(o["text"]))
                elif "data" in o and "text/plain" in o["data"]:
                    t = o["data"]["text/plain"]; txt.append(t if isinstance(t, str) else "".join(t))
            if txt:
                out.append("# ----- outputs -----\n" + "".join(txt)[:20000] + "\n")
    q = p[:-6] + ".py.txt"
    open(q, "w", encoding="utf-8").write("\n".join(out))
    print(q, sum(x.count("\n") for x in out))
