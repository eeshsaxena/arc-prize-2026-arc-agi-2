import json, sys, os
for p in sys.argv[1:]:
    nb = json.load(open(p, encoding="utf-8"))
    out = []
    for i, c in enumerate(nb.get("cells", [])):
        src = "".join(c.get("source", []))
        out.append("# %%%% [%s %d]\n%s\n" % (c.get("cell_type"), i, src))
        if c.get("cell_type") == "code":
            for o in c.get("outputs", []) or []:
                t = "".join(o.get("text", [])) if "text" in o else "".join((o.get("data") or {}).get("text/plain", []))
                if t:
                    out.append("#### OUTPUT:\n" + "\n".join("# " + l for l in t[-3000:].splitlines()) + "\n")
    q = os.path.splitext(p)[0] + ".py.txt"
    open(q, "w", encoding="utf-8").write("\n".join(out))
    print(q, len(out))
