import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
cells = nb.get("cells", [])
print("ncells", len(cells))
for i, c in enumerate(cells):
    src = "".join(c.get("source", []))
    print(f"\n##### CELL {i} [{c.get('cell_type')}] len={len(src)}")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    print(src[:n])
