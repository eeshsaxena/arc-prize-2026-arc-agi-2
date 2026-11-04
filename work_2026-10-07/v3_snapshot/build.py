"""Rebuild arc-agi2-nvarc-v3.ipynb from cells/ (same JSON layout as our original notebook),
write kernel-metadata.json and v3_extracted.py."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_NB = os.path.join(HERE, "..", "arc_nbs", "ours", "arc-agi2-nvarc-repro.ipynb")
SRC_META = os.path.join(HERE, "..", "arc_nbs", "ours", "kernel-metadata.json")
OUT_NB = os.path.join(HERE, "arc-agi2-nvarc-v3.ipynb")
OUT_META = os.path.join(HERE, "kernel-metadata.json")
OUT_PY = os.path.join(HERE, "v3_extracted.py")

with open(SRC_NB, encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    ext = "md" if cell["cell_type"] == "markdown" else "py"
    with open(os.path.join(HERE, "cells", f"cell{i}.{ext}"), encoding="utf-8", newline="") as f:
        cell["source"] = f.read()

with open(OUT_NB, "w", encoding="utf-8", newline="") as f:
    f.write(json.dumps(nb, separators=(",", ":"), ensure_ascii=False))

with open(SRC_META, encoding="utf-8") as f:
    meta = json.load(f)
# id_no is the numeric id of the existing repro kernel; the Kaggle CLI prefers id_no over id,
# so keeping it would push v3 as a new version of (and retitle) the 30.14 kernel.
meta.pop("id_no", None)
meta["id"] = "eeshsaxena/arc-agi2-nvarc-v3"
meta["title"] = "arc-agi2-nvarc-v3"
meta["code_file"] = "arc-agi2-nvarc-v3.ipynb"
meta["is_private"] = True
with open(OUT_META, "w", encoding="utf-8", newline="\n") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")

parts = []
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        parts.append(f"# ===== CELL {i} =====\n" + cell["source"] + "\n")
with open(OUT_PY, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(parts))

print("wrote", OUT_NB, OUT_META, OUT_PY)
