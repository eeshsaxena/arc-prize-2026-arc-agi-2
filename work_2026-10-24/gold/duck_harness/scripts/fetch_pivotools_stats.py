"""Download the small per-run JSON files of the pivotools GPT-OSS-120B interleaved-thinking run
(HF dataset arcagi2/arcagi2-agentic-coding-publication) and summarize tokens, context and train-pass.
Read-only HTTP GETs; nothing downloaded is executed.

Usage: python -I fetch_pivotools_stats.py <out_dir> <model_subdir> [n_cot]
"""
import json
import os
import statistics
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://huggingface.co/datasets/arcagi2/arcagi2-agentic-coding-publication/resolve/main/"
API = "https://huggingface.co/api/datasets/arcagi2/arcagi2-agentic-coding-publication/tree/main/"


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    out_dir, sub = sys.argv[1], sys.argv[2]
    n_cot = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    os.makedirs(out_dir, exist_ok=True)
    prefix = "interleaved_thinking_vs_plain_cot/%s/interleaved_thinking" % sub
    dirs = [e["path"] for e in json.loads(get(API + prefix)) if e["type"] == "directory"]
    rows = []
    for i, d in enumerate(dirs):
        name = d.split("/")[-1]
        row = {"run": name}
        for fn in ("token_consumption.json", "max_context.json", "score.json", "metadata.json"):
            try:
                row[fn.split(".")[0]] = json.loads(get(BASE + d + "/" + fn))
            except Exception as exc:  # missing file = failed run
                row[fn.split(".")[0]] = None
        if i < n_cot:
            try:
                cot = get(BASE + d + "/cot.txt").decode("utf-8", errors="replace")
                open(os.path.join(out_dir, name + "_cot.txt"), "w", encoding="utf-8").write(cot)
                row["cot_chars"] = len(cot)
            except Exception:
                pass
        rows.append(row)
    json.dump(rows, open(os.path.join(out_dir, "runs_%s.json" % sub), "w", encoding="utf-8"), indent=1)
    print("runs", len(rows))
    print("example", json.dumps(rows[0])[:800])


if __name__ == "__main__":
    main()
