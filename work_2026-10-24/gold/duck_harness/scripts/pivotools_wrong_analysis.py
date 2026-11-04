"""Why do train-verified GPT-OSS-120B programs fail the test? (static analysis of downloaded JSON only)

Usage: python -I pivotools_wrong_analysis.py <precision_json> <challenges> <solutions> <out_json>
"""
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
BASE = ("https://huggingface.co/datasets/arcagi2/arcagi2-agentic-coding-publication/resolve/main/"
        "interleaved_thinking_vs_plain_cot/gpt_oss_120b_high/interleaved_thinking/")


def get(url, tries=6):
    import time
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def shape(g):
    return (len(g), len(g[0])) if g else (0, 0)


def main():
    det = json.load(open(sys.argv[1], encoding="utf-8"))["detail"]
    ch = json.load(open(sys.argv[2], encoding="utf-8"))
    sol = json.load(open(sys.argv[3], encoding="utf-8"))
    rows = []
    for d in det:
        if not d["train_pass"]:
            continue
        pid = d["puzzle"]
        sub = json.loads(get(BASE + d["run"] + "/submission.json"))[pid]
        for i, (a, g) in enumerate(zip(sub, sol[pid])):
            pred = a.get("attempt_1")
            inp = ch[pid]["test"][i]["input"]
            r = {"run": d["run"], "puzzle": pid, "test": i, "correct": pred == g,
                 "pred_none": pred is None,
                 "shape_ok": pred is not None and shape(pred) == shape(g),
                 "n_train": len(ch[pid]["train"]), "n_test": len(ch[pid]["test"]),
                 "pred_equals_input": pred == inp}
            if pred is not None and shape(pred) == shape(g):
                tot = len(g) * len(g[0])
                r["cell_acc"] = sum(p == t for pr, tr in zip(pred, g) for p, t in zip(pr, tr)) / tot
            rows.append(r)
    wrong = [r for r in rows if not r["correct"]]
    summ = {
        "test_outputs_from_verified_programs": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "wrong": len(wrong),
        "wrong_pred_none": sum(r["pred_none"] for r in wrong),
        "wrong_shape_mismatch": sum((not r["pred_none"]) and not r["shape_ok"] for r in wrong),
        "wrong_same_shape": sum(r["shape_ok"] for r in wrong),
        "wrong_same_shape_cell_acc_ge_0.95": sum(r.get("cell_acc", 0) >= 0.95 for r in wrong),
        "wrong_pred_equals_input": sum(r["pred_equals_input"] for r in wrong),
        "precision_by_n_train": {},
    }
    for n in sorted({r["n_train"] for r in rows}):
        xs = [r for r in rows if r["n_train"] == n]
        summ["precision_by_n_train"][n] = "%d/%d" % (sum(r["correct"] for r in xs), len(xs))
    json.dump({"summary": summ, "rows": rows}, open(sys.argv[4], "w", encoding="utf-8"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
