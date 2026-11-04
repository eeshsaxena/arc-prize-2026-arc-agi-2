"""Token cost of ARC grid formats under the Qwen3.8 tokenizer (local, offline).

Usage: python -I grid_format_tokens.py <tokenizer.json> <challenges.json>
"""
import json
import statistics
import sys

from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8")


def jrows(g):
    return "[" + ",\n".join(json.dumps(r) for r in g) + "]"


def spaced(g):
    return "\n".join(" ".join(str(c) for c in r) for r in g)


def compact(g):
    return "\n".join("".join(str(c) for c in r) for r in g)


def task_text(task, fmt):
    parts = []
    for i, p in enumerate(task["train"]):
        parts.append("Example %d\nInput:\n%s\nOutput:\n%s" % (i + 1, fmt(p["input"]), fmt(p["output"])))
    for i, p in enumerate(task["test"]):
        parts.append("Test %d\nInput:\n%s" % (i + 1, fmt(p["input"])))
    return "\n\n".join(parts)


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    ch = json.load(open(sys.argv[2], encoding="utf-8"))
    res = {}
    for name, fmt in (("json_rows", jrows), ("spaced_digits", spaced), ("compact_digits", compact)):
        n = [len(tok.encode(task_text(t, fmt)).ids) for t in ch.values()]
        res[name] = {"median": statistics.median(n), "mean": round(statistics.mean(n)),
                     "p90": sorted(n)[int(0.9 * len(n))], "max": max(n)}
    n_out = [len(t["test"]) for t in ch.values()]
    res["tasks"] = len(ch)
    res["test_outputs"] = sum(n_out)
    cells = [sum(len(r) for r in p["input"]) for t in ch.values() for p in t["test"]]
    res["test_input_cells_median"] = statistics.median(cells)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
