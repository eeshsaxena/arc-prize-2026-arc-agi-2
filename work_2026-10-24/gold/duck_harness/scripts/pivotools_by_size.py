"""Plain CoT vs REPL (pivotools submissions) by gold output size: does code help large outputs more?

Usage: python -I pivotools_by_size.py <solutions.json> <out_txt> <label>=<baseline.json>,<interleaved.json> ...
"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")


def correct(sub, pid, i, gold):
    try:
        a = sub[pid][i]
    except (KeyError, IndexError):
        return False
    return a.get("attempt_1") == gold or a.get("attempt_2") == gold


def main():
    sol = json.load(open(sys.argv[1], encoding="utf-8"))
    lines = []
    for spec in sys.argv[3:]:
        label, files = spec.split("=")
        b_path, i_path = files.split(",")
        subs = {"cot": json.load(open(b_path, encoding="utf-8")), "repl": json.load(open(i_path, encoding="utf-8"))}
        buckets = {"<300": [0, 0, 0, 0], "300-599": [0, 0, 0, 0], ">=600": [0, 0, 0, 0]}
        # [n, cot_correct, repl_correct, both]
        for pid, golds in sol.items():
            for i, g in enumerate(golds):
                cells = len(g) * len(g[0])
                k = "<300" if cells < 300 else ("300-599" if cells < 600 else ">=600")
                c, r = correct(subs["cot"], pid, i, g), correct(subs["repl"], pid, i, g)
                b = buckets[k]
                b[0] += 1
                b[1] += c
                b[2] += r
                b[3] += c and r
        lines.append("== %s (test outputs: n, plain-CoT pass@2, REPL pass@2, both)" % label)
        for k, (n, c, r, both) in buckets.items():
            lines.append("  %-8s n=%3d  cot=%3d (%.0f%%)  repl=%3d (%.0f%%)  both=%3d" % (
                k, n, c, 100 * c / max(1, n), r, 100 * r / max(1, n), both))
    text = "\n".join(lines)
    open(sys.argv[2], "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
