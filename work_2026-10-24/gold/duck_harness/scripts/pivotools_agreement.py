"""Does agreement between two independent train-verified programs predict test correctness? (GPT-OSS-120B runs)

Usage: python -I pivotools_agreement.py <precision_json> <solutions.json> <out_json>
"""
import collections
import json
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
BASE = ("https://huggingface.co/datasets/arcagi2/arcagi2-agentic-coding-publication/resolve/main/"
        "interleaved_thinking_vs_plain_cot/gpt_oss_120b_high/interleaved_thinking/")


def get(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))


def main():
    det = json.load(open(sys.argv[1], encoding="utf-8"))["detail"]
    sol = json.load(open(sys.argv[2], encoding="utf-8"))
    by_p = collections.defaultdict(list)
    for d in det:
        if d["train_pass"]:
            sub = json.loads(get(BASE + d["run"] + "/submission.json"))[d["puzzle"]]
            by_p[d["puzzle"]].append([a.get("attempt_1") for a in sub])
    stats = collections.Counter()
    for pid, outs in by_p.items():
        gold = sol[pid]
        right = [o == gold for o in outs]
        if len(outs) == 1:
            stats["single_verified"] += 1
            stats["single_verified_right"] += right[0]
        else:
            agree = all(o == outs[0] for o in outs[1:])
            key = "two_verified_agree" if agree else "two_verified_disagree"
            stats[key] += 1
            stats[key + "_any_right"] += any(right)
            stats[key + "_first_right"] += right[0]
    out = dict(stats)
    json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
