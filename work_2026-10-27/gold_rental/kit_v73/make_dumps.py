#!/usr/bin/env python3
"""NVARC dumps for the rehearsal (stdlib only), exactly as v8_tests/v8_common.write_dumps: for every eval2 output with
route_feats top_votes v > 0, <key>.pkl.bz2 holds v copies of NVARC's attempt_1 (+ one attempt_2 if it differs), so
qwen_phase.nvarc_votes() reads v and route() routes the outputs with v < 3 (no file = no NVARC candidate).
  python3 -I make_dumps.py --route-feats route_feats_eval2.json --nvarc nvarc_submission.json --tasks ev2_ch.json --out DIR
"""
import argparse, bz2, json, os, pickle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route-feats", required=True)
    ap.add_argument("--nvarc", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rf = {r["key"]: r for r in json.load(open(a.route_feats))}
    nv, ch = json.load(open(a.nvarc)), json.load(open(a.tasks))
    os.makedirs(a.out, exist_ok=True)
    keys = [f"{t}_{i}" for t in ch for i in range(len(ch[t]["test"]))]
    n = 0
    for k in keys:
        v = rf[k]["top_votes"] if k in rf else 0
        if v <= 0:
            continue
        t, i = k.rsplit("_", 1)
        e = nv[t][int(i)]
        outs = [{"solution": e["attempt_1"]}] * v
        if e["attempt_2"] != e["attempt_1"]:
            outs.append({"solution": e["attempt_2"]})
        with bz2.BZ2File(os.path.join(a.out, k + ".pkl.bz2"), "w") as f:
            pickle.dump(outs, f)
        n += 1
    print(f"DUMPS_OK {n} dump files for {len(keys)} outputs -> {a.out}")


if __name__ == "__main__":
    main()
