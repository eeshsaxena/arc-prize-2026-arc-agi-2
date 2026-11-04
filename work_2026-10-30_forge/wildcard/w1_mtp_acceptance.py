#!/usr/bin/env python3
"""Wildcard W1: MTP acceptance in every real vLLM 0.27.1 server log we have (read-only, CPU, seconds).

Why: draft_sample_method="probabilistic" (vLLM 0.27.1 SpeculativeConfig; default "greedy") is a lossless,
speed-only change. Its value is the ratio of mean acceptance length A (probabilistic / greedy). A is a property of
the sampler and the text, not of the host, so it can be read from ONE Kaggle commit (G-C) and compared with the
greedy baseline below even when the hosts differ. This script gives that baseline and its run-to-run spread.

Parses the periodic "SpecDecoding metrics: ... Accepted: N tokens, Drafted: M tokens, Per-position acceptance
rate: a, b" lines (k = 2 draft positions) and the matching "Engine 000: ... Running: R reqs" lines.
A = 1 + accepted / (drafted / k). "steady" = intervals with >= 20 running requests (the operating point).
Usage: python w1_mtp_acceptance.py   (paths are relative to the repo root, found from this file)."""
import os, re, glob, statistics as st

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
LOGS = [
    ("v4 commit (Kaggle, T0.6)", "work_2026-10-23/v4b_v4_commit/vllm_server.log"),
    ("v5 commit (Kaggle, T0.6)", "work_2026-10-23/v4b_v5_commit/vllm_server.log"),
    ("v6 commit (Kaggle, T0.6)", "work_2026-10-23/v4b_v6_commit/vllm_server.log"),
    ("v7 commit (Kaggle, T0.6)", "work_2026-10-23/v4b_v7_commit/vllm_server.log"),
    ("EXP-T (Kaggle)", "work_2026-10-27/exp_t_kaggle/out/expt/vllm_server.log"),
    ("EXP-P OFF (Kaggle bench)", "work_2026-10-27/exp_p_kaggle/out/expp/server_OFF.log"),
    ("EXP-P OFF_2 (Kaggle bench)", "work_2026-10-27/exp_p_kaggle/out/expp/server_OFF_2.log"),
    ("EXP-P ON (Kaggle bench)", "work_2026-10-27/exp_p_kaggle/out/expp/server_ON.log"),
    ("EXP-F A untuned (Kaggle bench)", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A_untuned.log"),
    ("EXP-F A3 tuned (Kaggle bench)", "work_2026-10-27/exp_f_kaggle/out2/expf/server_A3_tuned.log"),
    ("G-TB1 A two-stage (PRO6000)", "work_2026-10-27/gold_rental/tb1_out/server_A.log"),
    ("G-TB1 B TB phrase (PRO6000)", "work_2026-10-27/gold_rental/tb1_out/server_B.log"),
    ("rehearsal R1 v7.3 TB (PRO6000)", "work_2026-10-27/gold_rental/v73_rehearsal_out/v73/R1_v73/vllm_server.log"),
    ("rehearsal R3 v7 (PRO6000)", "work_2026-10-27/gold_rental/v73_rehearsal_out/v73/R3_v7/vllm_server.log"),
]
SPEC = re.compile(r"SpecDecoding metrics:.*?Accepted: (\d+) tokens, Drafted: (\d+) tokens, "
                  r"Per-position acceptance rate: ([\d.]+), ([\d.]+)")
RUN = re.compile(r"Engine 000:.*?Running: (\d+) reqs")
TEMP = re.compile(r'"temperature":\s*([\d.]+)')
K = 2


def parse(path):
    rows, running = [], None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = RUN.search(line)
            if m:
                running = int(m.group(1))
            m = SPEC.search(line)
            if m:
                acc, dr, p1, p2 = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
                rows.append((acc, dr, p1, p2, running))
    return rows


def agg(rows):
    acc = sum(r[0] for r in rows)
    dr = sum(r[1] for r in rows)
    if dr == 0:
        return None
    steps = dr / K
    w = [r[1] / K for r in rows]
    p1 = sum(r[2] * x for r, x in zip(rows, w)) / sum(w)
    p2 = sum(r[3] * x for r, x in zip(rows, w)) / sum(w)
    return dict(A=1 + acc / steps, steps=steps, p1=p1, p2=p2, n=len(rows))


def main():
    print(f"{'run':34s} {'all: A':>7s} {'steps':>8s} {'p1':>6s} {'p2':>6s} | {'steady(>=20 run): A':>19s} {'steps':>8s} {'p1':>6s} {'p2':>6s}")
    steady_A = {}
    for name, rel in LOGS:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print(f"{name:34s} MISSING {rel}")
            continue
        rows = parse(p)
        a = agg(rows)
        s = agg([r for r in rows if r[4] is not None and r[4] >= 20])
        if a is None:
            print(f"{name:34s} no SpecDecoding lines")
            continue
        line = f"{name:34s} {a['A']:7.3f} {a['steps']:8.0f} {a['p1']:6.3f} {a['p2']:6.3f} |"
        if s:
            line += f" {s['A']:19.3f} {s['steps']:8.0f} {s['p1']:6.3f} {s['p2']:6.3f}"
            steady_A[name] = s["A"]
        print(line)
    kag = [v for k, v in steady_A.items() if "commit" in k]
    if len(kag) >= 2:
        print(f"\nKaggle commit runs (T0.6, greedy drafts), steady A: mean {st.mean(kag):.3f}, sd {st.stdev(kag):.3f}, "
              f"range {min(kag):.3f}-{max(kag):.3f}, n {len(kag)}")
    print("\nConversion used by the notes: tok/s ~ A at a fixed step time; +10% Qwen tokens = +0.28 pts (FORGE C2).")


if __name__ == "__main__":
    main()
