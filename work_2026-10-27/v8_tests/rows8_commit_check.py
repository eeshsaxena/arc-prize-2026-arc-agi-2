#!/usr/bin/env python3
"""G-C's ROWS8 line (FORGE_PLAN section 3) for the commit of a ROWS8=1 build (v7.4, v7.4-noTB), which
v8_commit_readout.py does not read. CPU, read-only, no Kaggle calls.

  python work_2026-10-27/v8_tests/rows8_commit_check.py <commit_dir> [--baseline <dir>]
  (default baseline: work_2026-10-23/v4b_v7_commit = version 7's commit test)

Per NVARC task of the commit's notebook log (<slug>.log, found as v6_commit_readout.read_notebook_log finds it):
  DFS   = the sum, per rank, of each 'decoding [...]' line to the next 'scoring' / 'decoding' / 'allocated ... for
          inference' / 'finished' / 'timeout' line of that rank (version 7's commit reads 36a08778 = 832 s);
  total = its 'finished <task> in N s' (or 'timeout after N s').
Verdicts:
  R1 36a08778 DFS <= 680 s (0.82 x 832) and total < 1,000 s                                  PASS / FAIL
  R2 every other task's total <= 1.10 x version 7's (faster is fine)                         PASS / FAIL
  R3 the merge happened: >= 1 'rows8: 8 rows' line                                           PASS / FAIL
  R4 no 'rows8: CUDA OOM', 'rows8 failed' or 'rows8 batching failed' line (each fell back)   PASS / WARN
Exit code 1 if any FAIL.
"""
import argparse, importlib.util, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
W23 = os.path.join(HERE, "..", "..", "work_2026-10-23")
_spec = importlib.util.spec_from_file_location("v6_commit_readout", os.path.join(W23, "v6_commit_readout.py"))
ro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ro)
RANK = re.compile(r"\[Rank (\d+)\] (.*)")
TASK = "36a08778"


def task_times(d):
    """{task: {"dfs": s, "total": s or None, "rank": r}}, rows8 lines, log path"""
    nb, path = ro.read_notebook_log(d)
    cur, start, T, r8 = {}, {}, {}, []
    for t, data in nb:
        for line in data.splitlines():
            m = RANK.match(line.strip())
            if not m:
                continue
            r, msg = m.group(1), m.group(2)
            if msg.startswith("rows8"):
                r8.append(msg)
            closes = msg.startswith(("scoring", "decoding", "finished", "timeout")) or (
                msg.startswith("allocated") and "inference" in msg)
            if closes and start.get(r) is not None and cur.get(r) in T:
                T[cur[r]]["dfs"] += t - start[r]
                start[r] = None
            if msg.startswith("training stats for puzzle"):
                cur[r] = msg.split()[4].rstrip(":")
                T[cur[r]] = {"dfs": 0.0, "total": None, "rank": int(r)}
            elif msg.startswith("decoding"):
                start[r] = t
            elif msg.startswith("finished"):
                k = msg.split()[1]
                if k in T:
                    T[k]["total"] = float(re.search(r"in ([0-9.]+)s", msg).group(1))
            elif msg.startswith("timeout after") and cur.get(r) in T:
                T[cur[r]]["total"] = float(re.search(r"after ([0-9.]+)s", msg).group(1))
    return T, r8, path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("commit_dir")
    ap.add_argument("--baseline", default=os.path.join(W23, "v4b_v7_commit"))
    a = ap.parse_args(argv)
    (T, r8, path), (B, _, bpath) = task_times(a.commit_dir), task_times(a.baseline)
    V = []
    add = lambda s, n, x="": V.append((s, n, x))  # noqa: E731
    print(f"rows8 commit check: {path} vs version 7 {bpath}")
    for k in sorted(set(T) | set(B)):
        t, b = T.get(k, {}), B.get(k, {})
        print(f"  {k}: DFS {t.get('dfs', float('nan')):.1f} s (v7 {b.get('dfs', float('nan')):.1f}), total "
              f"{t.get('total') or float('nan'):.1f} s (v7 {b.get('total') or float('nan'):.1f})")
    t = T.get(TASK, {})
    add("PASS" if t.get("total") is not None and t["dfs"] <= 680 and t["total"] < 1000 else "FAIL",
        f"R1 {TASK} DFS <= 680 s (0.82 x 832) and total < 1,000 s",
        f"DFS {t['dfs']:.1f} s, total {t['total']} s" if t else f"{TASK} not in the log")
    slow = {k: (T[k]["total"], B[k]["total"]) for k in B if k != TASK and B[k]["total"] and (
        k not in T or T[k]["total"] is None or T[k]["total"] > 1.10 * B[k]["total"])}
    add("FAIL" if slow or len(T) != len(B) else "PASS", "R2 the other tasks' totals <= 1.10 x version 7's",
        f"{len(T)} tasks (version 7: {len(B)}); slower or missing (this, v7): {slow}")
    n8 = sum(1 for x in r8 if re.match(r"rows8: 8 rows", x))
    add("PASS" if n8 else "FAIL", "R3 merged 8-row batches decoded ('rows8: 8 rows' lines)", f"{n8} lines")
    bad = [x for x in r8 if x.startswith(("rows8: CUDA OOM", "rows8 failed", "rows8 batching failed"))]
    add("WARN" if bad else "PASS", "R4 no rows8 OOM / failure fallback line", " | ".join(bad)[:400] if bad else "none")
    for s, n, x in V:
        print(f"{s:4}  {n}" + (f" :: {x}" if x else ""))
    nf = sum(1 for s, _, _ in V if s == "FAIL")
    print(f"=> {'PASS' if not nf else 'FAIL'}: {nf} failed, {sum(1 for s, _, _ in V if s == 'WARN')} warnings")
    return V


if __name__ == "__main__":
    V = main()
    sys.exit(1 if any(s == "FAIL" for s, _, _ in V) else 0)
