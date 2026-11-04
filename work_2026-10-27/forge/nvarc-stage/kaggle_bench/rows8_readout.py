"""Gate G-R readout of the R2 rows8 bench (FORGE_PLAN section 3), from the downloaded kernel output.

  kaggle kernels output eeshsaxena/arc-rows8-bench -p work_2026-10-27/forge/nvarc-stage/kaggle_bench/out
  python rows8_readout.py work_2026-10-27/forge/nvarc-stage/kaggle_bench/out      (rows8_r*.jsonl at any depth)
  python rows8_readout.py --selftest

G-R, R2 part (every item must hold; record format: bench_rows8.py):
  R2-1  summed DFS seconds, 2x8 / 4x4, over the tasks whose two arms both completed: <= 0.82
  R2-2  per-call cost c8/c4 <= 1.15 on confident batches. c8 = seconds / 1-token calls of a merged 8-row batch, c4 =
        the same over the two 4x4 batches it merges (ratio of sums over the pairs). Confident = both 4x4 halves made
        <= 1.5 x spine calls (spine = tokens of the top beam - 1, the calls of a pure chain). With no confident pair
        the check uses every pair and says so.
  R2-3  kgmon top-2 (ordered, as attempt_1 / attempt_2) identical on >= 90% of the outputs scored in both arms, and
        every difference at a near-tie: each pair of grids that trade places is within 1.0 kgmon (one vote) in every
        arm that ranks both of them; a grid that one arm does not have at all counts as a near-tie only if it has a
        single vote in the other arm (one borderline beam).
  R2-4  0 OOM (rows8_dfs's OOM split ran) and 0 exceptions (error records)
  R2-5  peak memory, torch max_memory_allocated over every batch, <= 20 GB = 20000 MiB (the plan's GB is the logs'
        MB / 1000: "17,109 MB" = "17.1 GB"; the bench's ctx stops at 2962, production merges up to 3600)
  data  >= 6 of the 8 tasks with both arms complete; fewer is a FAIL (insufficient data)
Booking (FORGE_PLAN section 3): ratio <= 0.75 -> +0.45 pts; 0.75 < ratio <= 0.82 -> +0.25; > 0.82 -> drop rows8.
A failed gate drops rows8 whatever the ratio.
G-R reads only the 4x4 / 2x8 records: the merged-LoRA arms (4x4m, 2x8m), their merge / check / restore / pin records
and their errors are left out of it (a restore failure has no arm, so it does count: it touches the G-R weights).

MERGED gate (step 1b, merged-LoRA decode; separate from G-R, it does not change G-R or the exit code):
  M-1  summed DFS seconds, 4x4m / 4x4, over the tasks whose 4x4 and 4x4m arms both completed (check OK, no merged
       error): <= 0.85. A 4x4m arm that its budget stopped (cut) after >= 0.85 x its 4x4 seconds is a slow task, not a
       missing one: it counts too, at max(its seconds, 1.0 x its 4x4 seconds), so the tasks that finish are not the
       only ones measured (survivor bias). A 4x4m arm cut earlier says nothing and is left out.
  M-2  kgmon top-2 identical to 4x4 on >= 90% of the outputs of the complete tasks, every difference a near-tie (as
       R2-3)
  M-3  restore drift exactly 0: every restore record bit-identical to the CPU copy (max |d| 0, 0 tensors differing,
       every LoRA layer back in place), and no merge without a restore before later G-R work on that GPU
  M-4  0 MERGE_MISMATCH (merge_check: tie-aware argmax agreement >= 99% and |M - U| <= 0.5 x the adapter's effect)
       and 0 COPY_MISMATCH (the base was not the CPU copy before a merge: nothing merged)
  M-5  0 exceptions on the merged path (errors of 4x4m / 2x8m / merged, and of the restore)
  data >= 3 tasks counted in M-1 (the merged arms only get the time G-R leaves: about 3-5 of the 8 tasks under the
       88 min guard; fewer is a FAIL)
  info 2x8m / 4x4 and 2x8m / 2x8, per-call cost and calls of 4x4m vs 4x4, the ratio by merged-block position, the
       ratio with the fold and the restore added (what production would pay per task), merge_check numbers, pin
       records (host RAM)
"""
import argparse
import glob
import json
import os
import sys
import tempfile

RATIO_MAX, C8C4_MAX, TOP2_MIN, PEAK_MAX_MB = 0.82, 1.15, 0.90, 20 * 1000
CONF_WIDTH, NEAR_TIE, MIN_TASKS = 1.5, 1.0, 6
MERGED_ARMS = ("4x4m", "2x8m")
M_RATIO_MAX, M_TOP2_MIN, M_MIN_TASKS = 0.85, 0.90, 3


def is_merged(r):
    """A record of the merged-LoRA arms (left out of G-R)."""
    return r.get("arm") in MERGED_ARMS + ("merged",) or r.get("kind") in ("pin", "merge_check", "restore")


def load(d):
    recs = []
    for p in sorted(glob.glob(os.path.join(d, "**", "rows8_r*.jsonl"), recursive=True)):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    recs.append({"kind": "error", "where": "readout", "error": f"bad line in {p}"})
    return recs


def booking(ratio):
    if ratio is None or ratio > RATIO_MAX:
        return "drop rows8"
    return "+0.45" if ratio <= 0.75 else "+0.25"


def near_tie(la, lb, sa, sb, va, vb):
    """la/lb ordered top-2 hashes per arm, sa/sb hash -> kgmon, va/vb hash -> votes."""
    la, lb = (la + [None, None])[:2], (lb + [None, None])[:2]
    for g, h in zip(la, lb):
        if g == h:
            continue
        if g is None or h is None:
            one = g if h is None else h
            if not (va.get(one) == 1 or vb.get(one) == 1):
                return False
            continue
        both = [(s[g], s[h]) for s in (sa, sb) if g in s and h in s]
        if both:
            if any(abs(x - y) > NEAR_TIE for x, y in both):
                return False
        else:  # one arm lacks a grid entirely: only a single-vote grid is a borderline beam
            lone = [x for x in (g, h) if not (x in sa and x in sb)]
            if not all(va.get(x, 0) <= 1 and vb.get(x, 0) <= 1 for x in lone):
                return False
    return True


def readout(recs, out=print):
    recs = [r for r in recs if not is_merged(r)]  # G-R: the 4x4 / 2x8 records only
    batches = [r for r in recs if r.get("kind") == "batch"]
    arms = [r for r in recs if r.get("kind") == "arm"]
    errors = [r for r in recs if r.get("kind") == "error"]
    tasks = sorted({r["task"] for r in recs if r.get("kind") in ("batch", "arm", "task", "ttt") and r.get("task")})
    res = {"fails": []}
    # ---- R2-1 summed DFS seconds over tasks with both arms complete
    done = {}
    for r in arms:
        done.setdefault(r["task"], {})[r["arm"]] = bool(r.get("complete"))
    err_tasks = {r.get("task") for r in errors}
    complete = [t for t in tasks if done.get(t, {}).get("4x4") and done.get(t, {}).get("2x8") and t not in err_tasks]
    sec = {(t, a): sum(b["sec"] for b in batches if b["task"] == t and b["arm"] == a) for t in tasks for a in ("4x4", "2x8")}
    calls = {(t, a): sum(b["calls"] for b in batches if b["task"] == t and b["arm"] == a) for t in tasks for a in ("4x4", "2x8")}
    out(f"tasks {len(tasks)}, both arms complete {len(complete)}: {complete}")
    for t in tasks:
        first = next((r["arm"] for r in arms if r["task"] == t and r.get("order") == 0), "?")
        s4, s8 = sec[(t, "4x4")], sec[(t, "2x8")]
        out(f"  {t} first {first}: 4x4 {s4:8.1f} s {calls[(t, '4x4')]:8.0f} calls | 2x8 {s8:8.1f} s {calls[(t, '2x8')]:8.0f} calls"
            f" | ratio {(s8 / s4 if s4 else float('nan')):.3f}{'' if t in complete else '  (incomplete: not counted)'}")
    S4, S8 = sum(sec[(t, "4x4")] for t in complete), sum(sec[(t, "2x8")] for t in complete)
    ratio = S8 / S4 if S4 > 0 else None
    res["ratio"] = ratio
    for first in ("4x4", "2x8"):
        ts = [t for t in complete if any(r["task"] == t and r.get("order") == 0 and r["arm"] == first for r in arms)]
        a, b = sum(sec[(t, "4x4")] for t in ts), sum(sec[(t, "2x8")] for t in ts)
        out(f"  drift check, tasks with {first} first: n {len(ts)}, ratio {(b / a if a else float('nan')):.3f}")
    if len(complete) < MIN_TASKS:
        res["fails"].append(f"data: {len(complete)} tasks with both arms complete (< {MIN_TASKS})")
    if ratio is None or ratio > RATIO_MAX:
        res["fails"].append(f"R2-1 DFS ratio {ratio if ratio is None else round(ratio, 3)} > {RATIO_MAX}")
    out(f"R2-1 summed DFS seconds 2x8 / 4x4 = {S8:.1f} / {S4:.1f} = "
        f"{'n/a' if ratio is None else f'{ratio:.3f}'} (gate <= {RATIO_MAX})")
    # ---- R2-2 per-call cost on merged pairs
    by = {(b["task"], b["arm"], b["idx"]): b for b in batches}
    pairs = []
    for b in batches:
        if b["arm"] != "2x8" or not b.get("merged") or b.get("oom") or b.get("cut") or b["task"] not in complete:
            continue
        h = [by.get((b["task"], "4x4", i)) for i in b["pair"]]
        if len(h) != 2 or any(x is None or x.get("cut") for x in h) or b["calls"] <= 0 or sum(x["calls"] for x in h) <= 0:
            continue
        conf = all(x["calls"] <= CONF_WIDTH * max(1, x["spine"]) for x in h)
        pairs.append((b, h, conf))
    use = [p for p in pairs if p[2]]
    note = ""
    if not use:
        use, note = pairs, " (no confident pair: all pairs used)"
    if use:
        c8 = sum(b["sec"] for b, _, _ in use) / sum(b["calls"] for b, _, _ in use)
        c4 = sum(x["sec"] for _, h, _ in use for x in h) / sum(x["calls"] for _, h, _ in use for x in h)
        c8c4 = c8 / c4
    else:
        c8 = c4 = c8c4 = None
    res["c8c4"] = c8c4
    if pairs:
        c8a = sum(b["sec"] for b, _, _ in pairs) / sum(b["calls"] for b, _, _ in pairs)
        c4a = sum(x["sec"] for _, h, _ in pairs for x in h) / sum(x["calls"] for _, h, _ in pairs for x in h)
        share = sum(b["calls"] for b, _, _ in pairs) / sum(x["calls"] for _, h, _ in pairs for x in h)
        zipm = sum(b["calls"] for b, _, _ in pairs) / max(1, sum(sum(x["calls"] for x in h) - min(x["spine"] for x in h)
                                                                for _, h, _ in pairs))
        out(f"  all {len(pairs)} merged pairs: c8/c4 {c8a / c4a:.3f}; calls 8-row / (4-row A + D) {share:.3f}; "
            f"calls 8-row / (A + D - spine) {zipm:.3f} (1.0 = the skeptics' spine-only sharing model)")
    if c8c4 is None or c8c4 > C8C4_MAX:
        res["fails"].append(f"R2-2 c8/c4 {c8c4 if c8c4 is None else round(c8c4, 3)} > {C8C4_MAX}")
    out(f"R2-2 per-call c8/c4 on {len(use)} confident pairs{note}: "
        + ("n/a" if c8c4 is None else f"c8 {1000 * c8:.1f} ms, c4 {1000 * c4:.1f} ms, c8/c4 {c8c4:.3f}")
        + f" (gate <= {C8C4_MAX})")
    # ---- R2-3 kgmon top-2
    outs = {}
    for r in recs:
        if r.get("kind") == "output" and r.get("scored"):
            outs.setdefault((r["task"], r["out"]), {})[r["arm"]] = r
    both = {k: v for k, v in outs.items() if "4x4" in v and "2x8" in v}
    n_id, bad = 0, []
    for k, v in sorted(both.items()):
        a, b = v["4x4"]["grids"], v["2x8"]["grids"]
        la, lb = [g["h"] for g in a[:2]], [g["h"] for g in b[:2]]
        if la == lb:
            n_id += 1
            continue
        nt = near_tie(la, lb, {g["h"]: g["kg"] for g in a}, {g["h"]: g["kg"] for g in b},
                      {g["h"]: g["v"] for g in a}, {g["h"]: g["v"] for g in b})
        bad.append((k, nt))
        out(f"  top-2 differ {k[1]}: 4x4 {[(g['h'][:8], g['kg'], g['v']) for g in a[:3]]} | 2x8 "
            f"{[(g['h'][:8], g['kg'], g['v']) for g in b[:3]]} -> {'near-tie' if nt else 'NOT a near-tie'}")
    frac = n_id / len(both) if both else None
    res["top2"] = frac
    if frac is None or frac < TOP2_MIN or not all(nt for _, nt in bad):
        res["fails"].append(f"R2-3 top-2 identical {n_id}/{len(both)}"
                            + ("" if all(nt for _, nt in bad) else ", a difference that is not a near-tie"))
    out(f"R2-3 kgmon top-2 identical on {n_id}/{len(both)} outputs scored in both arms "
        f"({'n/a' if frac is None else f'{100 * frac:.1f}%'}; gate >= {100 * TOP2_MIN:.0f}%), differences "
        f"{len(bad)}, near-ties {sum(nt for _, nt in bad)}")
    # ---- R2-4 OOM and exceptions
    n_oom = sum(1 for b in batches if b.get("oom")) + sum(1 for r in errors if "OutOfMemory" in str(r.get("error")))
    res["oom"], res["errors"] = n_oom, len(errors)
    for r in errors[:10]:
        out(f"  error rank {r.get('rank')} task {r.get('task')} arm {r.get('arm')} at {r.get('where')}: {r.get('error')}")
    if n_oom or errors:
        res["fails"].append(f"R2-4 {n_oom} OOM, {len(errors)} exceptions")
    out(f"R2-4 OOM {n_oom}, exceptions {len(errors)} (gate 0 and 0)")
    # ---- R2-5 peak memory
    peak = max([b.get("peak_mb", 0) for b in batches] or [None]) if batches else None
    res["peak_mb"] = peak
    if peak is None or peak > PEAK_MAX_MB:
        res["fails"].append(f"R2-5 peak {peak} MiB > {PEAK_MAX_MB}")
    p8 = max([b.get("peak_mb", 0) for b in batches if b.get("rows", 0) > 4] or [0])
    out(f"R2-5 peak memory {peak} MiB (8-row batches {p8} MiB; gate <= {PEAK_MAX_MB} MiB = 20 GB)")
    # ---- informational
    hits = [b for b in batches if b["sec"] >= b.get("window", 1e9) - 1.0]
    late = [b for b in batches if b["arm"] == "4x4" and b.get("spend", 0) > 1200]
    out(f"  info: {len(hits)} batches ran into their window; {len(late)} 4x4 batches started past 1200 s of task clock "
        f"(version 7 would have skipped them)")
    res["booking_by_ratio"] = booking(ratio)
    res["verdict"] = "PASS" if not res["fails"] else "FAIL"
    res["booking"] = res["booking_by_ratio"] if not res["fails"] else "drop rows8"
    out(f"G-R {res['verdict']}" + ("" if not res["fails"] else ": " + "; ".join(res["fails"])))
    out(f"booking: {res['booking']} (by the ratio alone: {res['booking_by_ratio']})")
    return res


def num(x, d=4):
    return f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x)


def readout_merged(recs, out=print):
    """The MERGED gate block (module docstring). verdict NONE when the records have no merged arms at all."""
    res = {"fails": []}
    planned = any(isinstance(t, list) and len(t) > 1 and "M" in str(t[1])
                  for r in recs if r.get("kind") == "start" for t in (r.get("tasks") or []))
    if not planned and not any(is_merged(r) for r in recs):
        out("MERGED: no merged-LoRA arms in these records (a bench without step 1b)")
        res["verdict"] = "NONE"
        return res
    kind = lambda k: [r for r in recs if r.get("kind") == k]  # noqa: E731
    batches, arms, checks, restores, pins = kind("batch"), kind("arm"), kind("merge_check"), kind("restore"), kind("pin")
    merrs = [r for r in kind("error") if r.get("arm") in MERGED_ARMS + ("merged",) or r.get("where") == "restore"]
    skips = [r for r in kind("skip") if r.get("arm") in MERGED_ARMS]
    out("MERGED (merged-LoRA decode, separate from G-R)")
    for p in pins:
        out(f"  pin rank {p.get('rank')}: {'ok' if p.get('ok') else p.get('why')}; {p.get('sites')} LoRA layers "
            f"{p.get('names')}, copy {p.get('copy_mb')} MiB x {p.get('workers_left')} workers to come, host "
            f"{p.get('mem_avail_mb')} of {p.get('mem_total_mb')} MiB available, pinned {p.get('pinned')}, {p.get('sec')} s")
    if planned and not pins:
        out("  no pin record: merged arms were off (--merged 0) or no worker got past setup")
    done = {(r["task"], r["arm"]): bool(r.get("complete")) for r in arms if r.get("task")}
    sec = lambda t, a: sum(b["sec"] for b in batches if b["task"] == t and b["arm"] == a)  # noqa: E731
    calls = lambda t, a: sum(b["calls"] for b in batches if b["task"] == t and b["arm"] == a)  # noqa: E731
    mism = {c["task"] for c in checks if not c.get("ok")}
    etasks = {r.get("task") for r in merrs}
    tasks = sorted({r["task"] for r in arms if r.get("task")} | {c["task"] for c in checks})
    pos = {}
    for r in checks + skips + [a for a in arms if a["arm"] in MERGED_ARMS]:
        pos.setdefault(r["task"], r.get("mpos"))
    complete = [t for t in tasks if done.get((t, "4x4")) and done.get((t, "4x4m")) and t not in mism and t not in etasks]
    censored = [t for t in tasks if done.get((t, "4x4")) and done.get((t, "4x4m")) is False and t not in mism
                and t not in etasks and any(b.get("cut") for b in batches if b["task"] == t and b["arm"] == "4x4m")
                and sec(t, "4x4") > 0 and sec(t, "4x4m") >= M_RATIO_MAX * sec(t, "4x4")]
    for t in tasks:
        s4, sm, s8m = sec(t, "4x4"), sec(t, "4x4m"), sec(t, "2x8m")
        c = next((c for c in checks if c["task"] == t), None)
        line = (f"  {t} merged {pos.get(t)}: 4x4 {s4:7.1f} s {calls(t, '4x4'):6.0f} calls | 4x4m {sm:7.1f} s "
                f"{calls(t, '4x4m'):6.0f} calls | ratio {(sm / s4 if s4 and sm else float('nan')):.3f}")
        if s8m:
            line += f" | 2x8m {s8m:7.1f} s ({'complete' if done.get((t, '2x8m')) else 'incomplete'})"
        if c:
            line += f" | check {c.get('verdict')} agree {num(c.get('agree'))} rel {num(c.get('rel_first'))}/"                     f"{num(c.get('rel_decode'))}"
        why = [s.get("why") for s in skips if s["task"] == t]
        if why:
            line += f" | skipped: {why}"
        out(line + ("" if t in complete else "  (cut by its budget past the gate ratio: counted at max(its seconds, "
                                              "1.0 x 4x4))" if t in censored else "  (not counted)"))
    # ---- M-1 DFS seconds (complete tasks, plus the cut ones at a pessimistic estimate)
    counted = complete + censored
    S4 = sum(sec(t, "4x4") for t in counted)
    SM = sum(sec(t, "4x4m") for t in complete) + sum(max(sec(t, "4x4m"), sec(t, "4x4")) for t in censored)
    ratio = SM / S4 if S4 > 0 else None
    rc = (sum(sec(t, "4x4m") for t in complete) / sum(sec(t, "4x4") for t in complete)
          if complete and sum(sec(t, "4x4") for t in complete) > 0 else None)
    res["ratio"], res["tasks"], res["censored"], res["ratio_complete"] = ratio, len(counted), len(censored), rc
    if len(counted) < M_MIN_TASKS:
        res["fails"].append(f"data: {len(counted)} tasks counted in M-1 (< {M_MIN_TASKS})")
    if ratio is None or ratio > M_RATIO_MAX:
        res["fails"].append(f"M-1 DFS ratio {ratio if ratio is None else round(ratio, 3)} > {M_RATIO_MAX}")
    out(f"M-1 summed DFS seconds 4x4m / 4x4 = {SM:.1f} / {S4:.1f} = {'n/a' if ratio is None else f'{ratio:.3f}'} on "
        f"{len(counted)} tasks, {len(censored)} of them cut (gate <= {M_RATIO_MAX}); complete tasks alone "
        f"{'n/a' if rc is None else f'{rc:.3f}'}")
    for p in ("first", "last"):
        ts = [t for t in complete if pos.get(t) == p]
        a, b = sum(sec(t, "4x4") for t in ts), sum(sec(t, "4x4m") for t in ts)
        out(f"  position check, merged block {p}: n {len(ts)} complete, ratio {(b / a if a else float('nan')):.3f}")
    # ---- M-2 kgmon top-2 against 4x4
    outs = {}
    for r in recs:
        if r.get("kind") == "output" and r.get("scored") and r.get("task") in complete:
            outs.setdefault((r["task"], r["out"]), {})[r["arm"]] = r
    both = {k: v for k, v in outs.items() if "4x4" in v and "4x4m" in v}
    n_id, bad = 0, []
    for k, v in sorted(both.items()):
        a, b = v["4x4"]["grids"], v["4x4m"]["grids"]
        la, lb = [g["h"] for g in a[:2]], [g["h"] for g in b[:2]]
        if la == lb:
            n_id += 1
            continue
        nt = near_tie(la, lb, {g["h"]: g["kg"] for g in a}, {g["h"]: g["kg"] for g in b},
                      {g["h"]: g["v"] for g in a}, {g["h"]: g["v"] for g in b})
        bad.append((k, nt))
        out(f"  top-2 differ {k[1]}: 4x4 {[(g['h'][:8], g['kg'], g['v']) for g in a[:3]]} | 4x4m "
            f"{[(g['h'][:8], g['kg'], g['v']) for g in b[:3]]} -> {'near-tie' if nt else 'NOT a near-tie'}")
    frac = n_id / len(both) if both else None
    res["top2"] = frac
    if frac is None or frac < M_TOP2_MIN or not all(nt for _, nt in bad):
        res["fails"].append(f"M-2 top-2 identical {n_id}/{len(both)}"
                            + ("" if all(nt for _, nt in bad) else ", a difference that is not a near-tie"))
    out(f"M-2 kgmon top-2 4x4m == 4x4 on {n_id}/{len(both)} outputs ({'n/a' if frac is None else f'{100 * frac:.1f}%'}; "
        f"gate >= {100 * M_TOP2_MIN:.0f}%), differences {len(bad)}, near-ties {sum(nt for _, nt in bad)}")
    # ---- M-3 restore drift
    bad_rest = [r for r in restores if not (r.get("drift") == 0 and r.get("n_bad") == 0 and r.get("placed"))]
    unrestored = []
    for m in [c for c in checks if c.get("verdict") != "COPY_MISMATCH"] + [r for r in merrs if r.get("where") == "merge"]:
        later = [r for r in restores if r.get("rank") == m.get("rank") and r.get("task") == m.get("task")
                 and r.get("t", 0) >= m.get("t", 0)]
        gr_after = [b for b in batches if b.get("rank") == m.get("rank") and b["arm"] not in MERGED_ARMS
                    and b.get("t", 0) > m.get("t", 0)]
        if not later and gr_after:
            unrestored.append(m.get("task"))
    res["drift"] = max([r.get("drift", 0) for r in restores] or [0], key=lambda x: (x != x, x))
    if bad_rest or unrestored:
        res["fails"].append(f"M-3 {len(bad_rest)} restores not bit-identical / not in place, {len(unrestored)} merges "
                            f"not restored before G-R work")
    for r in bad_rest[:5]:
        out(f"  restore rank {r.get('rank')} {r.get('task')}: drift {r.get('drift')}, {r.get('n_bad')} of "
            f"{r.get('n_tensors')} tensors differ {r.get('bad')}, placed {r.get('placed')}")
    out(f"M-3 restores {len(restores)}: max drift {res['drift']}, not bit-identical {len(bad_rest)}, merges without a "
        f"restore before G-R work {len(unrestored)} (gate: drift exactly 0, all in place)")
    # ---- M-4 MERGE_MISMATCH, M-5 exceptions
    res["mismatch"], res["errors"] = len(mism), len(merrs)
    if mism:
        res["fails"].append(f"M-4 {len(mism)} MERGE_MISMATCH")
    for c in checks:
        if not c.get("ok"):
            out(f"  {c.get('verdict')} rank {c.get('rank')} {c.get('task')}: agree {c.get('agree')} (strict "
                f"{c.get('agree_strict')}), rel {c.get('rel_first')} / {c.get('rel_decode')}, first max |d| "
                f"{c.get('first_max_d')}, mean |d| {c.get('first_mean_d')}, adapter effect {c.get('eff_first')}")
    if checks:
        g = lambda k, f: f([c[k] for c in checks if isinstance(c.get(k), (int, float))] or [float("nan")])  # noqa: E731
        out(f"  checks {len(checks)}: agree min {g('agree', min):.4f} (strict {g('agree_strict', min):.4f}, decode rows "
            f"{g('agree_rows', min):.4f}), rel max {g('rel_first', max):.4f} / {g('rel_decode', max):.4f}, first-step "
            f"logits max |d| {g('logit_max_d', max):.4f} mean |d| max {g('logit_mean_d', max):.5f}, log-probs "
            f"max |d| {g('first_max_d', max):.4f} mean |d| max {g('first_mean_d', max):.5f}, adapter effect "
            f"{g('eff_first', min):.4f}-{g('eff_first', max):.4f}, ARC NLL max |d| {g('arc_max_d', max):.4f}, "
            f"B-vs-U argmax agreement {g('bu_agree', min):.4f}, pre-merge drift max {g('pre_drift', max)}")
    out(f"M-4 MERGE_MISMATCH {len(mism)} of {len(checks)} checks (gate 0)")
    for r in merrs[:10]:
        out(f"  error rank {r.get('rank')} task {r.get('task')} arm {r.get('arm')} at {r.get('where')}: {r.get('error')}")
    if merrs:
        res["fails"].append(f"M-5 {len(merrs)} exceptions on the merged path")
    out(f"M-5 exceptions on the merged path {len(merrs)} (gate 0)")
    # ---- informational
    t8 = [t for t in tasks if done.get((t, "2x8m")) and done.get((t, "4x4")) and t not in mism]
    if t8:
        a, b = sum(sec(t, "4x4") for t in t8), sum(sec(t, "2x8m") for t in t8)
        t82 = [t for t in t8 if done.get((t, "2x8"))]
        c, d = sum(sec(t, "2x8") for t in t82), sum(sec(t, "2x8m") for t in t82)
        out(f"  info: 2x8m / 4x4 = {b:.1f} / {a:.1f} = {b / a:.3f} on {len(t8)} tasks; 2x8m / 2x8 = "
            f"{(d / c if c else float('nan')):.3f} on {len(t82)}")
        res["ratio_2x8m"] = b / a if a else None
    else:
        out("  info: no complete 2x8m arm")
    if complete:
        cm4 = sum(calls(t, "4x4") for t in complete)
        cmm = sum(calls(t, "4x4m") for t in complete)
        s4c, smc = sum(sec(t, "4x4") for t in complete), sum(sec(t, "4x4m") for t in complete)
        if cm4 and cmm:
            out(f"  info: per call 4x4m {1000 * smc / cmm:.1f} ms vs 4x4 {1000 * s4c / cm4:.1f} ms; calls 4x4m / 4x4 "
                f"{cmm / cm4:.4f} (1.0 = the same DFS)")
        fold = sum(c.get("merge_sec") or 0.0 for c in checks if c.get("task") in complete)
        rest = sum(r.get("sec") or 0.0 for r in restores if r.get("task") in complete)
        if s4c > 0:
            out(f"  info: fold {fold:.1f} s + restore {rest:.1f} s over {len(complete)} complete tasks; "
                f"(4x4m + fold + restore) / 4x4 = {(smc + fold + rest) / s4c:.3f} (production pays both per task)")
    pk = max([b.get("peak_mb", 0) for b in batches if b["arm"] in MERGED_ARMS] or [0])
    n_oom = sum(1 for b in batches if b["arm"] in MERGED_ARMS and b.get("oom"))
    out(f"  info: merged batches peak {pk} MiB, 2x8m OOM splits {n_oom}, merged-arm skips {len(skips)}")
    out("  n3 (T420, task-weighted solves): merged DFS x0.65 +2.0, x0.75 +1.0, x0.85 +1.0 (scoring x0.87 assumed)")
    res["verdict"] = "PASS" if not res["fails"] else "FAIL"
    out(f"MERGED {res['verdict']}" + ("" if not res["fails"] else ": " + "; ".join(res["fails"])))
    return res


# ------------------------------------------------------------------ selftest on synthetic records
def synth(ratio=0.72, c8c4=1.05, near=(), far=(), oom=False, error=False, peak=17500, incomplete=0, lone=(),
          confident=True):
    """8 tasks (3 with 2 outputs), the bench's record shapes. Per output, 4x4 batches A, B, C, D in version 7's order
    and 2x8 pairs A+D, B+C; 4-row seconds = calls x c4, 8-row seconds = ratio x (A + D), 8-row calls = those
    seconds / (c4 x c8c4)."""
    recs, c4 = [], 0.1
    tasks = [f"t{i}" for i in range(8)]
    for ti, t in enumerate(tasks):
        n_out = 2 if ti in (3, 4, 5) else 1
        order = ["4x4", "2x8"] if ti % 2 == 0 else ["2x8", "4x4"]
        recs.append({"kind": "ttt", "task": t, "sec": 150})
        v7 = []  # (output, letter)
        for o in range(n_out):
            v7 += [(o, "A"), (o, "B")]
        for o in range(n_out):
            v7 += [(o, "C"), (o, "D")]
        spine = 272
        cl = {}
        for i, (o, L) in enumerate(v7):
            width = 1.2 if (confident and L in "AD" and o == 0) else 3.0
            cl[i] = int(spine * width) + 7 * i
            recs.append({"kind": "batch", "task": t, "arm": "4x4", "order": order.index("4x4"), "idx": i, "rows": 4,
                         "ctx": 2600, "calls": cl[i], "prefill": 1, "sec": cl[i] * c4, "window": 540, "spend": 200,
                         "peak_mb": 12000, "beams": 5, "spine": spine, "merged": False, "pair": [i], "oom": False,
                         "cut": False})
        idx = 0
        for o in range(n_out):
            for a, d in (("A", "D"), ("B", "C")):
                i, j = v7.index((o, a)), v7.index((o, d))
                c8 = (ratio / c8c4) * (cl[i] + cl[j])
                recs.append({"kind": "batch", "task": t, "arm": "2x8", "order": order.index("2x8"), "idx": idx, "rows": 8,
                             "ctx": 2600, "calls": c8, "prefill": 1, "sec": ratio * (cl[i] + cl[j]) * c4, "window": 1080,
                             "spend": 200,
                             "peak_mb": peak if (ti == 0 and idx == 0) else 15000, "beams": 9, "spine": spine,
                             "merged": True, "pair": [i, j], "oom": bool(oom and ti == 2 and idx == 0), "cut": False})
                idx += 1
        for k, arm in enumerate(order):
            recs.append({"kind": "arm", "task": t, "arm": arm, "order": k, "complete": ti >= incomplete})
        for o in range(n_out):
            out = f"{t}_{o}"
            base = [{"h": "g1" + out, "kg": 14.5, "v": 15}, {"h": "g2" + out, "kg": 3.2, "v": 4},
                    {"h": "g3" + out, "kg": 0.9, "v": 1}]
            for arm in ("4x4", "2x8"):
                g = [dict(x) for x in base]
                if arm == "2x8" and (t, o) in near:  # rank 2 and 3 within 0.4 in both arms, trade places in 2x8
                    g[1]["kg"], g[2]["kg"] = 2.0, 2.3
                    g[1], g[2] = g[2], g[1]
                if arm == "4x4" and (t, o) in near:
                    g[1]["kg"], g[2]["kg"] = 2.3, 2.0
                if arm == "2x8" and (t, o) in far:
                    g[0], g[1] = g[1], g[0]
                if arm == "2x8" and (t, o) in lone:  # rank 2 is a single-vote grid that 2x8 does not have
                    g = [g[0], {"h": "g4" + out, "kg": 0.95, "v": 1}]
                if arm == "4x4" and (t, o) in lone:
                    g = [g[0], {"h": "g3" + out, "kg": 0.9, "v": 1}]
                recs.append({"kind": "output", "task": t, "out": out, "arm": arm, "scored": True, "n_grids": len(g),
                             "grids": g})
    if error:
        recs.append({"kind": "error", "rank": 1, "task": "t5", "arm": "2x8", "where": "decode",
                     "error": "RuntimeError('boom')"})
    for k, r in enumerate(recs):  # the bench's rank and clock fields (G-R does not read them)
        r.setdefault("rank", 0)
        r.setdefault("t", float(k))
    return recs


def synth_merged(base, ratio=0.75, n_tasks=8, like2x8=(), far=(), drift=0.0, mismatch=(), error=None,
                 unrestored=False, with_2x8m=True, planned=True, merged=True, cut=(), cut_ratio=0.9):
    """Merged-arm records added to synth() records. Task i of the first n_tasks: merged block first (even i) or last,
    a merge_check (MERGE_MISMATCH for tasks in mismatch: no merged arm), 4x4m = its 4x4 batches with seconds x ratio
    and the same calls, 2x8m likewise from 2x8, 4x4m outputs = 4x4's (2x8's for outputs in like2x8, top two swapped
    for outputs in far), then a restore (drift on task 1; none for task 0 when unrestored). Tasks in cut: 4x4m stopped
    by its budget (last batch cut, arm incomplete) after cut_ratio x the 4x4 seconds, no 2x8m."""
    recs = [dict(r) for r in base]
    tasks = sorted({r["task"] for r in base if r.get("kind") == "ttt"})
    if planned:
        recs.append({"kind": "start", "rank": 0, "t": -1.0,
                     "tasks": [[t, "MAB" if i % 2 == 0 else "BAM", None, {}] for i, t in enumerate(tasks)]})
    if not merged:
        return recs
    recs.append({"kind": "pin", "rank": 0, "t": -0.5, "ok": True, "sites": 252, "names": ["q_proj"], "copy_mb": 6944,
                 "workers_left": 1, "mem_total_mb": 192000, "mem_avail_mb": 180000, "pinned": True, "sec": 9.0})
    for i, t in enumerate(tasks[:n_tasks]):
        mpos, t0 = ("first" if i % 2 == 0 else "last"), min(r["t"] for r in base if r.get("task") == t) + 0.1
        ok = t not in mismatch
        recs.append({"kind": "merge_check", "rank": 0, "t": t0, "task": t, "mpos": mpos, "ok": ok,
                     "verdict": "OK" if ok else "MERGE_MISMATCH", "agree": 1.0 if ok else 0.93, "agree_strict": 0.999,
                     "agree_rows": 1.0, "rel_first": 0.02 if ok else 1.01, "rel_decode": 0.03, "logit_max_d": 0.06,
                     "logit_mean_d": 0.002, "first_max_d": 0.06, "first_mean_d": 0.001, "eff_first": 0.05,
                     "arc_max_d": 0.01, "bu_agree": 0.97, "pre_drift": 0.0, "merge_sec": 0.8, "sec": 4.0})
        for arm, src in (("4x4m", "4x4"), ("2x8m", "2x8")) if ok else ():
            if arm == "2x8m" and (not with_2x8m or t in cut):
                continue
            stop = t in cut and arm == "4x4m"
            bs = [b for b in base if b.get("kind") == "batch" and b["task"] == t and b["arm"] == src]
            for k, b in enumerate(bs):
                recs.append(dict(b, arm=arm, sec=b["sec"] * (cut_ratio if stop else ratio), mpos=mpos, t=t0 + 0.01,
                                 cut=stop and k == len(bs) - 1))
            recs.append({"kind": "arm", "rank": 0, "t": t0 + 0.02, "task": t, "arm": arm, "order": int(arm == "2x8m"),
                         "complete": not stop, "mpos": mpos})
        for r in base if ok else ():
            if r.get("kind") == "output" and r["task"] == t and r["arm"] == "4x4":
                k = (t, int(r["out"].rsplit("_", 1)[1]))
                g = [dict(x) for x in r["grids"]]
                if k in like2x8:
                    g = [dict(x) for x in next(y["grids"] for y in base if y.get("kind") == "output" and y["task"] == t
                                               and y["out"] == r["out"] and y["arm"] == "2x8")]
                if k in far:
                    g[0], g[1] = g[1], g[0]
                recs.append(dict(r, arm="4x4m", grids=g, mpos=mpos, t=t0 + 0.03, complete=t not in cut))
        if not (unrestored and i == 0):
            d = drift if i == 1 else 0.0
            recs.append({"kind": "restore", "rank": 0, "t": t0 + 0.04, "task": t, "mpos": mpos, "attempt": 0, "sec": 1.2,
                         "drift": d, "n_bad": int(d != 0), "bad": [["q_proj", d]] if d else [], "n_tensors": 252,
                         "placed": True})
    if error:
        recs.append({"kind": "error", "rank": 0, "t": 1e6, "task": tasks[0], "arm": error[0], "where": error[1],
                     "error": error[2]})
    return recs


def through_files(recs):
    with tempfile.TemporaryDirectory() as td:  # through the file reader, as on real output
        os.makedirs(os.path.join(td, "rows8"))
        with open(os.path.join(td, "rows8", "rows8_r0.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return load(td)


GR_KEYS = ("verdict", "booking", "booking_by_ratio", "ratio", "c8c4", "top2", "oom", "errors", "peak_mb", "fails")


def selftest():
    sink = []
    cases = [
        ("ratio 0.72, c8/c4 1.05, top-2 all equal", dict(), "PASS", "+0.45"),
        ("ratio 0.80", dict(ratio=0.80), "PASS", "+0.25"),
        ("ratio 0.749", dict(ratio=0.749), "PASS", "+0.45"),
        ("ratio 0.821", dict(ratio=0.821), "FAIL", "drop rows8"),
        ("ratio 0.85", dict(ratio=0.85), "FAIL", "drop rows8"),
        ("c8/c4 1.20 (ratio 0.78)", dict(ratio=0.78, c8c4=1.20), "FAIL", "drop rows8"),
        ("1 near-tie difference of 11 outputs (10/11 = 90.9%)", dict(near={("t0", 0)}), "PASS", "+0.45"),
        ("2 near-tie differences (9/11)", dict(near={("t0", 0), ("t3", 1)}), "FAIL", "drop rows8"),
        ("1 difference that is not a near-tie", dict(far={("t1", 0)}), "FAIL", "drop rows8"),
        ("1 single-vote grid missing in 2x8 (near-tie)", dict(lone={("t2", 0)}), "PASS", "+0.45"),
        ("an OOM split", dict(oom=True), "FAIL", "drop rows8"),
        ("an exception", dict(error=True), "FAIL", "drop rows8"),
        ("peak 20480 MiB (20 GiB, above 20 GB)", dict(peak=20480), "FAIL", "drop rows8"),
        ("peak 20001 MiB", dict(peak=20001), "FAIL", "drop rows8"),
        ("peak 20000 MiB (exactly 20 GB)", dict(peak=20000), "PASS", "+0.45"),
        ("3 tasks incomplete (5 complete)", dict(incomplete=3), "FAIL", "drop rows8"),
        ("2 tasks incomplete (6 complete)", dict(incomplete=2), "PASS", "+0.45"),
        ("no confident pair (all pairs used)", dict(confident=False), "PASS", "+0.45"),
    ]
    fails = []
    for name, kw, verdict, book in cases:
        with tempfile.TemporaryDirectory() as td:  # through the file reader, as on real output
            os.makedirs(os.path.join(td, "rows8"))
            with open(os.path.join(td, "rows8", "rows8_r0.jsonl"), "w", encoding="utf-8") as f:
                for r in synth(**kw):
                    f.write(json.dumps(r) + "\n")
            res = readout(load(td), out=sink.append)
        ok = res["verdict"] == verdict and res["booking"] == book
        print(("PASS " if ok else "FAIL ") + f"{name}: {res['verdict']} {res['booking']} ratio "
              f"{res['ratio'] if res['ratio'] is None else round(res['ratio'], 3)} c8/c4 "
              f"{res['c8c4'] if res['c8c4'] is None else round(res['c8c4'], 3)} top-2 "
              f"{res['top2'] if res['top2'] is None else round(res['top2'], 3)}" + ("" if ok else f" {res['fails']}"))
        if not ok:
            fails.append(name)
    ok = (booking(0.75), booking(0.7501), booking(0.82), booking(0.8201), booking(None)) == \
        ("+0.45", "+0.25", "+0.25", "drop rows8", "drop rows8")
    print(("PASS " if ok else "FAIL ") + "booking edges 0.75 / 0.7501 / 0.82 / 0.8201 / none")
    if not ok:
        fails.append("booking edges")
    # G-R does not change when the merged arms' records are added: every G-R case above, with merged arms on all
    # tasks, and with a merged-arm exception, a merged-arm OOM, a merge failure or a MERGE_MISMATCH
    diff = []
    for name, kw, _, _ in cases:
        base = readout(through_files(synth(**kw)), out=sink.append)
        for mk in (dict(), dict(error=("4x4m", "decode", "RuntimeError('boom')")),
                   dict(error=("2x8m", "decode", "OutOfMemoryError('CUDA out of memory')")),
                   dict(error=("merged", "merge", "AssertionError('no LoRA layers')")), dict(mismatch={"t2"}),
                   dict(cut={"t1", "t3"}, ratio=1.0)):
            res = readout(through_files(synth_merged(synth(**kw), **mk)), out=sink.append)
            if any(res[k] != base[k] for k in GR_KEYS):
                diff.append((name, sorted(mk)))
    print(("PASS " if not diff else "FAIL ") + f"G-R identical with the merged records added ({len(cases)} cases x 6)"
          + ("" if not diff else f" {diff[:3]}"))
    if diff:
        fails.append("G-R isolation")
    # (name, synth() args, synth_merged() args, verdict, the failed items, an extra check on the result)
    mcases = [
        ("merged: ratio 0.75 on 8 tasks, top-2 identical, drift 0", {}, dict(), "PASS", set(),
         lambda r: r["tasks"] == 8 and r["censored"] == 0 and abs(r["ratio"] - 0.75) < 1e-9),
        ("merged: ratio 0.85 exactly", {}, dict(ratio=0.85), "PASS", set(), None),
        ("merged: ratio 0.851", {}, dict(ratio=0.851), "FAIL", {"M-1"}, None),
        ("merged: ratio 1.0 (no speed-up)", {}, dict(ratio=1.0), "FAIL", {"M-1"}, None),
        ("merged: 1 near-tie difference of 11 outputs", dict(near={("t0", 0)}), dict(like2x8={("t0", 0)}), "PASS",
         set(), lambda r: abs(r["top2"] - 10 / 11) < 1e-9),
        ("merged: 2 near-tie differences (9/11)", dict(near={("t0", 0), ("t3", 1)}),
         dict(like2x8={("t0", 0), ("t3", 1)}), "FAIL", {"M-2"}, None),
        ("merged: 1 difference that is not a near-tie", {}, dict(far={("t1", 0)}), "FAIL", {"M-2"}, None),
        ("merged: restore drift 2^-8 on one task", {}, dict(drift=2 ** -8), "FAIL", {"M-3"}, None),
        ("merged: restore drift NaN", {}, dict(drift=float("nan")), "FAIL", {"M-3"}, None),
        ("merged: a merge not restored before G-R work", {}, dict(unrestored=True), "FAIL", {"M-3"}, None),
        ("merged: a MERGE_MISMATCH", {}, dict(mismatch={"t2"}), "FAIL", {"M-4"}, lambda r: r["tasks"] == 7),
        ("merged: a merged-arm exception", {}, dict(error=("4x4m", "decode", "RuntimeError('boom')")), "FAIL",
         {"M-5"}, lambda r: r["tasks"] == 7),
        ("merged: a merged-arm OOM", {}, dict(error=("2x8m", "decode", "OutOfMemoryError('CUDA')")), "FAIL",
         {"M-5"}, None),
        ("merged: a restore exception", {}, dict(error=(None, "restore", "RuntimeError('copy')")), "FAIL", {"M-5"},
         None),
        ("merged: 4 tasks", {}, dict(n_tasks=4), "PASS", set(), lambda r: r["tasks"] == 4),
        ("merged: 3 tasks (data minimum)", {}, dict(n_tasks=3), "PASS", set(), lambda r: r["tasks"] == 3),
        ("merged: 2 tasks (insufficient data)", {}, dict(n_tasks=2), "FAIL", {"data"}, None),
        ("merged: no 2x8m arm", {}, dict(with_2x8m=False), "PASS", set(), lambda r: "ratio_2x8m" not in r),
        ("merged: 1 task cut by its budget at 0.9 x 4x4: counted at 1.0", {}, dict(cut={"t1"}), "PASS", set(),
         lambda r: r["tasks"] == 8 and r["censored"] == 1 and 0.75 < r["ratio"] < 0.85),
        ("merged: 3 slow tasks cut at 0.9, the rest at 0.80: FAIL (the complete ones alone would pass)", {},
         dict(ratio=0.80, cut={"t1", "t3", "t5"}), "FAIL", {"M-1"},
         lambda r: r["censored"] == 3 and r["ratio"] > 0.85 and abs(r["ratio_complete"] - 0.80) < 1e-9),
        ("merged: a task cut early (0.5 x 4x4) is not counted", {}, dict(cut={"t1"}, cut_ratio=0.5), "PASS", set(),
         lambda r: r["tasks"] == 7 and r["censored"] == 0),
        ("merged: cut tasks count toward the data minimum", {}, dict(n_tasks=3, cut={"t1"}), "PASS", set(),
         lambda r: r["tasks"] == 3 and r["censored"] == 1),
        ("merged: planned, no merged arm ran (pin failed or --merged 0)", {}, dict(merged=False), "FAIL",
         {"data", "M-1", "M-2"}, None),
        ("merged: step 1 records (nothing planned)", {}, dict(merged=False, planned=False), "NONE", set(), None),
    ]
    for name, gkw, mkw, verdict, items, extra in mcases:
        res = readout_merged(through_files(synth_merged(synth(**gkw), **mkw)), out=sink.append)
        got = {f.split()[0].rstrip(":") for f in res["fails"]}
        ok = res["verdict"] == verdict and got == items and (extra is None or bool(extra(res)))
        print(("PASS " if ok else "FAIL ") + f"{name}: {res['verdict']} {sorted(got)} ratio "
              f"{res.get('ratio') if res.get('ratio') is None else round(res['ratio'], 3)} top-2 {res.get('top2')}"
              + ("" if ok else f" {res['fails']}"))
        if not ok:
            fails.append(name)
    gr = readout(through_files(synth_merged(synth(), error=(None, "restore", "RuntimeError('copy')"))), out=sink.append)
    ok = gr["verdict"] == "FAIL" and gr["errors"] == 1
    print(("PASS " if ok else "FAIL ") + "a restore exception also fails G-R (it touches the G-R weights)")
    if not ok:
        fails.append("restore error in G-R")
    print("SELFTEST", "ALL PASS" if not fails else f"FAILED: {fails}")
    return not fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.dir:
        ap.error("give the downloaded output dir, or --selftest")
    recs = load(a.dir)
    print(f"{len(recs)} records from {a.dir}")
    verdict = readout(recs)["verdict"]
    print()
    readout_merged(recs)  # its own verdict line; the exit code stays G-R's
    sys.exit(0 if verdict == "PASS" else 1)
