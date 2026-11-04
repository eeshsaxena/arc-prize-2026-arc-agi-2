#!/usr/bin/env python3
"""Read out a v6 (or v5) hybrid commit run: pass criteria, the A1 mechanics check, and the --max-num-batched-tokens
8192 A/B, from the kernel output files only. CPU, read-only, no Kaggle calls.

  python v6_commit_readout.py <commit_dir> [--baseline <v5 commit dir>] [--max-batched-expected 8192]

<commit_dir> holds what `kaggle kernels output` downloads: the notebook log (<slug>.log, a JSON list), vllm_server.log
and qwen_records.jsonl. The baseline defaults to work_2026-10-23/v4b_v5_commit (the commit-tested v5).

Why not the final 'N tok/s' line (v5 criterion 5, the plan's '>= 330 tok/s' for 8192): the v6 commit runs
--abort-at 6144. All 24 traces start together and reach 6144 tokens at about the same time, most are cut there and
the blank ones get one bunched forced-commit prefill wave, and nothing refills the freed slots (--max-outputs 24).
That is a different workload from v5's, so toks/span measures A1, not 8192 (review 2026-10-24). The criteria below
use only metrics A1 does not touch, read from vllm_server.log's 10-s stats windows:
  decode   median 'Avg generation throughput' over the windows with Running = max-num-seqs, Waiting 0 and no prefill,
           before the first abort/commit wave, against the SAME window indices of the baseline (v5: about 445-595,
           median about 480 over windows 8-74; decode speed falls as contexts grow, so equal indices matter)
  prefill  median 'Avg prompt throughput' over the windows with prefill after that plateau (the abort-commit wave
           in v6, the forced-commit wave in v5: 1.6-1.76K tok/s), plus the probe window and the admission wave
  KV pool  'GPU KV cache size' (v5 1,231,485); with 8192 it may dip because profiling runs at 8192 tokens
8192 is adopted only if KV >= 1.15M, prefill median >= 2.7K tok/s and decode >= 0.95x baseline. A KV below 1.15M
with the flag set means "rebuild with MAX_BATCHED=0" (server command byte-identical to the commit-tested v5), not a
v6 failure.

A1 mechanics, server side (no Kaggle run has cancelled a stream before v6): every abort must free its slot. Because
--max-num-seqs equals the client concurrency, a request vLLM keeps decoding after the client disconnected shows up as
Running + Waiting > max-num-seqs, and as server-generated tokens (sum of 'Avg generation throughput' x 10 s) well
above the client's completion-token total (v4 and v5: ratio 1.000 and 1.001). If either fails, the disconnect
mechanism (A1 and the deadline sweep) is broken on this stack and A1 must stay off.
"""
import argparse, ast, glob, json, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = re.compile(r"(\d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine \d+: Avg prompt throughput: ([\d.]+) tokens/s, "
                 r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
                 r"GPU KV cache usage: ([\d.]+)%")
STATS_INTERVAL = 10.0  # vLLM's default stats-log interval (v4/v5: windows exactly 10 s apart)


def read_notebook_log(d, path=None):
    cands = [path] if path else [p for p in sorted(glob.glob(os.path.join(d, "*.log")))
                                 if os.path.basename(p) != "vllm_server.log"]
    for p in cands:
        try:
            L = json.load(open(p, encoding="utf-8", errors="ignore"))
            if isinstance(L, list) and L and isinstance(L[0], dict) and "data" in L[0]:
                return [(float(e.get("time", 0)), e["data"]) for e in L], p
        except Exception:
            pass
    for p in cands:  # plain-text log
        try:
            return [(0.0, l) for l in open(p, encoding="utf-8", errors="ignore")], p
        except Exception:
            pass
    return [], None


def windows(server_log):
    W = []
    for l in open(server_log, encoding="utf-8", errors="ignore"):
        m = WIN.search(l)
        if m:
            W.append(dict(t=m.group(1), prompt=float(m.group(2)), gen=float(m.group(3)), run=int(m.group(4)),
                          wait=int(m.group(5)), kv=float(m.group(6))))
    return W


def server_facts(server_log):
    f = {"args": {}, "kv": None, "conc": None, "fs": None, "load_s": None, "mnbt_warn": None}
    for l in open(server_log, encoding="utf-8", errors="ignore"):
        if "non-default args:" in l and not f["args"]:
            try:
                f["args"] = ast.literal_eval(l.split("non-default args:", 1)[1].strip())
            except Exception:
                pass
        m = re.search(r"GPU KV cache size: ([\d,]+) tokens", l)
        if m and f["kv"] is None:
            f["kv"] = int(m.group(1).replace(",", ""))
        m = re.search(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", l)
        if m and f["conc"] is None:
            f["conc"] = float(m.group(2))
        m = re.search(r"Filesystem type for checkpoints: (\S+)\. Checkpoint size: ([\d.]+) GiB", l)
        if m and f["fs"] is None:
            f["fs"] = m.group(1)
        m = re.search(r"Loading weights took ([\d.]+) seconds", l)
        if m and f["load_s"] is None:  # the first one is the main model (the MTP drafter follows in < 1 s)
            f["load_s"] = float(m.group(1))
        m = re.search(r"max_num_scheduled_tokens is set to (\d+)", l)
        if m and f["mnbt_warn"] is None:
            f["mnbt_warn"] = int(m.group(1))
    return f


def segment(W, nseq):
    """-> (probe, admission, plateau, wave, i0) window indices.
    plateau = from the first pure-decode window at full concurrency (Running == nseq, Waiting 0, no prefill) up to the
    first window with prefill after it (the first abort's forced commit in v6, the forced-commit wave in v5), keeping
    only full pure-decode windows (a trace that finishes naturally early leaves gaps, it does not end the plateau);
    wave = every later window with prefill; i0 = the plateau's first index (the decode comparison aligns on it)."""
    full = lambda w: w["run"] == nseq and w["wait"] == 0 and w["prompt"] == 0.0  # noqa: E731
    i0 = next((i for i, w in enumerate(W) if full(w)), None)
    if i0 is None:
        return [], list(range(len(W))), [], [], None
    j = next((i for i in range(i0, len(W)) if W[i]["prompt"] > 0), len(W))
    first_multi = next((i for i, w in enumerate(W) if w["run"] >= 2), i0)
    probe = [i for i in range(first_multi) if W[i]["prompt"] > 0]
    admission = list(range(first_multi, i0))
    wave = [i for i in range(j, len(W)) if W[i]["prompt"] > 0]
    return probe, admission, [i for i in range(i0, j) if full(W[i])], wave, i0


def med(x):
    return statistics.median(x) if x else None


def analyse(d, log_path=None):
    nb, nb_path = read_notebook_log(d, log_path)
    text = "".join(x for _, x in nb)
    srv = os.path.join(d, "vllm_server.log")
    W = windows(srv) if os.path.exists(srv) else []
    F = server_facts(srv) if os.path.exists(srv) else {"args": {}}
    nseq = int(F["args"].get("max_num_seqs", 24))
    probe, adm, plat, wave, i0 = segment(W, nseq)
    recs = []
    rp = os.path.join(d, "qwen_records.jsonl")
    if os.path.exists(rp):
        recs = [json.loads(l) for l in open(rp, encoding="utf-8") if l.strip()]
    R = dict(dir=d, nb=nb_path, W=W, F=F, nseq=nseq, probe=probe, adm=adm, plat=plat, wave=wave, i0=i0, recs=recs,
             text=text)
    m = re.search(r"commit eval: NVARC only ([\d.]+) -> hybrid ([\d.]+)", text)
    R["eval"] = (float(m.group(1)), float(m.group(2))) if m else None
    m = re.search(r"Pass-A-only score: ([\d.]+)", text)
    R["nvarc_debug"] = float(m.group(1)) if m else None
    m = re.search(r"final merge: (\d+) Qwen answers, (\d+) attempts changed, (\d+) records, admitted (\d+)/(\d+)"
                  r"(?:, aborted (\d+))?; (\d+) completion tokens in ([\d.]+) min = (\d+) tok/s", text)
    R["final"] = None if not m else dict(answers=int(m.group(1)), changed=int(m.group(2)), records=int(m.group(3)),
                                         admitted=int(m.group(4)), queued=int(m.group(5)),
                                         aborted=None if m.group(6) is None else int(m.group(6)),
                                         toks=int(m.group(7)), minutes=float(m.group(8)), tps=int(m.group(9)))
    m = re.search(r"PROBE_STAGE2 (OK|FAIL)(?:[^\n]*?answer (\d+) tokens)?", text)
    R["probe_line"] = (m.group(1), int(m.group(2)) if m.group(2) else 0) if m else None
    tw = {k: next((t for t, x in nb if k in x), None) for k in ("GPU memory used before server start", "server up")}
    R["server_up_s"] = (tw["server up"] - tw["GPU memory used before server start"]) \
        if tw["server up"] is not None and tw["GPU memory used before server start"] is not None else None
    m = re.search(r"\[storage\][^\n]*", text)
    R["storage"] = m.group(0) if m else None
    R["gen_server"] = sum(w["gen"] for w in W) * STATS_INTERVAL
    return R


def verdicts(R, B, mb_expected):
    """-> list of (status, name, detail); status in PASS / FAIL / WARN / INFO."""
    out = []
    add = lambda s, n, d="": out.append((s, n, d))  # noqa: E731
    recs, fin, F = R["recs"], R["final"], R["F"]
    # ---- the v5 criteria, restated for v6 (review 2026-10-24)
    if R["nvarc_debug"] is not None:
        add("PASS" if R["nvarc_debug"] == 2.5 else "WARN", "1a NVARC debug score 2.5/4", f"{R['nvarc_debug']}")
    else:
        add("FAIL", "1a NVARC debug score 2.5/4", "no 'Pass-A-only score' line")
    if R["eval"]:
        nv, hy = R["eval"]
        add("PASS" if hy >= nv else "FAIL", "1b commit eval hybrid >= NVARC-only (v6 form of 'hybrid >= 4')", f"NVARC {nv:g} -> hybrid {hy:g}")
    else:
        add("FAIL", "1b commit eval hybrid >= NVARC-only", "no 'commit eval' line")
    su = R["server_up_s"]
    add("PASS" if su is not None and su <= 600 else "FAIL", "2a server up within 10 min", "?" if su is None else f"{su:.0f} s")
    kv, conc = F.get("kv"), F.get("conc")
    mb = F.get("args", {}).get("max_num_batched_tokens", 0)
    if kv is None:
        add("FAIL", "2b GPU KV cache size >= 1.15M tokens", "no KV line")
    elif kv >= 1_150_000:
        add("PASS", "2b GPU KV cache size >= 1.15M tokens", f"{kv:,} (baseline {B['F'].get('kv') or 0:,})")
    elif mb:
        add("WARN", "2b GPU KV cache size >= 1.15M tokens", f"{kv:,} with --max-num-batched-tokens {mb}: reject 8192, "
            f"rebuild with MAX_BATCHED=0 (not a v6 failure)")
    else:
        add("FAIL", "2b GPU KV cache size >= 1.15M tokens", f"{kv:,} without the 8192 flag")
    add("PASS" if conc and conc >= 14.0 else "FAIL", "2c max concurrency at 81,920 tokens >= 14x", f"{conc}x")
    n_err = sum(1 for r in recs if "error" in r)
    want_n = fin["admitted"] if fin else 24
    add("PASS" if len(recs) == want_n == 24 and not n_err else "FAIL", "3 24/24 records, no error fields (v6 form of '24/24 parsed')",
        f"{len(recs)} records, {n_err} with errors, {sum(1 for r in recs if r.get('parsed'))} parsed")
    pl = R["probe_line"]
    add("PASS" if pl and pl[0] == "OK" else "FAIL", "4 PROBE_STAGE2 OK", f"{pl}")
    if fin:
        add("INFO", "5 final-line throughput (NOT a criterion for v6: A1 changes the workload)",
            f"{fin['toks']} tokens in {fin['minutes']} min = {fin['tps']} tok/s (baseline "
            f"{B['final']['tps'] if B.get('final') else '?'})")
    else:
        add("FAIL", "5 final merge line present", "no 'final merge' line")
    # ---- A1 mechanics
    ab = [r for r in recs if r.get("mode") == "aborted"]
    add("PASS" if ab else "FAIL", "6a at least 1 'aborted' record (commit runs --abort-at 6144)",
        f"{len(ab)} aborted: " + ", ".join(f"{r['key']}(v{r.get('votes')},{r.get('stage1')}t)" for r in ab[:8]))
    if fin and fin["aborted"] is not None:
        add("PASS" if fin["aborted"] == len(ab) else "FAIL", "6b final line 'aborted N' == aborted records", f"{fin['aborted']} vs {len(ab)}")
    elif fin:
        add("INFO", "6b final line has no 'aborted N' (a v5 log)")
    bad_fin = [r["key"] for r in ab if r.get("finish") != "a1_abort"]
    if ab:
        add("PASS" if not bad_fin else "FAIL", "6c aborted records carry finish 'a1_abort'", f"{bad_fin}")
    blank_ab = [r for r in ab if r.get("votes", 0) == 0]
    if blank_ab:
        add("PASS" if all("stage2" in r for r in blank_ab) else "WARN", "6d blank aborts got their cheap forced commit",
            f"{sum(1 for r in blank_ab if r.get('parsed'))}/{len(blank_ab)} parsed")
    W, n = R["W"], R["nseq"]
    over = [i + 1 for i, w in enumerate(W) if w["run"] + w["wait"] > n]
    add("PASS" if len(over) <= 1 else "FAIL", f"7a no zombie requests: Running + Waiting <= {n} in every stats window (1 transient allowed)",
        f"{len(over)} windows over: {over[:8]}")
    client = (fin["toks"] if fin else sum(r.get("stage1", 0) + r.get("stage2", 0) for r in recs)) + (pl[1] if pl else 0)
    ratio = R["gen_server"] / client if client else None
    add("PASS" if ratio and 0.9 <= ratio <= 1.10 else "FAIL",
        "7b server-generated tokens within 10% of the client's (aborted requests stop decoding)",
        f"server {R['gen_server']:.0f} vs client {client} (+probe) = {ratio:.3f}" if ratio else "?")
    # ---- storage insurance
    st = R["storage"]
    if not st:
        add("FAIL", "8a [storage] line present", "missing")
    else:
        add("PASS", "8a [storage] line present", st[:300])
        used = st.rstrip().endswith("-> /tmp/qwen")
        fs, ls = F.get("fs"), F.get("load_s")
        if used:
            add("PASS" if fs and fs.upper() not in ("NFS", "NFS4", "LUSTRE") else "WARN",
                "8b copy used: vLLM loaded from local disk", f"Filesystem type for checkpoints: {fs}")
            add("PASS" if ls is not None and ls <= 70 else "WARN", "8c 'Loading weights took' not much worse than v5's 34.9 s (<= 70 s)", f"{ls} s")
        else:
            add("WARN", "8b copy NOT used in this commit: the /tmp/qwen path stays untested before the hidden run", st[-120:])
    # ---- the 8192 A/B
    bW = B["W"]
    pl_idx = R["plat"]
    # decode: the same windows counted from each run's plateau start (equal decode time, so equal context lengths)
    off = {i - R["i0"]: W[i]["gen"] for i in pl_idx}
    boff = {i - B["i0"]: bW[i]["gen"] for i in B["plat"]}
    common = sorted(set(off) & set(boff))
    d_med, b_med = med([off[k] for k in common]), med([boff[k] for k in common])
    bdec = list(boff.values())
    pw = [W[i]["prompt"] for i in R["wave"]]
    bpw = [bW[i]["prompt"] for i in B["wave"]]
    add("INFO", "9a decode windows (pure decode at full concurrency, before the first abort/commit wave)",
        f"{len(off)} windows {pl_idx[0] + 1 if pl_idx else '-'}-{pl_idx[-1] + 1 if pl_idx else '-'}; on the {len(common)} "
        f"plateau offsets both runs have: median {d_med if d_med is None else round(d_med, 1)} tok/s vs baseline "
        f"{b_med if b_med is None else round(b_med, 1)} (baseline plateau: {len(bdec)} windows, "
        f"{min(bdec) if bdec else '-'}-{max(bdec) if bdec else '-'}, median {med(bdec)})")
    add("INFO", "9b prefill: probe / admission wave / abort-commit wave",
        f"probe max {max((W[i]['prompt'] for i in R['probe']), default=None)} (baseline "
        f"{max((bW[i]['prompt'] for i in B['probe']), default=None)}); admission max "
        f"{max((W[i]['prompt'] for i in R['adm']), default=None)} (baseline {max((bW[i]['prompt'] for i in B['adm']), default=None)}); "
        f"wave {len(pw)} windows median {med(pw)} max {max(pw, default=None)} (baseline {len(bpw)} windows median {med(bpw)}, "
        f"max {max(bpw, default=None)})")
    add("INFO", "9c scheduler", f"--max-num-batched-tokens {mb or 'default'} (expected {mb_expected}); "
        f"'max_num_scheduled_tokens is set to {F.get('mnbt_warn')}' warning" if F.get("mnbt_warn") else
        f"--max-num-batched-tokens {mb or 'default'} (expected {mb_expected}); no max_num_scheduled_tokens warning")
    if mb_expected and mb != mb_expected:
        add("FAIL", "9d server ran with the expected --max-num-batched-tokens", f"{mb} vs {mb_expected}")
    reasons = []
    if not mb:
        verdict = "N/A (flag not set in this run)"
    elif kv is None or not pw or d_med is None or b_med is None:
        verdict = "UNDECIDED (missing KV line, prefill wave or decode plateau)"
    else:
        if kv < 1_150_000:
            reasons.append(f"KV {kv:,} < 1.15M")
        if med(pw) < 2700:
            reasons.append(f"wave prefill median {med(pw):.0f} < 2.7K tok/s")
        if d_med < 0.95 * b_med:
            reasons.append(f"decode {d_med:.0f} < 0.95 x baseline {b_med:.0f}")
        verdict = "ADOPT 8192" if not reasons else "REJECT 8192 -> rebuild with MAX_BATCHED=0 (" + "; ".join(reasons) + ")"
    add("INFO", "VERDICT --max-num-batched-tokens 8192", verdict)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("commit_dir")
    ap.add_argument("--baseline", default=os.path.join(HERE, "v4b_v5_commit"))
    ap.add_argument("--log", default=None, help="notebook log path (default: the *.log in commit_dir)")
    ap.add_argument("--max-batched-expected", type=int, default=8192, help="0 = do not check the flag")
    a = ap.parse_args(argv)
    R, B = analyse(a.commit_dir, a.log), analyse(a.baseline)
    V = verdicts(R, B, a.max_batched_expected)
    print(f"commit dir {a.commit_dir} (log {R['nb']}), baseline {a.baseline}; {len(R['W'])} stats windows, "
          f"{len(R['recs'])} records")
    for s, n, d in V:
        print(f"{s:4}  {n}" + (f" :: {d}" if d else ""))
    nf = sum(1 for s, _, _ in V if s == "FAIL")
    print(f"=> {'PASS' if not nf else 'FAIL'}: {nf} failed, {sum(1 for s, _, _ in V if s == 'WARN')} warnings")
    return V


if __name__ == "__main__":
    V = main()
    sys.exit(1 if any(s == "FAIL" for s, _, _ in V) else 0)
