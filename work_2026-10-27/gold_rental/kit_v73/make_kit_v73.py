"""Stage the v7.3 real-engine rehearsal kit in this directory, so /workspace/kit_v73 on the rented box is a plain copy.

  python make_kit_v73.py

Copies (sources in the repo; their sha256 go to MANIFEST.sha256 and build_info.json):
  qwen_phase.py                      <- work_2026-10-07/hybrid/qwen_phase.py (the CURRENT file, byte for byte)
  thinking_budget_state_patched.py   <- work_2026-10-27/forge/outside-in/ (sha TB_PATCHED_SHA 3e93158a...)
  ev2_ch.json, ev2_sol.json, nvarc_submission.json  <- work_2026-10-07/hybrid/rehearsal/ (the v8 tests' eval2 inputs)
  route_feats_eval2.json             <- work_2026-10-07/qwen38/ (NVARC's top votes per output -> make_dumps.py)
  setup.sh                           <- work_2026-10-27/gold_rental/kit/setup.sh (vLLM 0.27.1 venv + Qwen3.8-27B-FP8)
Builds (scratch copies of build_hybrid.py + v3_push in a temp dir; hybrid_nb/ is NOT touched), with T_SWITCH_MIN=420
MAX_BATCHED=0 as the Saturday runbook:
  v7.3 = + ROUTE_ORDER=r1 INLINE_COMMIT=1  -> commit_extra_v73.txt: the run cell's commit-mode qwen_extra string
  v7   = no ROUTE_ORDER / INLINE_COMMIT     -> commit_extra_v7.txt (R3's 'default flags')
and checks that the v7.3 notebook's qwen_phase.py cell is this kit's qwen_phase.py byte for byte. The kit's own scripts
(rehearse_qp.py, run_v73.sh, start_v73.sh, self_guard.py, make_dumps.py, rehearsal_readout.py) are written by hand;
MANIFEST.sha256 covers every kit file (start_v73.sh checks it with sha256sum -c before anything runs).
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
W07, W27 = os.path.join(ROOT, "work_2026-10-07"), os.path.join(ROOT, "work_2026-10-27")
HY = os.path.join(W07, "hybrid")
COPY = {"qwen_phase.py": os.path.join(HY, "qwen_phase.py"),
        "thinking_budget_state_patched.py": os.path.join(W27, "forge", "outside-in", "thinking_budget_state_patched.py"),
        "ev2_ch.json": os.path.join(HY, "rehearsal", "ev2_ch.json"),
        "ev2_sol.json": os.path.join(HY, "rehearsal", "ev2_sol.json"),
        "nvarc_submission.json": os.path.join(HY, "rehearsal", "nvarc_submission.json"),
        "route_feats_eval2.json": os.path.join(W07, "qwen38", "route_feats_eval2.json"),
        "setup.sh": os.path.join(W27, "gold_rental", "kit", "setup.sh")}
SCRIPTS = ["rehearse_qp.py", "run_v73.sh", "start_v73.sh", "self_guard.py", "make_dumps.py", "rehearsal_readout.py",
           "make_kit_v73.py"]
TB_PATCHED_SHA = "3e93158af60ff646a5083a68400347e32ac61b4c5f9e3af91386b8077efcdbf0"
COMMIT_RE = re.compile(r'qwen_end, qwen_extra = min\(global_end_time - 600, time\.time\(\) \+ 40 \* 60\), "([^"]*)"')
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731


def build(td, **flags):
    """scratch build_hybrid.py run -> (notebook bytes, commit qwen_extra, qwen_phase cell text)"""
    env = {k: v for k, v in os.environ.items()
           if k not in ("HARNESS", "ROWS8", "ROUTE_ORDER", "PREFIX_CACHE", "FP8CFG", "INLINE_COMMIT", "TB_SRC")}
    env.update(T_SWITCH_MIN="420", MAX_BATCHED="0", TB_SRC=COPY["thinking_budget_state_patched.py"], **flags)
    hd = os.path.join(td, "w", "hybrid")
    p = os.path.join(hd, "hybrid_nb", "arc-agi2-hybrid-v4.ipynb")
    if os.path.exists(p):
        os.remove(p)
    r = subprocess.run([sys.executable, os.path.join(hd, "build_hybrid.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and os.path.exists(p), (flags, r.stdout[-500:], r.stderr[-1500:])
    nb = open(p, "rb").read()
    cells = json.loads(nb)["cells"]
    run = src(cells[-1])
    m = COMMIT_RE.findall(run)
    assert len(m) == 1, ("commit qwen_extra", flags, len(m))
    qcell = next(src(c) for c in cells if src(c).startswith("%%writefile qwen_phase.py\n"))
    return nb, m[0], qcell[len("%%writefile qwen_phase.py\n"):], r.stdout.strip()


def main():
    for name, s in COPY.items():
        shutil.copyfile(s, os.path.join(HERE, name))
    assert sha(os.path.join(HERE, "thinking_budget_state_patched.py")) == TB_PATCHED_SHA
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        shutil.copytree(os.path.join(W07, "v3_push"), os.path.join(td, "w", "v3_push"))
        os.makedirs(os.path.join(td, "w", "hybrid"))
        shutil.copy(os.path.join(HY, "build_hybrid.py"), os.path.join(td, "w", "hybrid"))
        shutil.copy(COPY["qwen_phase.py"], os.path.join(td, "w", "hybrid", "qwen_phase.py"))
        nb73, x73, qcell, out73 = build(td, ROUTE_ORDER="r1", INLINE_COMMIT="1")
        nb7, x7, _, out7 = build(td)
    qp = open(os.path.join(HERE, "qwen_phase.py"), encoding="utf-8").read()
    assert qcell == qp, "the v7.3 notebook's qwen_phase.py cell differs from the kit's qwen_phase.py"
    assert "--inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py" in x73 and "--route-order r1" in x73
    assert "--inline-commit" not in x7 and "--route-order" not in x7 and "--max-outputs 24" in x7
    assert x73.replace(" --route-order r1 --inline-commit --tb-patch /kaggle/working/thinking_budget_state_patched.py",
                       "").strip() == x7.strip(), (x73, x7)
    for name, x in (("commit_extra_v73.txt", x73), ("commit_extra_v7.txt", x7)):
        with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(x + "\n")
    info = {"qwen_phase_sha256": sha(COPY["qwen_phase.py"]), "tb_patched_sha256": TB_PATCHED_SHA,
            "build_v73": {"flags": "T_SWITCH_MIN=420 MAX_BATCHED=0 ROUTE_ORDER=r1 INLINE_COMMIT=1",
                          "notebook_sha256": hashlib.sha256(nb73).hexdigest(), "commit_extra": x73, "stdout": out73},
            "build_v7flags": {"flags": "T_SWITCH_MIN=420 MAX_BATCHED=0", "notebook_sha256": hashlib.sha256(nb7).hexdigest(),
                              "commit_extra": x7, "stdout": out7},
            "sources": {n: os.path.relpath(s, ROOT).replace("\\", "/") for n, s in COPY.items()}}
    with open(os.path.join(HERE, "build_info.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=1)
        f.write("\n")
    kit = SCRIPTS + list(COPY) + ["commit_extra_v73.txt", "commit_extra_v7.txt", "build_info.json"]
    missing = [n for n in kit if not os.path.exists(os.path.join(HERE, n))]
    assert not missing, f"kit files missing: {missing}"
    with open(os.path.join(HERE, "MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        for name in kit:
            f.write(f"{sha(os.path.join(HERE, name))}  {name}\n")
    print("kit staged:", len(kit), "files + MANIFEST.sha256; qwen_phase.py", info["qwen_phase_sha256"])
    print("v7.3 commit qwen_extra:", x73)
    print("v7   commit qwen_extra:", x7)


if __name__ == "__main__":
    main()
