"""Build the R2 rows8 bench kernel (eeshsaxena/arc-rows8-bench): a private GPU script on Kaggle 4x L4, no internet,
with the docker image, kernel / model / competition sources of the v4b submission kernel (hybrid_nb_b, in that order),
so NVARC's model and the unsloth flash patch are reachable exactly as in version 7. Commit run only, no submission.

  python build_kernel.py [--hard-min 88] [--no-merged] [--gpus 4]
      -> rows8_bench.py + kernel-metadata.json + kit_manifest.json (nothing is pushed)

Kit (zlib + base64 inside rows8_bench.py, unpacked to /kaggle/working/rows8_kit): cells 3-5 of a scratch
`ROWS8=1 T_SWITCH_MIN=420 MAX_BATCHED=0` build of work_2026-10-07/hybrid/build_hybrid.py (arc_loader.py,
arc_decoder.py, arc_solver.py with the ROWS8 patch), bench_rows8.py and plan.json: 2 tasks per GPU in ABBA order,
balanced on the full-cost eval2 timings (forge/nvarc-stage/n3_rows.json), plus the substitutes for a task the
challenges file lacks (eval2, decode ctx <= 3600, by full-cost DFS seconds), and n3's seconds per task (est, the
merged arms' budget). Read the result with rows8_readout.py.

Merged-LoRA arms (step 1b): every task's order carries an M, first ("MAB") in 4 tasks and last in the other 4, one of
each per GPU and 2 of each per 4x4 / 2x8 order. They only get the time the required arms leave inside the hard guard
(default 88 min, kept from step 1). A virtual-clock run of the bench's budget rule on n3's seconds (startup 3-5 min,
2x8 at 0.70-0.85, merged at 0.65-0.85 of 4x4): at 88 min, 4x4m on 3-5 of the 8 tasks (5 at n3's speed, 3 when the
bench is 10% slower), the last GPU done at 73-81 min instead of 62-71 min without merged arms; --hard-min 100 gives
5-8 of 8 (8 at n3's speed) and ends at 80-91 min. --no-merged builds the step 1 bench (no M, no merged arms).
"""
import argparse, base64, hashlib, json, os, py_compile, shutil, subprocess, sys, tempfile, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
HY = os.path.join(ROOT, "work_2026-10-07", "hybrid")
N3 = os.path.join(HERE, "..", "n3_rows.json")
TASKS = ["de809cff", "7b0280bc", "800d221b", "8e5c0c38", "36a08778", "4a21e3da", "1818057f", "135a2760"]
# per GPU: (task, order); "AB" = 4x4 first. 4 tasks start with each arm. Estimated GPU seconds (TTT + 1.78 x 4x4 DFS +
# scoring, n3; 4a21e3da has 2 test outputs in the competition file but 1 in n3, so x2 DFS): 3370 / 2817 / 3529 / 3530.
# M = the merged-LoRA block before ("M..") or after ("..M") the two G-R arms.
RANKS = [[("1818057f", "ABM"), ("4a21e3da", "MBA")],
         [("135a2760", "BAM"), ("36a08778", "MAB")],
         [("de809cff", "MAB"), ("800d221b", "BAM")],
         [("8e5c0c38", "MBA"), ("7b0280bc", "ABM")]]
assert sorted(t for r in RANKS for t, _ in r) == sorted(TASKS)
assert sum(o.strip("M") == "AB" for r in RANKS for _, o in r) == 4 and all(r[0][1].strip("M") != r[1][1].strip("M")
                                                                            for r in RANKS)
assert all(sorted(o[0] == "M" for _, o in r) == [False, True] and o.count("M") == 1 for r in RANKS for _, o in r)
assert sorted((o.strip("M"), o[0] == "M") for r in RANKS for _, o in r) == sorted(
    [("AB", False), ("AB", True), ("BA", False), ("BA", True)] * 2)


def rows8_build():
    """Scratch ROWS8=1 build (the real hybrid_nb/ is not touched) -> {name: source} of cells 3, 4, 5."""
    with tempfile.TemporaryDirectory() as td:
        shutil.copytree(os.path.join(ROOT, "work_2026-10-07", "v3_push"), os.path.join(td, "w", "v3_push"))
        hd = os.path.join(td, "w", "hybrid")
        os.makedirs(hd)
        for f in ("build_hybrid.py", "qwen_phase.py"):
            shutil.copy(os.path.join(HY, f), hd)
        env = {k: v for k, v in os.environ.items() if k not in ("HARNESS", "FP8CFG", "PREFIX_CACHE", "ROUTE_ORDER")}
        env.update(ROWS8="1", T_SWITCH_MIN="420", MAX_BATCHED="0")
        r = subprocess.run([sys.executable, os.path.join(hd, "build_hybrid.py")], env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        nb = json.load(open(os.path.join(hd, "hybrid_nb", "arc-agi2-hybrid-v4.ipynb"), encoding="utf-8"))
    src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])  # noqa: E731
    out = {}
    for i, name in ((3, "arc_loader.py"), (4, "arc_decoder.py"), (5, "arc_solver.py")):
        s = src(nb["cells"][i])
        head = f"%%writefile {name}\n"
        assert s.startswith(head), (i, s[:60])
        out[name] = s[len(head):]
    assert "def rows8_batches(" in out["arc_solver.py"] and "def rows8_dfs(" in out["arc_solver.py"]
    return out


def plan(merged=True):
    rows = {r["t"]: r for r in json.load(open(N3))}
    subs = sorted(({"t": t, "dfs": r["dfs"], "ctx": r["ctx"]} for t, r in rows.items()
                   if t not in TASKS and r["ctx"] <= 3600 and not r["timeout"] and r["dfs"] > 0),
                  key=lambda s: -s["dfs"])
    ranks = RANKS if merged else [[(t, o.replace("M", "")) for t, o in r] for r in RANKS]
    est = {t: {k: rows[t][k] for k in ("train", "dfs", "sc", "n")} for t in TASKS + [s["t"] for s in subs] if t in rows}
    return {"ranks": ranks, "dfs": {t: rows[t]["dfs"] for t in TASKS if t in rows}, "substitutes": subs, "est": est}


SCRIPT = r'''# arc-rows8-bench (R2 of gate G-R, FORGE_PLAN section 3; no submission). NVARC pass A on 8 eval2 tasks, 2 per L4:
# TTT once per task, then the same 16 views per output decoded as version 7's 4-row turbo-DFS batches and as the
# ROWS8=1 build's merged 8-row batches, ABBA across tasks (merged-LoRA arms @MERGED_NOTE@ in the time left). Records
# go to /kaggle/working/rows8/rows8_r<rank>.jsonl as they happen; read them with
# forge/nvarc-stage/kaggle_bench/rows8_readout.py. Hard wall-clock guard: @HARD_MIN@ min.
import base64, glob, json, os, signal, subprocess, sys, time, zlib
T0 = time.time(); HARD = @HARD_MIN@ * 60
def log(*a): print(time.strftime("%H:%M:%S"), f"[rows8 +{(time.time() - T0) / 60:.1f}m]", *a, flush=True)
def sh(c, timeout=600):
    log("$", c[:300])
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
        print((r.stdout + r.stderr)[-3000:], flush=True); return r.returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT", c[:120]); return 124
K, OUT = "/kaggle/working/rows8_kit", "/kaggle/working/rows8"
for d in (K, OUT):
    os.makedirs(d, exist_ok=True)
for k, v in json.loads(zlib.decompress(base64.b64decode("@BLOB@"))).items():
    open(os.path.join(K, k), "wb").write(base64.b64decode(v))
log("kit:", sorted(os.listdir(K)), "manifest @MANIFEST@")
sh("nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader")
sh("pip uninstall -y tensorflow", timeout=300)  # version 7's cell 2 (the baseline environment workaround)
CH = "/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json"  # starter._test_path()
if not os.path.exists(CH):
    CH = (sorted(glob.glob("/kaggle/input/**/arc-agi_evaluation_challenges.json", recursive=True)) or [CH])[0]
MD = "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"  # worker()'s model path
if not os.path.isdir(MD):
    MD = next((os.path.dirname(p) for p in sorted(glob.glob("/kaggle/input/**/qwen3_4b_grids15_sft139/**/config.json",
                                                            recursive=True))), MD)
log("challenges", CH, os.path.exists(CH), "| NVARC model", MD, os.path.isdir(MD))
# version 7's cell 7 environment; the unsloth patch is the utility script on sys.path (kept for the child process).
# A setuptools/_vendor dir (appended to sys.path when pkg_resources is imported) is not copied: on PYTHONPATH it
# would sit before site-packages and shadow packaging / typing_extensions, which version 7's child never sees.
env = dict(os.environ, UNSLOTH_DISABLE_STATISTICS="1", TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas", OMP_NUM_THREADS="12")
pp = [p for p in env.get("PYTHONPATH", "").split(":") if p]
for p in [p for p in sys.path if "/kaggle/usr/lib" in p] + sorted(glob.glob("/kaggle/usr/lib/**/pip_install_unsloth_flash_patch",
                                                                             recursive=True)):
    if p not in pp and not p.rstrip("/").endswith("/_vendor"):
        pp.append(p)
env["PYTHONPATH"] = ":".join(pp)
log("python", sys.executable, "| PYTHONPATH", env["PYTHONPATH"])
deadline = T0 + HARD - 4 * 60  # bench: DFS stops 2 min before, workers are killed 1 min after
sh("grep -E 'MemTotal|MemAvailable' /proc/meminfo")
p = subprocess.Popen([sys.executable, "bench_rows8.py", "--deadline", str(deadline), "--out", OUT, "--challenges", CH,
                      "--plan", "plan.json", "--model-dir", MD, "--merged", "@MERGED@"@GPUS@], cwd=K, env=env,
                     start_new_session=True)
try:
    rc = p.wait(timeout=max(60, T0 + HARD - 90 - time.time()))
except subprocess.TimeoutExpired:
    log("bench past the guard: killing its process group")
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception as e:
        log("kill failed", repr(e))
    rc = 124
log("bench rc", rc)
sh(f"wc -l {OUT}/*.jsonl; grep -h '\"kind\": \"error\"' {OUT}/*.jsonl | cut -c1-400 | head -20; "
   f"grep -h '\"kind\": \"arm\"' {OUT}/*.jsonl | cut -c1-300; "
   f"grep -hE '\"kind\": \"(pin|merge_check|restore)\"' {OUT}/*.jsonl | cut -c1-400")
log("ROWS8_BENCH_DONE")
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-min", type=int, default=88, help="hard wall-clock guard of the kernel, minutes")
    ap.add_argument("--gpus", type=int, default=4, help="GPUs of the machine (default 4 = Kaggle 4x L4, script unchanged); fewer passes --gpus N to the bench: the plan's ranks are run sequentially on N GPUs (1 = all 8 tasks on GPU 0 in the plan's ABBA order; pair it with --hard-min up to 300)")
    ap.add_argument("--no-merged", action="store_true", help="the step 1 bench: no merged-LoRA arms")
    a = ap.parse_args()
    assert 30 <= a.hard_min <= 300, a.hard_min
    assert 1 <= a.gpus <= 4, a.gpus
    kit_src = rows8_build()
    kit_src["bench_rows8.py"] = open(os.path.join(HERE, "bench_rows8.py"), encoding="utf-8").read()
    kit_src["plan.json"] = json.dumps(plan(not a.no_merged), indent=1)
    sys.path.insert(0, HERE)
    import bench_rows8  # the anchors the bench cuts out of worker() must exist in this arc_solver.py
    blocks = bench_rows8.blocks(kit_src["arc_solver.py"])
    assert blocks["setup"].count(bench_rows8.MODEL_DIR) == 1
    kit, manifest = {}, {}
    for name, s in sorted(kit_src.items()):
        b = s.encode("utf-8")
        kit[name] = base64.b64encode(b).decode()
        manifest[name] = hashlib.sha256(b).hexdigest()
    blob = base64.b64encode(zlib.compress(json.dumps(kit).encode(), 9)).decode()
    short = json.dumps({k: v[:16] for k, v in manifest.items()}, separators=(",", ":"))
    script = (SCRIPT.replace("@BLOB@", blob).replace("@MANIFEST@", short.replace('"', ""))
              .replace("@HARD_MIN@", str(a.hard_min)).replace("@MERGED@", "0" if a.no_merged else "1")
              .replace("@GPUS@", "" if a.gpus == 4 else f', "--gpus", "{a.gpus}"')
              .replace("@MERGED_NOTE@", "off" if a.no_merged else "4x4m / 2x8m"))
    assert "@" not in script, "unfilled placeholder"
    out = os.path.join(HERE, "rows8_bench.py")
    open(out, "w", encoding="utf-8", newline="\n").write(script)
    py_compile.compile(out, doraise=True)
    src_meta = json.load(open(os.path.join(HY, "hybrid_nb_b", "kernel-metadata.json")))
    meta = {"id": "eeshsaxena/arc-rows8-bench", "title": "arc-rows8-bench", "code_file": "rows8_bench.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "keywords": [],
            **{k: src_meta[k] for k in ("dataset_sources", "kernel_sources", "competition_sources", "model_sources",
                                        "docker_image", "machine_shape")}}
    assert meta["machine_shape"] == "NvidiaL4" and meta["docker_image"] == src_meta["docker_image"]
    with open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    with open(os.path.join(HERE, "kit_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"sha256": manifest, "plan": json.loads(kit_src["plan.json"])["ranks"], "hard_min": a.hard_min,
                   "merged": not a.no_merged}, f, indent=1)
        f.write("\n")
    print("rows8_bench.py", len(script), "bytes (py_compile OK); arc_solver.py sha256", manifest["arc_solver.py"])
    print("kernel", meta["id"], "| sources", meta["kernel_sources"], meta["model_sources"], meta["competition_sources"])
    print("plan", json.loads(kit_src["plan.json"])["ranks"], "| substitutes", [s["t"] for s in plan()["substitutes"][:6]],
          "... | hard guard", a.hard_min, "min | merged arms", not a.no_merged)


if __name__ == "__main__":
    main()
