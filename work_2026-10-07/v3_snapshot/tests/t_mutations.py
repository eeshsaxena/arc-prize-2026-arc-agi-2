"""Negative controls for t_verify.py: each mutation breaks one requirement in a COPY of the v3
notebook (tests/runs/mut_*/), and the named t_verify checks must then FAIL. Shows the checks have
teeth. The shipped notebook is never modified.

    py -3.12 tests/t_mutations.py
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
NB = os.path.join(V3, "arc-agi2-nvarc-v3.ipynb")

# name: (cell, old, new, checks that must fail)
MUTATIONS = {
    "no 8-min start cutoff": (6, "start_deadline=end_time - start_cutoff", "start_deadline=end_time - 60", ["3a"]),
    "hard stop 1 min before end": (6, "kill_at = end_time - hard_stop", "kill_at = end_time - 60", ["3a"]),
    "attempt_2 may equal attempt_1": (8, "if not np.array_equal(g, a1)", "if True", ["2.3b"]),
    "attempt_1 overwritten by pass B": (8, "if not decoder.decoded_results.get(bk):", "if True:", ["2.3b"]),
    "expensive-first queue": (6, "return sorted(keys, key=lambda k: estimated_work(data[k]))",
                              "return sorted(keys, key=lambda k: -estimated_work(data[k]))", ["2.1", "3b"]),
    "flush every 1200 s": (6, "min(600.0, grace_end - time.time())", "min(1200.0, grace_end - time.time())", ["3b"]),
    "margin == 3.0 targeted": (6, "if scores[0] - scores[1] >= margin:", "if scores[0] - scores[1] > margin:", ["2.2"]),
    "pass-A LoRA seed changed": (5, 'random_state=cfg["lora_seed"]', 'random_state=cfg["train_aug_seed"]', ["4b"]),
    "flush reads pass-B store": (6, 'store = "/kaggle/inference_outputs"\n', 'store = "/kaggle/inference_outputs_b"\n', ["2.4"]),
    "no pass-A fallback on pooling error": (8, "    submission = pass_a_submission\n", "    raise\n", ["2.3d"]),
}


def run(name, spec):
    cell, old, new, must_fail = spec
    nb = json.load(open(NB, encoding="utf-8"))
    src = nb["cells"][cell]["source"]
    assert src.count(old) == 1, (name, "mutation anchor not unique/found")
    nb["cells"][cell]["source"] = src.replace(old, new)
    slug = "mut_" + "".join(c if c.isalnum() else "_" for c in name)[:40]
    d = os.path.join(HERE, "runs", slug)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "nb.ipynb")
    json.dump(nb, open(path, "w", encoding="utf-8"))
    env = dict(os.environ, V3_NB_OVERRIDE=path, V3_RUN_NAME=slug + "_run", V3_ONLY=",".join(must_fail), PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, os.path.join(HERE, "t_verify.py")], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=1800)
    lines = [l for l in p.stdout.splitlines() if l.startswith("[")]
    failed = [l.split("]")[1].strip().split(" ")[0] for l in lines if l.startswith("[FAIL]")]
    ok = p.returncode != 0 and sorted(failed) == sorted(must_fail)
    return name, ok, failed, must_fail


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(lambda kv: run(*kv), MUTATIONS.items()))
    for name, ok, failed, must in res:
        print(f"[{'PASS' if ok else 'FAIL'}] mutation '{name}': expected failing {must}, got failing {failed}")
    n_bad = sum(1 for r in res if not r[1])
    print(f"RESULT {json.dumps({r[0]: r[1] for r in res})}")
    print(f"SUMMARY {len(res) - n_bad}/{len(res)} mutations caught")
    sys.exit(1 if n_bad else 0)
