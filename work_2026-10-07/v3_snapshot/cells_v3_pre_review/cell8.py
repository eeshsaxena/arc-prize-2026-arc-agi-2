import os
import json
from arc_loader import ArcDataset
from arc_decoder import ArcDecoder

rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

if rerun_mode:
    data = ArcDataset.from_file("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json")
else:
    data = ArcDataset.from_file("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json")
    data = data.load_replies("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_solutions.json")

decoder = ArcDecoder(data.split_multi_replies(), n_guesses=2)

decoder.load_decoded_results("/kaggle/inference_outputs")

submission = data.get_submission(decoder.run_selection_algo())

with open("submission.json", "w") as f:
    json.dump(submission, f)

# v3: pooled attempt_2 for outputs that the leftover pass B decoded. attempt_1 (pass-A kgmon #1)
# is never changed; attempt_2 = best grid of the pooled pass-A + pass-B score_kgmon ranking that
# differs from attempt_1. Outputs without pass-B dumps keep exactly the attempts written above,
# and any exception leaves (or restores) the pass-A-only submission.json.
pass_a_submission = json.loads(json.dumps(submission))
try:
    import bz2
    import pickle
    import numpy as np
    from arc_decoder import score_kgmon

    store_b = "/kaggle/inference_outputs_b"
    samples_b = {}
    if os.path.isdir(store_b):
        for fn in sorted(os.listdir(store_b)):
            try:
                with bz2.BZ2File(os.path.join(store_b, fn)) as f:
                    outputs = pickle.load(f)
            except Exception:
                continue  # half-written (hard stop) or unreadable dump
            for i, s in enumerate(outputs):
                try:
                    sol = np.asarray(s["solution"])
                    ok = sol.ndim == 2 and 0 < sol.shape[0] <= 30 and 0 < sol.shape[1] <= 30 and len(s["score_aug"]) > 0 and np.all(np.isfinite(s["score_aug"]))
                except Exception:
                    ok = False
                if ok:
                    samples_b.setdefault(fn.split(".")[0], {})[f"{fn}.b.out{i}"] = s

    n_changed = 0
    for bk, extra in samples_b.items():
        tid, idx = bk.split("_")
        if tid not in submission or int(idx) >= len(submission[tid]):
            continue
        entry = submission[tid][int(idx)]
        a1 = np.asarray(entry["attempt_1"])
        pool = dict(decoder.decoded_results.get(bk, {}))
        pool.update(extra)
        best = next((g for g in score_kgmon(pool) if not np.array_equal(g, a1)), None)
        if best is not None:
            a2 = [[int(x) for x in row] for row in np.asarray(best).tolist()]
            if a2 != entry["attempt_2"]:
                entry["attempt_2"] = a2
                n_changed += 1

    if n_changed:
        with open("submission.json.tmp", "w") as f:
            json.dump(submission, f)
        os.replace("submission.json.tmp", "submission.json")
    print(f"*** pass-B pooling: {len(samples_b)} outputs with pass-B candidates, attempt_2 changed for {n_changed}")
except Exception as e:
    print("*** pass-B pooling failed, keeping the pass-A submission:", repr(e))
    submission = pass_a_submission
    try:
        with open("submission.json.tmp", "w") as f:
            json.dump(submission, f)
        os.replace("submission.json.tmp", "submission.json")
    except Exception as e2:
        print("*** could not rewrite the pass-A submission:", repr(e2))

if not rerun_mode:
    print("*** Pass-A-only score:", data.validate_submission(pass_a_submission))
    decoder.benchmark_selection_algos()
    with open("submission.json", "r") as f:
        reload_submission = json.load(f)
    print("*** Reload score:", data.validate_submission(reload_submission))