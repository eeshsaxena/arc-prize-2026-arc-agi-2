import os
import json
from arc_loader import ArcDataset
from arc_decoder import ArcDecoder

rerun_mode = os.getenv("KAGGLE_IS_COMPETITION_RERUN")

# v3: in rerun mode a failure of this block keeps the starter's flushed submission.json (complete,
# pass-A based) instead of raising; commit mode still raises, so a broken environment shows up.
submission = None
try:
    if rerun_mode:
        data = ArcDataset.from_file("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json")
    else:
        data = ArcDataset.from_file("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_challenges.json")
        data = data.load_replies("/kaggle/input/competitions/arc-prize-2026-arc-agi-2/arc-agi_evaluation_solutions.json")

    decoder = ArcDecoder(data.split_multi_replies(), n_guesses=2)

    # v3: same as decoder.load_decoded_results("/kaggle/inference_outputs") (same order, same keys),
    # but a missing store or an unreadable (half-written) dump is skipped instead of raising.
    import bz2
    import pickle
    store_a = "/kaggle/inference_outputs"
    for key in (os.listdir(store_a) if os.path.isdir(store_a) else []):
        try:
            with bz2.BZ2File(os.path.join(store_a, key)) as f:
                outputs = list(pickle.load(f))
        except Exception as e:
            print(f"*** skipping unreadable pass-A dump {key}: {e!r}")
            continue
        base_key = key.split(".")[0]
        decoder.decoded_results[base_key] = decoder.decoded_results.get(base_key, {})
        for i, sample in enumerate(outputs):
            decoder.decoded_results[base_key][f"{key}.out{i}"] = sample

    submission = data.get_submission(decoder.run_selection_algo())

    with open("submission.json.tmp", "w") as f:
        json.dump(submission, f)
    os.replace("submission.json.tmp", "submission.json")
except Exception as e:
    if not rerun_mode:
        raise
    print("*** final selection failed, keeping the starter's submission.json:", repr(e))
    submission = None
    try:
        os.remove("submission.json.tmp")
    except OSError:
        pass

# v3: pooled attempts for outputs that the leftover pass B decoded. Where pass A has a candidate,
# attempt_1 (pass-A kgmon #1) is never changed and attempt_2 = best grid of the pooled pass-A +
# pass-B score_kgmon ranking that differs from attempt_1. Where pass A has none, attempt_1 is only
# the [[0]] placeholder, so pass-B #1 and #2 fill both attempts. Outputs without pass-B dumps keep
# exactly the attempts written above, and any exception leaves (or restores) that submission.json.
pass_a_submission = json.loads(json.dumps(submission))
try:
    import bz2
    import pickle
    import numpy as np
    from arc_decoder import score_kgmon

    if submission is None:
        raise RuntimeError("no pass-A selection")

    def as_grid(g):
        return [[int(x) for x in row] for row in np.asarray(g).tolist()]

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

    n_changed = n_filled = 0
    for bk, extra in samples_b.items():
        tid, idx = bk.split("_")
        if tid not in submission or int(idx) >= len(submission[tid]):
            continue
        entry = submission[tid][int(idx)]
        if not decoder.decoded_results.get(bk):
            # no pass-A candidate: attempt_1 is the [[0]] placeholder, not a pass-A #1
            ranked = [as_grid(g) for g in score_kgmon(extra)[:2]]
            new = dict(entry, attempt_1=ranked[0], attempt_2=ranked[1] if len(ranked) > 1 else entry["attempt_2"])
            if new != entry:
                entry.update(new)
                n_changed += 1
                n_filled += 1
            continue
        a1 = np.asarray(entry["attempt_1"])
        pool = dict(decoder.decoded_results.get(bk, {}))
        pool.update(extra)
        best = next((g for g in score_kgmon(pool) if not np.array_equal(g, a1)), None)
        if best is not None:
            a2 = as_grid(best)
            if a2 != entry["attempt_2"]:
                entry["attempt_2"] = a2
                n_changed += 1

    if n_changed:
        with open("submission.json.tmp", "w") as f:
            json.dump(submission, f)
        os.replace("submission.json.tmp", "submission.json")
    print(f"*** pass-B pooling: {len(samples_b)} outputs with pass-B candidates, {n_changed} outputs changed "
          f"({n_filled} without a pass-A candidate got pass-B #1/#2, the rest a new attempt_2)")
except Exception as e:
    print("*** pass-B pooling skipped/failed, keeping the pass-A submission:", repr(e))
    submission = pass_a_submission
    if submission is not None:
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