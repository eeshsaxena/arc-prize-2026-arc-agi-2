"""GOLD2_PLAN critic 5.2.8: read-only guard that every input our candidate notebooks attach is still reachable, public
(for third-party sources) and at the version version 7 used. Metadata and listings only: nothing is downloaded,
pushed or submitted, and no GPU is used. Takes about 1-2 min. Record and fallbacks: work_2026-10-27/INPUTS_CHECK.md.

  python -P work_2026-10-27/inputs_check.py   # on Friday, and right before every push (any FAIL -> exit 1)

Two views per source:
  * logged in (kaggle CLI / kagglesdk, the account's own credentials, never printed): reachable + current version;
  * logged out (forum2/scripts/kapi.py, Chrome UA): what a stranger sees, i.e. "still public", plus version ids,
    run dates, output bytes and the docker digest of each kernel run.
Checks (expected values = what version 7 attached, verified 10-27 23:30 UTC):
  * the kernel-metadata.json of hybrid_nb_b, the four Saturday builds and the rows8 bench all list exactly SOURCES and
    pin IMAGE (kernel sources carry no version in kernel-metadata: a push attaches each one's CURRENT version, so the
    current version must still be the one version 7 got);
  * sorokin/pip-install-unsloth-flash-patch: public, current version 2 = run 272622465 (2025-11-01), 9,309,587,734 B;
  * eeshsaxena/qwen38-vllm0271-py312 (ours, private by design): reachable, current version 1;
  * both models: public, canUse, version 1, exact byte totals; file count + bytes of version 1 from the CLI listing;
  * competition: 6 data files with the names and sizes of 2026-03-10;
  * docker digest IMAGE: still the digest of sorokin's v2 run (sanity) and pinned everywhere;
  * fallbacks (INPUTS_CHECK.md section 4, WARN only): model dangkhoa2016/qwen-qwen3-8-27b-fp8 still public; kernel
    mirzamilanfarabi/pip-install-unsloth-flash-patch still public at v1 with the same output bytes.
"""
import json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "forum2", "scripts"))
from kapi import call  # noqa: E402  (logged-out Kaggle internal API, Chrome UA)

IMAGE = "gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868"
DIGEST = IMAGE.rsplit(":", 1)[1]
SOURCES = {
    "kernel_sources": ["eeshsaxena/qwen38-vllm0271-py312", "sorokin/pip-install-unsloth-flash-patch"],
    "model_sources": ["mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1",
                      "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"],
    "competition_sources": ["arc-prize-2026-arc-agi-2"],
    "dataset_sources": [],
}
META_FILES = ["work_2026-10-07/hybrid/hybrid_nb_b/kernel-metadata.json",
              "work_2026-10-27/v73_build/kernel-metadata.json", "work_2026-10-27/v74_build/kernel-metadata.json",
              "work_2026-10-27/v73notb_build/kernel-metadata.json", "work_2026-10-27/v74notb_build/kernel-metadata.json",
              "work_2026-10-27/forge/nvarc-stage/kaggle_bench/kernel-metadata.json"]
SOROKIN_KERNEL = ("sorokin", "pip-install-unsloth-flash-patch", 97546973, 2, 272622465, 9309587734)
OUR_KERNEL = ("eeshsaxena", "qwen38-vllm0271-py312", 1)
MODELS = {  # ref: (instance slug, version, total bytes, file count, CLI instance-version ref)
    "mikedan7/qwen3-8-27b-fp8-official": ("hf-fp8", 1, 30890068612, 82, "mikedan7/qwen3-8-27b-fp8-official/PyTorch/hf-fp8/1"),
    "sorokin/qwen3_4b_grids15_sft139": ("bfloat16", 1, 7267271302, 10, "sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1"),
}
COMP_FILES = {"arc-agi_evaluation_challenges.json": 984679, "arc-agi_evaluation_solutions.json": 223838,
              "arc-agi_test_challenges.json": 1015295, "arc-agi_training_challenges.json": 4010050,
              "arc-agi_training_solutions.json": 658743, "sample_submission.json": 19936}
FALLBACK_27B = ("dangkhoa2016", "qwen-qwen3-8-27b-fp8", 30890049471)
FALLBACK_UNSLOTH = ("mirzamilanfarabi", "pip-install-unsloth-flash-patch", 113610533, 1, 9249885234)  # INPUTS_CHECK 4.3.1

FAILS, WARNS = [], []


def check(ok, name, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def cli(args):
    p = subprocess.run(["kaggle"] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "outdated" not in l)


def rows(text):
    out = []
    for l in text.splitlines():
        p = l.split()
        if len(p) >= 3 and p[1].isdigit():
            out.append((p[0], int(p[1])))
    return out


def main():
    # 1. local metadata: same sources and image everywhere
    for rel in META_FILES:
        m = json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))
        bad = [k for k, v in SOURCES.items() if sorted(m.get(k, [])) != sorted(v)]
        check(not bad and m.get("docker_image") == IMAGE and m.get("machine_shape") == "NvidiaL4",
              "metadata " + rel, "id %s; %s" % (m.get("id"), ("differs in " + ", ".join(bad)) if bad else "sources + image OK"))

    # 2. kernels, logged in (reachable + current version)
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    api = KaggleApi()
    api.authenticate()

    def get_kernel(owner, slug):
        with api.build_kaggle_client() as kg:
            r = ApiGetKernelRequest()
            r.user_name, r.kernel_slug = owner, slug
            return kg.kernels.kernels_api_client.get_kernel(r).metadata

    o, s, kid, ver, run_id, out_bytes = SOROKIN_KERNEL
    try:
        md = get_kernel(o, s)
        check(md.current_version_number == ver and not md.is_private, "kernel %s/%s logged in" % (o, s),
              "current version %s (want %s), private %s" % (md.current_version_number, ver, md.is_private))
    except Exception as e:
        check(False, "kernel %s/%s logged in" % (o, s), repr(e)[:200])
    try:
        items = call("kernels.KernelsService", "ListKernelVersions", {"kernelId": kid}).get("items", [])
        last = max(items, key=lambda it: it.get("version", {}).get("versionNumber") or 0)
        run, ri = last.get("run", {}), last.get("run", {}).get("runInfo", {})
        check(last["version"].get("versionNumber") == ver and run.get("id") == run_id and run.get("status") == "COMPLETE"
              and int(ri.get("outputSizeBytes") or 0) == out_bytes and ri.get("dockerImageDigest") == DIGEST,
              "kernel %s/%s logged out (public)" % (o, s),
              "v%s run %s %s %s, %s B, digest ...%s" % (last["version"].get("versionNumber"), run.get("id"), run.get("status"),
                                                        run.get("dateCreated", "")[:10], ri.get("outputSizeBytes"),
                                                        (ri.get("dockerImageDigest") or "")[-12:]))
    except Exception as e:
        check(False, "kernel %s/%s logged out (public)" % (o, s), repr(e)[:200])
    o, s, ver = OUR_KERNEL
    try:
        md = get_kernel(o, s)
        check(md.current_version_number == ver, "kernel %s/%s (ours) logged in" % (o, s),
              "current version %s (want %s), private %s (fine: our own source)" % (md.current_version_number, ver, md.is_private))
    except Exception as e:
        check(False, "kernel %s/%s (ours) logged in" % (o, s), repr(e)[:200])

    # 3. models: logged out (public) + logged-in file listing of the version we pin
    for ref, (inst, ver, nbytes, nfiles, iref) in MODELS.items():
        o, s = ref.split("/")
        try:
            g = call("models.ModelService", "GetModel", {"ownerSlug": o, "modelSlug": s})
            i = next((x for x in g.get("instances", []) if x.get("slug") == inst), {})
            check(not g.get("isPrivate", False) and i.get("canUse") and i.get("versionNumber") == ver
                  and int(i.get("totalUncompressedBytes") or 0) == nbytes, "model %s logged out (public)" % ref,
                  "v%s canUse %s %s B, updated %s" % (i.get("versionNumber"), i.get("canUse"), i.get("totalUncompressedBytes"),
                                                       (g.get("updateTime") or "")[:10]))
        except Exception as e:
            check(False, "model %s logged out (public)" % ref, repr(e)[:200])
        rc, out = cli(["models", "instances", "versions", "files", iref, "--page-size", "200"])
        rs = rows(out)
        check(rc == 0 and len(rs) == nfiles and sum(b for _, b in rs) == nbytes, "model files " + iref,
              "%d files, %d B" % (len(rs), sum(b for _, b in rs)) if rs else out[-200:])
        time.sleep(1)

    # 4. competition data
    rc, out = cli(["competitions", "files", "arc-prize-2026-arc-agi-2", "--page-size", "50"])
    got = dict(rows(out))
    check(rc == 0 and got == COMP_FILES, "competition arc-prize-2026-arc-agi-2 files",
          "%d files, %d B" % (len(got), sum(got.values())) if got else out[-200:])

    # 5. fallback 27B mirror (WARN only)
    o, s, nbytes = FALLBACK_27B
    try:
        g = call("models.ModelService", "GetModel", {"ownerSlug": o, "modelSlug": s})
        i = (g.get("instances") or [{}])[0]
        ok = not g.get("isPrivate", False) and i.get("canUse") and int(i.get("totalUncompressedBytes") or 0) == nbytes
    except Exception as e:
        ok, i = False, {"error": repr(e)[:120]}
    print(("ok   " if ok else "WARN ") + "fallback %s/%s: %s" % (o, s, json.dumps({k: i.get(k) for k in ("versionNumber", "canUse", "totalUncompressedBytes", "error") if k in i})))
    if not ok:
        WARNS.append("fallback " + s)
    o, s, kid, ver, out_bytes = FALLBACK_UNSLOTH
    try:
        items = call("kernels.KernelsService", "ListKernelVersions", {"kernelId": kid}).get("items", [])
        last = max(items, key=lambda it: it.get("version", {}).get("versionNumber") or 0)
        got = (last["version"].get("versionNumber"), int(last.get("run", {}).get("runInfo", {}).get("outputSizeBytes") or 0))
        ok = got == (ver, out_bytes)
    except Exception as e:
        ok, got = False, repr(e)[:120]
    print(("ok   " if ok else "WARN ") + "fallback %s/%s (version, output bytes): %s" % (o, s, got))
    if not ok:
        WARNS.append("fallback " + s)

    print("RESULT", "ALL PASS" if not FAILS else "FAILED: %s" % FAILS, ("(warn: %s)" % WARNS) if WARNS else "")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
