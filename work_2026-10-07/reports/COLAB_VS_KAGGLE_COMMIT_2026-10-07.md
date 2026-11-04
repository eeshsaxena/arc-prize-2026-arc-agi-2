## Can Colab skip the Kaggle commit? No.

**Why (verified):**
- **The submission must be a Kaggle notebook version.** This competition only accepts notebook submissions. The Submit button only works on a committed Kaggle notebook version whose output contains `submission.json` (competition Code Requirements page).
- **Kaggle reruns that exact version on its own hardware.** It reruns the version from scratch on the 240 hidden tasks, using that version's accelerator. A commit on CPU or T4, or a Quick Save, gets scored without 4xL4. Kaggle staff said this in 2023 (not rechecked for 2026), and a user in this competition lost a daily submission by leaving the accelerator off. So committing on cheaper hardware does not get around the L4x4 queue.
- **Neither official Colab feature creates a version:**
  - "Kaggle Jupyter Server" (experimental) only lets the Colab UI drive a Kaggle session that is **already running**. That session still waits in the same L4x4 queue.
  - "Link to Colab" (Colab Pro or Pro+) adds 15 or 30 Kaggle GPU hours a week, on T4, P100 or TPU only. That is extra quota, not a better place in the queue.
- **The Kaggle CLI doesn't help either, even run from Colab.** `kaggle kernels push` still runs on Kaggle in the same queue. The new `--no-run` flag (not yet released) is a Quick Save with no output, so the version can't be submitted.

The 7 to 17 h wait is Kaggle's L4x4 session queue. A Kaggle admin says there are "far more user sessions than we have machines". Nothing outside Kaggle shortens it.

## What actually helps

| Lever | What it saves | Catch |
|---|---|---|
| Commit that checks `KAGGLE_IS_COMPETITION_RERUN` and exits early | About 1 h of GPU quota per version (L4x4 bills at 2x; scoring runs are free) | Does **not** shorten the queue. The commit no longer proves the code works, so a bug burns the day's submission. v3's current 4-task commit is already a good middle ground. |
| Test v3 end to end off Kaggle first (V100 box or a Colab L4) | Avoids wasting a scarce L4x4 commit and a daily submission on a bug | Single GPU only, so it can't test the 4-worker split or give real 4xL4 timing |
| Real 4xL4 timing on a Google Cloud `g2-standard-48` | Lets us calibrate the 12 h budget without waiting in Kaggle's queue | About $4.00/h, and needs a GPU quota increase |
| "Submit to Competition" straight from the editor while the commit is still queued | Might start scoring without waiting for the commit | **Unverified, and reports conflict** (2023: it ran in parallel; Dec 2024 staff fix: it now waits; 2026 forum: mixed). It skips the smoke test. |

**Correction to our notes:** v1 did not run on a single L4. `NvidiaL4` is the 4xL4 shape; a single L4 is `NvidiaL4X1`. Our metadata has said `NvidiaL4` since before v1, and the latest run log shows 4 ranks, each on its own GPU. The "17 h" figure included time in the queue. The likely cause (inferred) was that `submission.json` was only written at the very end, which v2 fixed.

## Colab cost and agent control

- **GPU rates.** These come from a third party, measured 2026-03-10, at $0.10 per compute unit (CU):
  - L4: about 1.7 CU/h (about $0.17/h)
  - A100 40 GB: about 5.4 CU/h (about $0.54/h)
  - A100 80 GB: about 7.5 CU/h (about $0.75/h)

  Some sources say A100 costs 13 to 15 CU/h, so check the live picker before relying on these.
- **Plans:**
  - Pay As You Go: a one-off purchase of 100 or 500 CU, which expire after 90 days (official). Third-party prices are about $9.99 and $49.99.
  - Pro: 100 CU a month.
  - Pro+: 600 CU a month and 24 h background runs (official).
  - Premium GPUs are only "subject to availability", and one Pro+ user reports being downgraded constantly.
- **Paying from India (unverified):** billing is reportedly in USD, so you'd need a card with international payments enabled. Pay As You Go is a one-off payment, so it avoids problems with recurring card mandates. If you have Google AI Pro through a student or Jio offer, check whether Colab units appear. Free trials don't count, per the Colab FAQ.
- **Can I drive it as an agent?** On paid runtimes with a positive CU balance, yes: SSH and remote shells are allowed. They are banned on the free tier. Tunnels like ngrok or cloudflared, and container tricks, are banned on every tier.
  - The approved route is the official Colab CLI (`pip install google-colab-cli`, then `colab run --gpu L4 script.py`). It runs on Linux or macOS only, so I'd use it from the uni box or WSL2.
  - Colab MCP works too, but needs a Colab tab open in your browser.
  - You'd need to buy the units and sign in yourself. Sessions must be stopped explicitly, because idle ones keep billing.

## Recommended path for v3

1. **Smoke-test v3 on the V100 box first.** It's free and already set up. Run the 4 debug tasks end to end and confirm `submission.json` is written early and is valid. Colab is only worth buying if the box is busy.
2. **Push v3 with `machine_shape: NvidiaL4` (4xL4) and internet off.** Keep the existing 4-task commit: it's the only check that runs on Kaggle and costs about 1 h of quota. This matters more if v3 attaches new or re-versioned datasets, since a changed path or a mount error during the current regional outage would otherwise cost a submission.
3. **Submit as soon as the version shows COMPLETE with `submission.json`:**
   `kaggle competitions submit arc-prize-2026-arc-agi-2 -k eeshsaxena/<slug> -v N -f submission.json -m "v3"`
   (the `-m` message is required in the current CLI).
4. **Expect a queue wait on both the commit and the scoring run**, plus about 12 h of scoring. Don't Quick Save or commit on CPU or T4. Only use the editor-submit trick if the queue is truly stuck and step 1 passed.