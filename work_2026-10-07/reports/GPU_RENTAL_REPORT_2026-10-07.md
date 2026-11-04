# GPU rental for ARC Prize 2026 experiments (prices as of 2026-10-07)

**Bottom line:** Rent a **1x NVIDIA L4 on Jarvislabs.ai** (India region) for the sweeps. It is billed in INR to an Indian card at **Rs 41.31/hr**, with 18% GST added on top, so **Rs 48.75/hr (~$0.58) effective**. It is the same card Kaggle's 4x L4 scorer uses.

For the single 12 h timing rehearsal, use a **RunPod Secure Cloud 4x L4** pod ($1.96/hr) running Kaggle's own GPU Docker image. Jarvislabs 4x L4 (Rs 165.24/hr + GST) is the fallback, but only if a pip-matched environment is good enough.

**Planning estimate** (high case of the assumed 1.3-2x L4 speedup, including GST or forex and 3 weeks of storage):
- **LEAN: ~Rs 1,670 (~$20)**
- **THOROUGH: ~Rs 6,140 (~$73)**, or Rs 6,460 if the rehearsal also runs on Jarvislabs

The L4 may end up 2x slower than our V100, which is plausible for decode. In that case budget **~Rs 2,870 (LEAN)** and **~Rs 10,930 (THOROUGH)**. The first paid hour measures real per-task time on the L4, and we re-budget before any sweep starts.

Other routes:
- **Zero-cost LEAN:** Lightning AI's free credits (~31 L4 hours).
- **Cheaper backup:** RunPod Secure Cloud, same pre-tax GPU rate. It works out ~Rs 460-1,060 cheaper if your card works there and RunPod charges no GST (unverified).

## 1. Best options compared

| Provider | GPU | $/hr (INR at 84) | Billing | SSH for the agent | Stop keeps disk? | Paying from India | Price verified | Source |
|---|---|---|---|---|---|---|---|---|
| **Jarvislabs.ai** (India) | 1x L4 24 GB | $0.49 (Rs 41.31) + 18% GST on top = Rs 48.75 effective | per minute | Key SSH as root in a container (host:port, can change on resume); `jl` CLI. L4 as a VM is unconfirmed | Yes. Pause stops GPU billing; /home is kept at Rs 0.013/GB-hr (Rs 11.04/GB-month incl. GST) | Indian credit/debit card in INR via Stripe, with a GST invoice. No UPI. Minimum Rs 810, non-refundable | Yes. GST is charged on top ("Storage and any applicable taxes are additional") | jarvislabs.ai/in/gpu-cloud-pricing |
| Jarvislabs.ai | 4x L4 | $1.97 (Rs 165.24) + GST | per minute | Same. Docker cannot run inside container templates | Yes | Same | Yes. Live 4x stock not checked | Same |
| **RunPod Secure Cloud** | 1x L4 | $0.49 (Rs 41.16; ~Rs 42.60 with 3.5% forex; GST status unknown) | per second | Root SSH on a public IP, scp works. Port changes on pod reset | Yes. /workspace is kept; a network volume ($0.07/GB-mo) also survives terminate | Card via Stripe in USD. No UPI/PayPal. ~$10 minimum | Yes (stock Low) | runpod.io/pricing |
| RunPod Secure Cloud | 4x L4 | $1.96 (Rs 164.64) | per second | Same. Runs any Docker image (including Kaggle's) as the pod; add sshd | Same | Same | Yes (API, stock Low) | runpod.io/pricing + API |
| **Lightning AI** | 1x L4 | $0.79 (Rs 66.36); ~31 L4 hours free for new accounts | per second | Proxy SSH (`ssh s_<id>@ssh.lightning.ai`) with your own key; the Studio must be running | Yes. Sleep costs storage only. Auto-sleeps after 10 min idle; restarts on CPU unless "keep same machine type" is set | Card-bought USD credits; 30 free (5 at signup, 25 after adding a card). Indian card acceptance undocumented; no UPI/PayPal; non-virtual phone required | Yes | lightning.ai/pricing |
| Vast.ai on-demand | 1x L4 | $0.322 plus $0.027 for a 100 GB disk | per second | Key-only root SSH, direct IP:port, static IP | Yes, the whole container filesystem is kept. Restart needs the same GPU to be free | Card via Stripe or crypto, $5 minimum. Card declines reported | Yes (live API) | console.vast.ai bundles API |
| Prime Intellect (Runpod, Iceland) | 4x L4 | $2.044 including a 480 GB disk | per minute | Root SSH IP:port | Yes (Runpod pause) | USD wallet via Stripe/Crypto.com | Yes (stock Low) | app.primeintellect.ai |
| E2E Networks (Delhi/Chennai) | 1x L4 | $0.58 (Rs 49) + 18% GST | hourly or per-minute (docs conflict) | Root VM, key | **Risky.** L4 appears to be a MyAccount node, where Power Off still bills | UPI, net banking, cards. KYC with PAN + Aadhaar | Price yes, stop behavior no | e2enetworks.com/pricing |
| GCP Mumbai | 1x L4 (g2-standard-8) | $0.8886 on-demand, $0.4526 spot | per second, 1-min minimum | Full VM with sudo | Yes (Persistent Disk) | INR card (RBI auto-debit caveat). UPI only for organizations | Yes | cloud.google.com accelerator pricing |
| AWS Mumbai | 1x L4 (g6.2xlarge) | $1.1739 on-demand, $0.4035 spot | per second | Full VM with sudo, Elastic IP | Yes (EBS). Local NVMe is wiped | Cards incl. RuPay, net banking, UPI | Yes | aws.amazon.com/ec2/pricing |
| AWS Hyderabad (ap-south-2) | 1x L4 (g6.xlarge, 4 vCPU/16 GiB) | $0.1225 spot (on-demand same as Mumbai) | per second | Full VM with sudo | Yes (EBS, with a persistent spot request set to stop) | Same as AWS Mumbai. CERT-In KYC; Spot G quota starts at 0 | Yes (official spot feed) | aws.amazon.com/ec2/spot/pricing |
| Verda (Finland) | 1x A6000 48 GB (not an L4) | $0.679 | prepaid in 10-min blocks | Root VM, direct IP | Only by deleting the instance and keeping the volume ($0.20/GiB-mo). Shutdown still bills | Credit/debit card | Yes | verda.com/pricing |

**Excluded:**
- Lambda: India is not a supported purchase country.
- Thunder Compute and TensorDock: Indian customers need a GSTIN.
- Yotta: no L4 on its VM offering, and SSH is undocumented (the console hands out a login URL with a password).
- Modal: not checked in this round. My understanding is that it has no plain SSH, but that is unverified.
- AceCloud L4: monthly billing only (Rs 36,730/month).
- Shadeform L4: $0.95/hr, no stop (delete only), and 4x L4 is currently unavailable.
- Vast 4x L4: the price is confirmed, but the hosts are not Vast-verified (reliability 0.968).
- Prime Intellect 4090/3090: price not verified.

## 2. Picks

**PRIMARY: Jarvislabs.ai, 1x L4 for the sweeps.**
- It is the same card Kaggle uses, and the price is verified.
- The datacenter is in India, so SSH latency is low.
- Billing is in INR to an Indian card with a GST invoice, so there is no forex markup.
- Pausing stops GPU billing and keeps the disk. Billing is per minute.
- No KYC, quota approval or waitlist is documented.
- The `jl` CLI (`jl ssh <id> --print-command`, pause/resume) lets me re-find the endpoint after each resume.
- 4x L4 costs exactly 4 times 1x, so the THOROUGH sweep can run on a 4x box for the same money in about 1/4 of the wall-clock time, provided the harness splits tasks across GPUs.
- What it costs extra, compared on the same basis:
  - GPU time: Rs 48.75/hr incl. GST, against ~Rs 42.60/hr on RunPod incl. forex.
  - Storage: Rs 11.04 against ~Rs 6.09 per GB-month.
  - That is a premium of about Rs 460 for LEAN (high case) and about Rs 740 for THOROUGH (high case, with the RunPod rehearsal). It is Rs 1,060 if the rehearsal also runs on Jarvislabs. These figures assume RunPod charges no GST.
  - You are paying for INR billing, near-certain card acceptance and India latency.
- Caveats:
  - Card only, no UPI.
  - On a container instance only /home survives a pause, so the conda env and HF cache must live there.
  - The SSH host:port can change on resume.
  - A resume can fail if L4s are sold out.
  - If the wallet hits zero, data is deleted.
  - Docker cannot run inside a container template, so Kaggle's GPU image cannot be reproduced here. That is why the rehearsal goes to RunPod.

**REHEARSAL: RunPod Secure Cloud 4x L4** ($1.96/hr, in stock per the API).
- Run Kaggle's GPU Docker image as the pod image, with sshd added in the start command.
- 13 h (12 h run + 1 h setup) costs $25.48, ~Rs 2,215 with forex.
- Fallback: Jarvislabs 4x L4 at Rs 2,535 incl. GST for 13 h. Its 4x stock was never checked, and it can only offer a pip-matched environment.

**BACKUP: RunPod Secure Cloud for everything.**
- When to use it:
  - Your Indian card fails at Jarvislabs, or L4s are sold out there.
  - You go THOROUGH and the card works at RunPod. You need the RunPod account for the rehearsal anyway, so all-RunPod is the cheapest full plan (~Rs 5,390 in the high case). Both pods can then mount one network volume.
- The pre-tax GPU rate is the same ($0.49 for 1x, $1.96 for 4x), verified, and the 4x node was in stock.
- Plain root SSH on a public IP with scp.
- A network volume survives terminate, so weights do not need re-downloading.
- Downsides:
  - Charges are in USD with a bank forex markup (~2-3.5%), and GST for Indian individuals is unverified.
  - The port changes on reset.
  - Stock is Low.
  - The network volume is tied to one datacenter, so the 1x and 4x pods must be in the same DC.

**ZERO-COST LEAN: Lightning AI.**
- New accounts get up to 30 free credits ($30). That covers LEAN low and LEAN high completely: the high case is 18.4 h x $0.79 = $14.54, plus ~$2.80 for 50 GB of storage over 3 weeks, so $17.34.
- The pessimistic case (43 h) would go about $6.8 (~Rs 590) over the credits.
- The Free tier has no session limit on L4. Its 50 GB persistent cap is enough, since Qwen3-4B is about 8 GB.
- Caveats:
  - SSH goes through a proxy host.
  - The Studio auto-sleeps after 10 min idle unless a process is running. It restarts on CPU unless "keep same machine type" is set.
  - A non-virtual phone number is required.
  - Personal-email verification can take 2-3 business days (university email is faster, per the docs).
  - Indian card acceptance is undocumented, and 25 of the 30 credits need a card on file.
  - 4x L4 needs the Pro plan ($4.80/hr), so this is not an option for the rehearsal.

**Best SSH and persistence, not cheapest: Vast.ai on-demand 1x L4 at $0.322.**
- It has a static IP, and the whole filesystem persists across stop.
- With a 100 GB disk ($13.8 for 3 weeks) it is the most expensive LEAN option. Its low hourly rate only wins at large hour counts: it is the cheapest THOROUGH host in the pessimistic case.
- A 50 GB disk on a $0.133/GB-mo host (~$0.336/hr) cuts the disk to ~$4.6 and LEAN high to ~$10.8.
- It is a community host, and Indian card declines are reported.

**Cheap but high-friction: AWS Hyderabad spot g6.xlarge at $0.1225/hr.**
- It is the cheapest verified L4. Per-task sweeps checkpoint naturally, so a preemption only loses the current task. LEAN high would come to under $10 of GPU and disk.
- Friction:
  - CERT-In KYC.
  - The "All G and VT Spot Instance Requests" quota starts at 0 and must be raised to 4 vCPUs.
  - Only 16 GiB RAM.
  - The spot price moves.
- Never use it for the timing rehearsal.

**What you do and what I do (Jarvislabs):**
1. You sign up and top up Rs 2,000 with a card that has online transactions enabled. This covers LEAN high but not the pessimistic case, so add more only after step 5.
2. I generate `~/.ssh/arc_ed25519` and you paste the `.pub` into Settings > SSH.
3. You install the `jl` CLI and log in yourself, so the API token stays on your machine.
4. I create the instance with 100 GB of storage (50 GB is enough and saves ~Rs 390), install everything under /home, and pause it after every run.
5. **First paid hour:** I time a handful of tasks at 2 and 8 augmentations on the 1x L4 and send you a re-budget before any sweep starts.
6. For THOROUGH only: you create a RunPod account, add ~$30 of credit, and launch or approve the 4x pod yourself (or install `runpodctl` with your own key). I terminate it as soon as the rehearsal finishes.

## 3. Cost estimate (planning estimates, not quotes)

**Throughput model:**
- Measured on our 150 W V100: ~3.5 min/task with 2 augmentations and ~10 min/task with 8.
- In this project "TTFT" is the test-time fine-tuning step of the NVARC Qwen3-4B pipeline, so these figures most likely already include the per-task LoRA training.
- Assumed L4 speed: 1.3-2x the V100. That gives 1.75-2.7 min/task at 2 augmentations and 5.0-7.7 min/task at 8.
- **This is optimistic for decode.** The L4 has ~300 GB/s of memory bandwidth against ~830-900 GB/s on the V100, so bandwidth-bound decode may run at only 0.4-0.7x V100 speed. Only the compute-bound TTT and prefill plausibly gain (bf16, FlashAttention-2, and a V100 throttled to ~937 MHz at 150 W). Project notes already say V100 timings don't transfer.
- The three cases:
  - **Low:** 2 augmentations at the fast end (1.75 min/task).
  - **High:** 8 augmentations at the slow end (7.7 min/task). This is the planning case.
  - **Pessimistic:** 8 augmentations with the L4 at 0.5x V100 speed (20 min/task).
- The first paid hour (inside the setup allowance) replaces these assumptions with a measurement.
- Each plan adds 3 h for setup and downloads, plus 100 GB of storage for 3 weeks (504 h).
- THOROUGH adds a 13 h block on 4x L4: a 12 h rehearsal plus 1 h of setup and download on that separate box.

**GPU-hours on 1x L4:**
- LEAN, 3 configs x 40 tasks = 120 task-runs:
  - Low: 120 x 1.75 / 60 = 3.5 h, + 3 = **6.5 h**
  - High: 120 x 7.7 / 60 = 15.4 h, + 3 = **18.4 h**
  - Pessimistic: 120 x 20 / 60 = 40 h, + 3 = **43 h**
- THOROUGH, 4 configs x 120 tasks = 480 task-runs, **plus 13 h on 4x L4**:
  - Low: 480 x 1.75 / 60 = 14 h, + 3 = **17 h**
  - High: 480 x 7.7 / 60 = 61.6 h, + 3 = **64.6 h**
  - Pessimistic: 480 x 20 / 60 = 160 h, + 3 = **163 h**

**Jarvislabs worked figures (18% GST charged on top):**
- Storage: 100 GB x Rs 0.013/GB-hr x 504 h = Rs 655.2
- 4x block: 13 h x Rs 165.24 = Rs 2,148.1 (Rs 2,535 incl. GST)
- LEAN Low: (6.5 x 41.31 = 268.5) + 655.2 = 923.7, x 1.18 = **Rs 1,090 (~$13.0)**
- LEAN High: (18.4 x 41.31 = 760.1) + 655.2 = 1,415.3, x 1.18 = **Rs 1,670 (~$19.9)**
- LEAN Pessimistic: (43 x 41.31 = 1,776.3) + 655.2 = 2,431.5, x 1.18 = **Rs 2,869 (~$34.2)**
- THOROUGH Low: (17 x 41.31 = 702.3) + 2,148.1 + 655.2 = 3,505.6, x 1.18 = **Rs 4,137 (~$49.2)**
- THOROUGH High: (64.6 x 41.31 = 2,668.6) + 2,148.1 + 655.2 = 5,471.9, x 1.18 = **Rs 6,457 (~$76.9)**
- THOROUGH Pessimistic: (163 x 41.31 = 6,733.5) + 2,148.1 + 655.2 = 9,536.9, x 1.18 = **Rs 11,253 (~$134.0)**

**All options on the same basis (INR; divide by 84 for USD):**

| Plan, case | All Jarvislabs (incl. GST) | Primary mix: Jarvislabs sweeps + RunPod rehearsal | All RunPod (incl. ~3.5% forex) | Vast 1x + RunPod rehearsal (incl. forex) | Lightning (LEAN only) |
|---|---|---|---|---|---|
| LEAN low | Rs 1,090 | Rs 1,090 | Rs 703 | Rs 1,382 | Rs 0 (free credits) |
| LEAN high | Rs 1,670 | **Rs 1,670** | Rs 1,210 | Rs 1,715 | Rs 0 (free credits) |
| LEAN pessimistic | Rs 2,869 | Rs 2,869 | Rs 2,258 | Rs 2,404 | ~Rs 590 after credits |
| THOROUGH low | Rs 4,137 | Rs 3,817 | Rs 3,365 | Rs 3,891 | n/a |
| THOROUGH high | Rs 6,457 | **Rs 6,137** | Rs 5,393 | Rs 5,223 | n/a |
| THOROUGH pessimistic | Rs 11,253 | Rs 10,934 | Rs 9,585 | Rs 7,978 | n/a |

- RunPod: (h x $0.49 + 13 x $1.96 for THOROUGH + $4.90 network volume) x 1.035 x 84. The volume is 100 GB x $0.07 x 21/30 months.
- Vast: (h x $0.322 + $13.8 disk + $25.48 RunPod rehearsal for THOROUGH) x 1.035 x 84. The disk is 100 GB x $0.20 x 504/730.
- Lightning: h x $0.79 + $2.80 storage (40 GB above the free 10 GB x $0.10 x 0.7 month), minus $30 of free credits.
- Primary mix: the Jarvislabs sweeps plus the RunPod rehearsal at $25.48 (Rs 2,215 incl. forex). The rehearsal pod's own disk costs under $1 for the day.
- GST from RunPod, Vast and Lightning to Indian individuals is unverified. If 18% applies:
  - All-RunPod becomes Rs 1,428 (LEAN high) and Rs 6,364 (THOROUGH high).
  - The RunPod rehearsal becomes Rs 2,614.
  - The gap to Jarvislabs mostly closes.
- Storage dominates LEAN low. A 50 GB disk would save about Rs 390 (incl. GST) on Jarvislabs.

## 4. The 4x L4 timing rehearsal

Use only **on-demand** capacity. A preemption ruins a timing run. Costs for 13 h (12 h run + 1 h setup):

| Option | 13 h cost | Status |
|---|---|---|
| **RunPod Secure 4x L4 (default)** | 13 x $1.96 = **$25.48 (~Rs 2,215 incl. forex)** | Verified, in stock (Low). Runs Kaggle's GPU image as the pod |
| Jarvislabs 4x L4 (fallback) | 13 x Rs 165.24 = Rs 2,148, x 1.18 = **Rs 2,535 (~$30.2)** | Price verified, live 4x stock not checked. No Docker, so pip-matched environment only |
| Prime Intellect 4x L4 (Iceland) | 13 x $2.044 = **$26.57** | Verified, stock Low. Custom-image support not checked |
| E2E 4x L4 | 13 x Rs 196 x 1.18 = **Rs 3,007** | Price verified. KYC required; the Power Off billing trap applies |
| GCP Mumbai g2-standard-48 | $54.15 on-demand ($27.58 spot, not usable for timing) | Verified. Needs a 4-GPU quota grant |
| AWS Mumbai g6.12xlarge | $71.83 on-demand ($23.11 spot, not usable for timing) | Verified. Needs a 48-vCPU quota grant |
| Kaggle's own L4x4 | Rs 0, paid in quota | The only exact environment. Not the default because one 12 h run uses ~80% of a week's L4x4 quota (~15 h/week at 2x quota billing, per project notes), leaving no room for a re-run that week, and sessions can queue. Use it for the final go/no-go once a config passes on RunPod |

- **Run the full task load.** Per project notes, the hidden Kaggle run must solve 240 tasks (120 semi-private + 120 private). Rehearse on 240 tasks: the 120 eval tasks plus 120 held-out training tasks. If you only run the 120 eval tasks, the run must finish in about 5.25 h, half the 10.5 h target. The cost stays at 12 h x 4x L4.
- **Match the environment.** On RunPod, use Kaggle's GPU Docker image (the version your submission notebook pins) as the pod image. The start command installs and starts sshd and writes your public key; expose TCP 22. The image is large, so its pull is part of the setup hour.
- **Run offline, the way Kaggle runs.** Pre-download the weights and set `HF_HUB_OFFLINE=1`.
- **Storage.** A RunPod network volume is tied to one datacenter:
  - In the all-RunPod backup, put the 1x and 4x pods in the same DC so both mount the same volume.
  - In the primary mix, the 4x pod gets its own small disk and downloads the weights during the setup hour.
- **Keep a margin.** The host driver, CPU and PCIe layout still differ from Kaggle's. As a rough rule (my estimate), aim to finish all 240 tasks in about 10.5 h.
- **Partial rehearsal.** A cheaper run covers about 25% of the tasks (60 of 240): ~3 h plus 1 h setup. That is ~$7.84 (~Rs 682 incl. forex) on RunPod or Rs 780 incl. GST on Jarvislabs. You can extrapolate it linearly, but only a full run catches tail effects like OOMs and slow tasks.

## 5. Gotchas

- **Spot and interruptible instances** can be preempted mid-run: Vast interruptible at $0.20, Jarvislabs spot at Rs 27.54, AWS Hyderabad at $0.1225, and GCP/AWS spot in general. Use them only for setup or for checkpointed sweeps that throw nothing away, never for timing.
- **Forgetting to stop the instance** is the biggest cost risk:
  - A 1x L4 left idle overnight (10 h) costs Rs 487 incl. GST on Jarvislabs.
  - A 4x L4 left running over a weekend (48 h) costs **$94.08 (~Rs 8,179)** on RunPod or **Rs 9,359** on Jarvislabs. Either is more than the THOROUGH high-case estimate.
  - I will pause or terminate from the local driver as soon as each run finishes.
  - Keep the wallet balance small as a spend cap, but above zero. A zero balance deletes data on Jarvislabs, Verda and Prime Intellect, and RunPod terminates pods that have no network volume.
- **Storage keeps billing while paused**, until you delete the disk. Delete it when the project ends.
- **Resume is not guaranteed.** Pausing releases the GPU on Jarvislabs, RunPod and Vast. Keep code and weights on the persistent disk (/home or /workspace) so the box can be recreated quickly. The SSH endpoint can change after a resume; I re-fetch it each time.
- **Lightning auto-sleep:** a Studio sleeps after 10 min idle unless a process is running, and it wakes on CPU unless "keep same machine type" is enabled.
- **Quotas and KYC:**
  - GCP and AWS GPU quotas start at 0, and GCP free-trial credit cannot be used on GPUs.
  - AWS requires CERT-In KYC, and its Spot G quota is a separate request.
  - E2E requires KYC with PAN + Aadhaar.
  - Lightning needs a non-virtual phone, and personal-email verification can take 2-3 business days.
  - Jarvislabs, RunPod and Vast have no quota or KYC.
- **Minimum deposits:**
  - Jarvislabs: Rs 810, non-refundable.
  - RunPod: ~$10, or $100 per transaction for prepaid cards.
  - Vast: $5.
  - Lightning: 25 of the 30 free credits require adding a card.
  - Avoid auto-recharge e-mandates on Indian cards. They often fail, so top up manually with 3DS OTP.
- **Egress:**
  - RunPod has none.
  - Vast charges per host. The cheapest L4 host is $2.67/TB down, so an 8 GB model download costs about $0.02, but some hosts charge up to $40/TB.
  - GCP and AWS bill internet egress.
  - Jarvislabs and Lightning egress is not documented.
- **Taxes:**
  - Jarvislabs charges 18% GST on top of its listed prices, per its pricing page, and the estimates above include it.
  - USD providers (RunPod, Vast, Lightning, Prime Intellect) add a bank forex markup of ~2-3.5%. Whether they also charge GST to Indian individuals is unverified.