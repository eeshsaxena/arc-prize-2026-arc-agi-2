"""Build harness_quotes.json: every quote is checked as an exact substring of the raw forum message.
Usage: python build_quotes.py <raw_dir> <out_json>
"""
import json, os, sys

RAW, OUT = sys.argv[1], sys.argv[2]
msgs = {}
for sub in ["arc2", "arc3"]:
    for m in json.load(open(os.path.join(RAW, sub, "_all_msgs.json"), encoding="utf-8")):
        msgs[(sub, m["mid"])] = m

# (forum, msg_id, topic_tag, exact quote, what it tells us)
Q = [
 # ---- #17 NguyenThanhNhan (andy2709) ----
 ("arc2", 3532916, "17_pure_cot", "I managed to submit twice with qwen 3.8 27b fp8 + mtp at 65k tokens and xhigh reasoning effort.", "#17 pure-CoT baseline; screenshot shows 22.50 (v11 'Mamba lazy48') and 23.33 (v10 'FP8 EAGLE cached 2x pure 48-12-4 partial fallback'), notebook 'ARC-AGI2 Qwen38 27B FP8 Inducer'"),
 ("arc2", 3532928, "17_pure_cot", "I could only do 1 pass. I had a custom intervention logic to force the model to stop reasoning and commit with a solution grid after 49k tokens.", "same class as our v5 (single long sample + forced commit)"),
 ("arc2", 3532928, "17_harness", "Those 2 submissions used pure reasoning, which is also quite token-inefficient. I think you could solve many more tasks within 12 hours by implementing a simple harness.", "the only statement #17 made about the harness itself"),
 ("arc2", 3532928, "17_engine", "--mamba-radix-cache-strategy", "#17 runs SGLang with radix (prefix) caching for the hybrid Mamba/GDN layers"),
 ("arc2", 3532928, "17_engine", "--mamba-full-memory-ratio", "SGLang hybrid cache memory split (value 0.5)"),
 ("arc2", 3532928, "17_engine", "--speculative-algorithm", "EAGLE, num-steps 3, eagle-topk 1, num-draft-tokens 4"),
 ("arc2", 3542151, "17_timing", "My submissions from this notebook normally use almost the full 12-hour budget. For example, 57422625 (65.97) was scored about 17.5 hours after submission. This version only changes how a few tasks are scheduled", "full 12 h; task scheduling is a tuned knob"),
 ("arc2", 3542151, "17_timing", "its finished attempts verified against the public solutions. I've also run nearly the same code for many hours at the same settings on other hardware, including a 6-hour run on a rented 4×L4 machine", "#17 validates offline on rented 4xL4 (6 h runs)"),
 ("arc2", 3542640, "17_engine", "My notebook has a 45-minute timeout for the inference server startup. Normally, it would take at most 15 minutes to complete.", "server start budget"),
 ("arc2", 3542640, "17_engine", "after loading: kvcache allocation, mtp draft setup, cuda graphs for decode captured", "SGLang + MTP drafter + CUDA graphs"),
 ("arc2", 3542640, "17_engine", "I need to read ~180 GB from `/kaggle/input`. At normal NFS speed of ~300MB/s, it would take around 10 minutes.", "~180 GB = Flash-Next W4A16 AutoRound incl. BF16 PLE (round-2 match, U)"),
 ("arc2", 3543244, "17_engine", "I have re-uploaded my models in Kaggle Models. The save run showed that Model was mounted over NFS.", "storage workaround"),
 # ---- mikelou1 #12 ----
 ("arc2", 3536889, "mikelou1", "OK It finally graded. Qwen scored ~25%. After some minor optimizations I hope it can get to 40%.", "pure Qwen start ~25 (10-11)"),
 ("arc2", 3537717, "mikelou1", "OK It got 36%. I have a submission with projected ~50% ± 10% running right now.", ""),
 ("arc2", 3539437, "mikelou1", "Not a NVARC ensemble, as my program don't have time to do that. However there is a tiny kernel issue I found that made my program score only 40% (instead of the 60% projected by CV).", "engine/kernel bug cost ~20 points"),
 ("arc2", 3540531, "mikelou1", "UPDATE: It scored 66% (~60% on CV)", ""),
 ("arc2", 3540864, "mikelou1", "With some tricks and stuff I currently get around 79% ± 5% in CV runs.", ""),
 ("arc2", 3540877, "mikelou1", "The CV run used LB-ish environment", ""),
 ("arc2", 3541414, "mikelou1", "With time constraints at around 4xL4 speed I got Qwen to 87% (and from reasoning traces it got the rule to almost every problem)", ""),
 ("arc2", 3543254, "mikelou1", "I don't use distillation.", ""),
 # ---- Bushi Liu #14 ----
 ("arc2", 3539675, "bushi", "I don't believe posttraining is needed to achieve30%-40%", ""),
 ("arc2", 3542283, "bushi", "I just run as many attempts as I can until 12h budget.", "answer to 'program synthesis verified on train pairs or direct grid sampling?' and 'how many attempts per task'"),
 ("arc2", 3541044, "bushi", "LB seems to be a bit harder than CV, or the harness may be a little bit overfit to eval set.", "Sakayori runs a 'harness' tuned on public eval"),
 ("arc2", 3540219, "bushi", "I believe SFT on LLM works, (using cot trace from open-source large models), and that could be relatively really cheap if using LoRA.", ""),
 # ---- amn #9 ----
 ("arc2", 3540525, "amn", "FN with an acceleration (eg. quant?) might reach a better score according to my experiments, by letting it work as an agent", "only top-10 statement that agent mode beat plain reasoning in their experiments (Flash-Next)"),
 ("arc2", 3542629, "amn", "the reading of ~110 GiB data has not completed", "~110 GiB at start (4 x 27.6 GiB 27B-FP8 reads by 4 ranks, or Flash-Next W4 + FP8 PLE; U)"),
 ("arc2", 3542634, "amn", "degrades in a ~10 pt lower score", "compute-elastic"),
 # ---- Anil Thomas #47 ----
 ("arc2", 3532778, "anil", "the generations at xhigh effort are  very long (median around 64K from what I have seen).", ""),
 ("arc2", 3532807, "anil", "42*12*60*60/(64*1024*330/350) ~ 30", "his single-pass budget model"),
 ("arc2", 3532869, "anil", "that is too low. try setting it to 64k and also increase the total context length.", "re: russcore 'turn_max_tokens': 40960"),
 ("arc2", 3540747, "anil", "I was able to go from 35 to 45 by ensembling my NVARC-based solution with a Qwen3.8-27B run. doubtful if it can push above 50, though.", ""),
 ("arc2", 3540747, "anil", "a harness that includes a python REPL can help Qwen3.8-27B quite a bit. but squeezing it into a 12 hour window on 4x L4 is hard.", "claim, no number"),
 ("arc2", 3543224, "anil", "a student that can fit into a single L4 probably makes the most sense. that way, the slow link between the GPUs doesn't hurt you.", ""),
 # ---- other ARC2 harness data ----
 ("arc2", 3540789, "kris", "In CV my qwen harness at xhigh at full policy median 70k tokens for pass@2 (so 35k per slot) gets %45 solves or about  52~ out of 120 averaged across different runs.", "#101; harness type unstated"),
 ("arc2", 3540789, "kris", "I managed to get it to run on all 240 tasks in about 4 hours", "NVARC on 240 hidden tasks in ~4 h"),
 ("arc2", 3540756, "madarshbb", "I think qwen 3.8 27b has the ability to solve most of the tasks in the competition with a proper feedback harness.", ""),
 ("arc2", 3540756, "madarshbb", "Somehow, python repl should do almost all of the thinking for qwen and reduce the token usage which might point to SFT on reasoning traces", ""),
 ("arc2", 3537450, "madarshbb", "[UPDATE] : pushed to 21.5", "direct mode, 98K think budget"),
 ("arc2", 3538430, "madarshbb", "Seems to have high variance because when I re-ran with a small change, score dropped to 13", ""),
 ("arc2", 3541471, "aurora", "at around 300-500 tps i had ~19-20 % score. only attempted half the dataset.", ""),
 ("arc2", 3541471, "aurora", "more attempts certainly helps, as manier times attempts dont end up with a answer. but when done, theyre mostly right.", ""),
 ("arc2", 3527329, "russcore", "it showed a lot of potential for me locally  (if I recall, I got between 30-50% depending on setup)", "LLM agent offline; his public freeform-direct scored 10.14/7.78/8.61"),
 ("arc2", 3527631, "gladstone", "my last \"agent\" submission only gets 13.75% on the leaderboard", "#69"),
 ("arc2", 3536521, "hieuvy", "I scored 26.81 with Qwen 3.8 27B and 8.61 with Qwen Flash.", "#51"),
 ("arc2", 3509366, "cm391", "you can deduce the tools used: arc-python-executor, commit, augmenter", "NVIDIA Nemotron-SFT-ARC-AGI-v1 tool set"),
 ("arc2", 3537701, "darren", "our optimization also work on other GPUs as it fixes some issue that is present in the library code itself", "#8: library (engine) patch"),
 ("arc2", 3540880, "darren", "my team uses the public CV 120 problems and time limit of 6 hours", "#8 CV protocol"),
 ("arc2", 3543331, "shiiin9", "Resubmitting an identical notebook earlier moved our score by only ±0.4.", "#20"),
 ("arc2", 3542618, "mp", "My submissions lately have been focusing solely on inference performance, so intuitively a faster run with more tokens generated should not lead to a ~10-point regression.", "#22"),
 ("arc2", 3542586, "tufa", "it scores 5-10% lower than before", "#1"),
 ("arc2", 3542968, "xz", "I found the throughput to be affected significantly by CPU despite my efforts to overlap CPU work with GPU.", "CPU-side harness cost matters"),
 ("arc2", 3534255, "cho", "QLoRA fine-tuning a Qwen 4B model might be a good option.", "#13"),
 # ---- ARC3: Duck harness design (Tufa M1 writeup 717133) ----
 ("arc3", 3485512, "duck", "The harness uses a Python tool to interact with a game and continuously evicts past messages from its context to keep playing indefinitely.", ""),
 ("arc3", 3485512, "duck", "which allows for code execution up to a maximum time limit of 30 seconds and maximum output size of 4096 characters.", "tool limits"),
 ("arc3", 3485512, "duck", "The REPL environment is reset between every toolcall.", ""),
 ("arc3", 3485512, "duck", "We cap the agent's maximum context to 64k tokens to allow the agent to act over longer timespans with reasonably high token throughput. The harness attempts to maintain an input context of 32k tokens by evicting the oldest user message and subsequent assistant turns, whenever it surpass this limit.", "context budget"),
 ("arc3", 3485512, "duck", "We currently do not optimally use prefix caching on the vLLM engine.", ""),
 ("arc3", 3485512, "duck", "Against our intuition, hand-crafting specific tools for the model did not help, as it seems to hinder the creative abilities of the model.", ""),
 ("arc3", 3485512, "duck", "A common failure mode of the agent is that it tries to print the whole grid directly, which pollutes its context.", ""),
 ("arc3", 3485512, "duck", "The main driver of improvement throughout our harness development came from better base models and introducing multi-modality.", ""),
 # ---- ARC3: M2 solutions comparison 744792 ----
 ("arc3", 3530885, "m2", "All three run Tufa Labs' Duck harness on the Tufa ARC-AGI Framework (TAAF) and serve Qwen3.8-Flash-Next.", ""),
 ("arc3", 3530885, "m2", "prefix-cache [checkpoints]", "dfranzen SGLang Pennyroyal patch keeping sparse Mamba states"),
 ("arc3", 3530885, "m2", "align-state [retention]", "lordhansolo vLLM 0.29.1rc1 nightly patch reusing Mamba state across turns"),
 ("arc3", 3530885, "m2", "prompt-tail [state]", "caching the partial prompt tail"),
 ("arc3", 3530885, "m2", "trim [hysteresis]", "dropping ~59k at once so the kept prefix stays cache-hot"),
 ("arc3", 3530885, "m2", "| Games streaming at once | 10 (all 110 games live) | 14 (14 games live) | 16 (28 games live) |", "concurrency"),
 ("arc3", 3530885, "m2", "| KV pool (tokens) | 1,011,264 | 1,417,100 | 1,004,288 |", ""),
 ("arc3", 3530885, "m2", "| Peak decode tok/s | 946 | 1,135 | 1,159 |", "one RTX Pro 6000"),
 ("arc3", 3530885, "m2", "| Temperature | 0.7 | 0.6 | 0.6 |", ""),
 ("arc3", 3530885, "m2", "[functions](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/tool_agent.py#L2316) kept for the whole game", "Python function retention"),
 ("arc3", 3530972, "rellik", "The logs showed me that the kv pool sat somewhere between 91-97% full and requests queued for cache space, so the memory was the actual limit", ""),
 ("arc3", 3530972, "rellik", "I guess this alone took the score from 14.5 to 22.5.", "fp8 KV + longer kept history"),
 ("arc3", 3531002, "rellik", "Some harness changes that helped were simply to not mislead the agent.", ""),
 # ---- ARC3: measured negatives ----
 ("arc3", 3541398, "liang", "Mean 29.90 vs 47.30 for the baseline.", "14 vs 10 concurrent streams"),
 ("arc3", 3541398, "liang", "The baseline held about 600-620 generated tok/s for the whole run. With 14 streams, cumulative throughput peaked around 470 tok/s and fell to about 344, so late in the run it was near 280 tok/s.", ""),
 ("arc3", 3541398, "liang", "Total generated tokens: 5.07M vs 8.74M.", ""),
 ("arc3", 3541398, "liang", "In the baseline, 19.3% of generated tokens were spent after a game's last level-up.", ""),
 ("arc3", 3541398, "liang", "Mean 38.97, vs 48.11 for the average of the two baseline runs: -9.1.", "stall cutoff at 110k tokens"),
 ("arc3", 3541398, "liang", "Per-game score difference between the two runs: standard deviation 24.0 points", "noise"),
 ("arc3", 3541416, "xz", "Your lanes are constantly getting preempted because there is not enough memory reserved for kv cache.", ""),
 ("arc3", 3528817, "makarov", "Almost every added layer scored at or below the baseline", ""),
 ("arc3", 3529219, "makarov", "in 83% of the forks the stuck run had already tried the action type that later turned out to be decisive.", ""),
 ("arc3", 3528818, "legrand", "But I failed to find any discriminant that can truncate or reset a solver on the way to wasting everyone's time.", ""),
 ("arc3", 3528208, "wkd", "the harness should tell the model plainly when its previous turn produced no action or got cut off. Re-sending the same prompt leaves it no way to notice.", ""),
 ("arc3", 3512212, "feng", "Tool-call responses with hidden reasoning but zero visible content: 1,723", "of 2,580 tool-call responses (66.8%)"),
 ("arc3", 3519013, "rngrng", "~90% prefix-cache hit rate in an agent loop.", "gpt-oss-120b, vLLM 0.19, 25 concurrent, ~830 tok/s (non-hybrid model)"),
 ("arc3", 3529460, "cm391", "i imagine there will be some small boost around configuring compaction correctly rather than conversation truncation.", ""),
 ("arc3", 3529163, "makarov", "Start the vLLM server once and keep it alive between variants.", "offline A/B protocol"),
 ("arc3", 3537857, "arcraiders", "I used QLoRA 4-bit + FSDP2 + PLE CPU Offload .", "#13"),
 ("arc3", 3530628, "pellegrin", "those complex harnesses are often too heavy to be usable in kaggle's 9 hour time budget.", ""),
]

out, bad = [], []
for forum, mid, tag, quote, note in Q:
    m = msgs.get((forum, mid))
    if m is None or quote not in m["text"]:
        bad.append((forum, mid, quote[:60])); continue
    out.append(dict(forum=forum, topic_id=m["tid"], topic=m["title"], msg_id=mid, author=m["name"], username=m["user"],
                    date_utc=m["date"], arc2_lb_now=m["arc2_lb"], rank_at_post=m["rank_at_post"], tag=tag,
                    quote=quote, note=note, status="VERIFIED exact substring of rawMarkdown (Kaggle discussions API, fetched 2026-10-24)"))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("verified", len(out), "failed", len(bad))
for b in bad: print("FAIL", b)
