import json, csv
msgs = {('arc2', m['mid']): m for m in json.load(open('raw/_all_msgs.json', encoding='utf-8'))}
for m in json.load(open('raw/arc3/_all_msgs.json', encoding='utf-8')):
    msgs[('arc3', m['mid'])] = m
rows = list(csv.DictReader(open('lb/arc-prize-2026-arc-agi-2-publicleaderboard-2026-10-23T15_30_21.csv', encoding='utf-8-sig')))
mem = {}
for r in rows:
    for u in r['TeamMemberUserNames'].split(','):
        mem[u.strip().lower()] = (int(r['Rank']), r['TeamName'], float(r['Score']))


def find(src, user, date):
    for (s, mid), m in msgs.items():
        if s == src and m['user'] == user and m['date'].startswith(date):
            return m
    raise SystemExit('not found %s %s %s' % (src, user, date))


H = [
    # (src, user, date-prefix, exact quote substring, technique implied, evidence)
    ('arc2', 'cpmpml', '2026-10-04T14:21', "We got 70+ before Qwen 3.8, and this model reshuffled everything.",
     "nvbanana's own trained model (not Qwen3.8) got 70+; Qwen3.8 is what let the field catch up", 'VERIFIED quote; strong'),
    ('arc2', 'cpmpml', '2026-10-08T05:04', "Same code as before, just a new checkpoint.",
     'nvbanana iterates on trained checkpoints (training-centric recipe)', 'VERIFIED quote; strong'),
    ('arc2', 'cpmpml', '2026-06-05T08:28', "It is the same code as previous N submissions, with new model weights.",
     'nvbanana: fixed inference code + successive trained weights', 'VERIFIED quote; strong'),
    ('arc2', 'cpmpml', '2026-08-31T19:56', "all our subs run in 10 hours on average",
     'nvbanana uses ~10 h with per-puzzle time gating (fast model, not 12 h saturation)', 'VERIFIED quote'),
    ('arc2', 'cpmpml', '2026-05-08T20:54', "40% pass@10",
     'candidate selection is a known loss (NVARC 2025: 30.5 pass@2 vs 40 pass@10)', 'VERIFIED quote; context'),
    ('arc2', 'mccocoful', '2026-08-06T09:10', "you can deduce the tools used: arc-python-executor, commit, augmenter",
     'NVIDIA released ~207K agentic ARC SFT traces with a python executor + commit tool; nvbanana (NVIDIA team) plausibly SFTs a smaller model on tool-use traces',
     'claim by rank-661 user; dataset card VERIFIED (HF nvidia/Nemotron-SFT-ARC-AGI-v1)'),
    ('arc2', 'andy2709', '2026-10-05T04:40', "I could only do 1 pass. I had a custom intervention logic to force the model to stop reasoning and commit with a solution grid after 49k tokens.",
     'pure single-pass forced-commit Qwen3.8-27B = our harness; it scored 22.50 / 23.33 public (his screenshot)', 'VERIFIED quote + screenshot'),
    ('arc2', 'andy2709', '2026-10-05T04:40', "Those 2 submissions used pure reasoning, which is also quite token-inefficient. I think you could solve many more tasks within 12 hours by implementing a simple harness.",
     '#17 says pure reasoning is token-inefficient; a harness is the fix', 'VERIFIED quote'),
    ('arc2', 'andy2709', '2026-10-22T07:26', "I need to read ~180 GB from `/kaggle/input`.",
     '~180 GB matches Intel Qwen3.8-Flash-Next-W4A16-AutoRound (181,240,433,939 B incl. 102.4 GB BF16 n-gram/PLE shard) => #17 very likely serves Flash-Next',
     'VERIFIED quote; model identity inferred (medium-high)'),
    ('arc2', 'andy2709', '2026-10-22T07:26', "after loading: kvcache allocation, mtp draft setup, cuda graphs for decode captured",
     'sglang + MTP speculative decoding + CUDA graphs', 'VERIFIED quote'),
    ('arc2', 'nisshokuitsuki', '2026-10-18T06:59', "FN with an acceleration (eg. quant?) might reach a better score according to my experiments, by letting it work as an agent",
     '#9: quantized Flash-Next in agent (tool-use) mode beats plain reasoning in their tests', 'VERIFIED quote'),
    ('arc2', 'nisshokuitsuki', '2026-10-22T06:57', "the reading of ~110 GiB data has not completed",
     '#9 reads ~110 GiB at start (= 4 TP ranks x ~27.6 GiB Qwen3.8-27B-FP8, or a Flash-Next W4 + FP8-PLE build); public models: Qwen3.8-27B FP8 + DFlash2 + DSpark drafters (uploaded 10-02..10-04)',
     'VERIFIED quote; interpretation medium'),
    ('arc2', 'nisshokuitsuki', '2026-10-22T07:14', "degrades in a ~10 pt lower score",
     '#9 score is compute-elastic: losing ~1-2 h of 12 h costs ~10 pts', 'VERIFIED quote'),
    ('arc2', 'jeroencottaar', '2026-10-22T05:46', "it scores 5-10% lower than before",
     '#1 Tufa: slower load (lost time) costs 5-10 pts => throughput-bound, uses full 12 h', 'VERIFIED quote'),
    ('arc2', 'shiiin9', '2026-10-23T08:10', "Resubmitting an identical notebook earlier moved our score by only ±0.4.",
     '#20: near-deterministic per-task outcomes => many samples + vote (or near-greedy decoding); far below our single-draw sd ~2.4',
     'VERIFIED quote; interpretation medium'),
    ('arc2', 'shiiin9', '2026-10-23T08:10', "- 57496708 (10-21 20:42 UTC): 59.31",
     '#20: 65.56 -> 59.31 / 58.61 under slow storage (-6 to -7 pts for an estimated 1-2 h lost)', 'VERIFIED quote'),
    ('arc2', 'notnitsuj', '2026-10-22T06:42', "instead of letting all 4 GPU processes read it from the slow GCS Fuse mount",
     '#22: four GPU processes read the weights (TP4 ranks or 4 data-parallel replicas)', 'VERIFIED quote; interpretation medium'),
    ('arc2', 'notnitsuj', '2026-10-22T06:42', "My submissions lately have been focusing solely on inference performance, so intuitively a faster run with more tokens generated should not lead to a ~10-point regression.",
     '#22: score scales with generated tokens; recent work = inference-throughput engineering', 'VERIFIED quote; strong'),
    ('arc2', 'quarkliu', '2026-10-21T17:51', "I just run as many attempts as I can until 12h budget.",
     '#14: repeated attempts per task until time runs out (resample + aggregate), not one long capped attempt', 'VERIFIED quote; strong'),
    ('arc2', 'quarkliu', '2026-10-16T09:35', "I don't believe posttraining is needed to achieve30%-40%",
     '#14: base model + harness is enough for 30-40', 'VERIFIED quote'),
    ('arc2', 'quarkliu', '2026-10-17T11:38', "I believe SFT on LLM works, (using cot trace from open-source large models)",
     '#14 hints at possible LoRA SFT on open-model CoT traces', 'VERIFIED quote; weak'),
    ('arc2', 'quarkliu', '2026-10-19T12:38', "LB seems to be a bit harder than CV, or the harness may be a little bit overfit to eval set.",
     '#14 uses a harness tuned on public eval', 'VERIFIED quote'),
    ('arc2', 'mikelou1', '2026-10-16T00:04', "Not a NVARC ensemble, as my program don't have time to do that.",
     '#12: pure LLM pipeline fills the 12 h', 'VERIFIED quote; strong'),
    ('arc2', 'mikelou1', '2026-10-16T00:04', "tiny kernel issue",
     '#12: an inference-kernel fix moved 40 -> 66 (CV said 60); kernel-level serving matters', 'VERIFIED quote'),
    ('arc2', 'mikelou1', '2026-10-19T04:33', "With some tricks and stuff I currently get around 79% ± 5% in CV runs.",
     '#12 CV 79 +- 5% (public eval, LB-ish environment)', 'VERIFIED quote (claim)'),
    ('arc2', 'mikelou1', '2026-10-20T03:00', "With time constraints at around 4xL4 speed I got Qwen to 87%",
     '#12: Qwen (27B or Flash-Next, unstated) at 4xL4 speed reaches 87% offline', 'VERIFIED quote (claim)'),
    ('arc2', 'mikelou1', '2026-10-23T04:33', "I'm no where near the top but I don't use distillation.",
     '#12: no distillation', 'VERIFIED quote'),
    ('arc2', 'darrenamadeusmartin', '2026-10-12T23:42', "our optimization also work on other GPUs as it fixes some issue that is present in the library code itself",
     '#8: patched inference library (vLLM/sglang) for speed', 'VERIFIED quote'),
    ('arc2', 'darrenamadeusmartin', '2026-10-19T05:19', "my team uses the public CV 120 problems and time limit of 6 hours",
     '#8 validates on 120 public-eval tasks in 6 h (= LB pace of 240 tasks / 12 h)', 'VERIFIED quote'),
    ('arc2', 'darrenamadeusmartin', '2026-10-19T04:39', "our cv also got scores easily above 75%",
     '#8 CV >75% (LB 73.47)', 'VERIFIED quote'),
    ('arc2', 'anlthms', '2026-10-18T19:43', "I was able to go from 35 to 45 by ensembling my NVARC-based solution with a Qwen3.8-27B run.",
     '#47: NVARC + Qwen3.8-27B ensemble = 45 (our design class)', 'VERIFIED quote'),
    ('arc2', 'anlthms', '2026-10-23T03:49', "a student that can fit into a single L4 probably makes the most sense. that way, the slow link between the GPUs doesn't hurt you.",
     'PCIe TP all-reduce is an L4x4 bottleneck; single-GPU replicas avoid it', 'VERIFIED quote (hypothesis)'),
    ('arc2', 'krisdreemurr', '2026-10-18T22:33', "median 70k tokens for pass@2 (so 35k per slot) gets %45 solves",
     '#101: Qwen harness 45% CV at 70K tokens/task (2 slots)', 'VERIFIED quote (claim)'),
    ('arc2', 'thedivineaurora', '2026-10-20T06:17', "more attempts certainly helps, as manier times attempts dont end up with a answer. but when done, theyre mostly right.",
     'natural finishes are high precision (our G2: 16/25 natural correct vs 9/72 forced)', 'VERIFIED quote (low-rank claim)'),
    ('arc2', 'thangnm1', '2026-10-06T16:10', "I just tried quantizing the model down to 68 GB, but it’s still very slow—much slower than Qwen Flash.",
     '#51: Flash-Next is fast on L4; dots3 280B too slow', 'VERIFIED quote'),
    ('arc2', 'ngyzly', '2026-10-07T15:49', "QLoRA fine-tuning a Qwen 4B model might be a good option.",
     '#13 member considers QLoRA on small models', 'VERIFIED quote; weak'),
    ('arc3', 'threerabbits', '2026-10-01T10:00', "I'm excited to see how high a score people can achieve by combining these three winning notebooks!",
     '#2 Yi-Chia on the ARC3 M2 Flash-Next notebooks; Yi-Chia then went 55.28 -> 77.22 on ARC2 (scored 10-04)', 'VERIFIED quote + LB history'),
    ('arc3', 'huikang', '2026-10-01T00:36', "All three run Tufa Labs' Duck harness on the Tufa ARC-AGI Framework (TAAF) and serve Qwen3.8-Flash-Next.",
     '10-01: complete public Flash-Next serving stacks (W4A16/NVFP4 + host-RAM PLE offload + MTP, ~950-1160 peak tok/s on one RTX Pro 6000) + Python-REPL Duck harness became available',
     'VERIFIED quote'),
    ('arc3', 'dzjiann', '2026-10-13T18:33', "I  foucus on 3.8-27B.",
     '#13 ARC Raiders: fine-tunes (SFT/RL) Qwen3.8-27B; Flash-Next training unstable', 'VERIFIED quote'),
    ('arc3', 'dzjiann', '2026-10-13T07:07', "I used QLoRA 4-bit + FSDP2 + PLE CPU Offload",
     '#13: QLoRA fine-tuning of Qwen3.8 models', 'VERIFIED quote'),
    ('arc3', 'cpmpml', '2026-09-20T11:31', "Similar thing happened in ARC AGI2 where our 30+ lead evaporated.",
     "nvbanana's ~30-pt lead erased once Qwen3.8 adopters arrived", 'VERIFIED quote'),
    ('arc3', 'mikelou1', '2026-10-11T03:44', "the scores don't change that much (usually ±1 only)",
     '#12: low run-to-run variance (posted in ARC3 forum; may refer to ARC3) => aggregation', 'VERIFIED quote; ARC2 attribution uncertain'),
]
out = []
for src, user, date, quote, tech, strength in H:
    m = find(src, user, date)
    assert quote in m['text'], (user, date, quote[:40])
    out.append(dict(forum=('arc-prize-2026-arc-agi-2' if src == 'arc2' else 'arc-prize-2026-arc-agi-3'), topic_id=m['tid'],
                    topic=m['title'], msg_id=m['mid'], author=m['name'], username=user, date_utc=m['date'],
                    author_arc2_lb=mem.get(user), quote=quote, technique_implied=tech, evidence=strength))
json.dump(out, open('analysis/hints_quoted.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(len(out), 'hints written')
