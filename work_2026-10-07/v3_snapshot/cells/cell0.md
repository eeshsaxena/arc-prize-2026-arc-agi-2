# v3 (arc-agi2-nvarc-v3): cheap-first queue + bounded leftover pass B

Built on our LB 30.14 notebook (`arc-agi2-nvarc-repro`). Pass A is the same pipeline with the same model, LoRA config, TTT augmentations, 16 decoded views, DFS threshold, caps and score_kgmon selection. What changed:

1. **Cheap-first queue** (cell 6): pass-A tasks are ordered by an estimated-work proxy (ported from lux `estimated_work`) instead of alphabetically, so a deadline cuts the most expensive tail. Same task set.
2. **Flush interval** (cell 6): the incremental pass-A `submission.json` flush runs every 600 s instead of 120 s.
3. **Bounded leftover pass B** (cells 5, 6, 8): after every pass-A worker has exited and only if at least 45 min remain, outputs whose pass-A pool has fewer than 2 distinct grids or a small kgmon top-1/top-2 margin are re-run on the 4 GPUs with new seeds (LoRA 137, train-aug 17, eval-aug 29, scoring +7), 24 views and min_prob 0.1, into a separate dump directory. Targets run cheap-first, except that outputs whose single pass-A grid came from at least 12 of the 16 views are queued last. No target starts with less than 23 min left and any pass-B worker still alive 21 min before the end is terminated, so pass B is gone at least 31 min before the 12 h limit. In the final cell, **attempt_1 is always pass-A's #1** wherever pass A has a candidate; only attempt_2 can become the best pooled (A+B) score_kgmon grid that differs from attempt_1. Where pass A has no candidate (attempt_1 would be the `[[0]]` placeholder), pass-B #1 and #2 fill both attempts. Outputs without pass-B dumps keep exactly the old attempts, and any pass-B or pooling error falls back to the pass-A-only submission.
4. **Deadline safety** (cells 6, 8): pass-A workers still alive 2 min after the end time (only possible inside an uncapped TTT whose decode would stop at once) are terminated, so the final cell keeps its buffer; unreadable dumps are skipped by every reader; in rerun mode a failure of the final cell keeps the starter's complete submission.json instead of raising.

The Chinese notes below describe the v38 parent. Their statement that `starter.py`, result writing, the queue strategy and the submission logic are unchanged applies to v38 only; v3 changes all of them as listed above.

---

# v38 — 基于原始 33.89 baseline 的最小性能补丁

本 notebook 以 `baseline_LB33.89_failed-in-aimo.ipynb` 为母版：**保留原有 9 个 cell、原 metadata、模型路径、竞赛输入、4×L4 并行、128 条 task-time 训练增强、16 条推理增强、LoRA 参数、解码阈值、候选聚合和 submission schema。**

仅在原 `arc_solver.py` 的两个 logits 热点中做定点替换：

1. `turbo_dfs`：仍对同一组 12 个 ARC token 使用同样的 NLL、阈值、候选排序与 DFS；仅把 full-vocabulary logits 的归一化留在 GPU，并只把 12 个 token 的结果传回 CPU。
2. `calc_scores`：仍使用同一 teacher-forced NLL 作为重排序分数；仅在 GPU 上 gather 目标 token 并关闭未被消费的 KV cache。

没有缩短或延长原 `global_end_time = now + 12h − 10min`，也没有改动 `starter.py`、结果写入、队列策略或提交逻辑。该版本的目的仅是减少 CPU↔GPU logits 传输与多余 KV cache 写入，从而在**不增加时间预算**的前提下提高已完成任务覆盖率。