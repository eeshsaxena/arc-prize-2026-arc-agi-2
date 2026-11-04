#!/usr/bin/env python3
"""Model-based difficulty filter for generated ARC tasks.

The forum lesson (ARC-AGI-2 discussion 733930, Ravindra): continued-SFT only
helps if the synthetic data is HARD *for the current model*. The generator's
built-in difficulty is a surface heuristic (grid size / palette) that "doesn't
know what the rule does", so we re-score every generated task with the actual
fine-tuned Qwen (sft139) and keep the ones it models WORST.

Signal = teacher-forced per-token NLL of the true test output given the
few-shot prompt (train pairs + test input), encoded EXACTLY as in training
(QwenFormatter, custom 16-token grid vocab). No TTFT, no LoRA: we score the
base checkpoint, because we want tasks the base model doesn't already predict
well — that's the curriculum signal for a continued-SFT corpus.

  high per-token NLL  -> model is uncertain / wrong  -> KEEP (hard)
  low  per-token NLL  -> model already nails it       -> drop (too easy)

GPU step: run AFTER the Qwen eval run frees the V100 (it needs the whole card).
Reads raw JSONL shards from gen_tasks.py, writes scored.jsonl (all tasks +
nll_per_tok) and hard.jsonl (the kept subset). Resumable by instance_hash.

Usage (source env.sh first, and add the qwen dir for the shared primitives):
  source env.sh
  PYTHONPATH="$PYTHONPATH:$HOME/arc-prize-2026/qwen" \
    $PY difficulty_filter.py --model ../models --tasks out/raw \
        --out out/scored.jsonl --keep-frac 0.5 --max-seq 2048
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np
import torch


@torch.no_grad()
def fast_scores(queries, answers, tok, model):
    """Teacher-forced total NLL of each answer given its prompt, batched with
    use_cache=False (no KV cache -> no OOM -> big batches -> ~10-20x faster than
    the use_cache=True calc_scores). Same math as qwen_arm.calc_scores."""
    dev = next(model.parameters()).device
    PAD = 13
    bqt, bat, bt = [], [], []
    for q, a in zip(queries, answers):
        qt = tok.encode(q); at = tok.encode(a)
        bqt.append(qt); bat.append(at); bt.append(qt + at)
    max_len = max(len(t) for t in bt)
    ids = torch.tensor([t + [PAD] * (max_len - len(t)) for t in bt], device=dev, dtype=torch.long)
    lsm = model(input_ids=ids, use_cache=False).logits.float().log_softmax(-1)
    out = []
    for i, (qt, at) in enumerate(zip(bqt, bat)):
        ql = len(qt)
        al = lsm[i, ql - 1:ql - 1 + len(at)]
        idx = torch.tensor(at, device=al.device)
        out.append(-al[torch.arange(len(at), device=al.device), idx].sum().item())
    return out


def load_base(model_path):
    """Base sft139 for scoring — same tokenizer surgery as qwen_arm.build_model
    (register 'user'/'assistant' at existing ids 11/12; no resize), but NO LoRA."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tokenizers import AddedToken
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.add_tokens([AddedToken("user", normalized=False, special=False),
                    AddedToken("assistant", normalized=False, special=False)])
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, device_map={"": 0})
    model.eval()
    return model, tok


def iter_tasks(tasks_path):
    files = ([tasks_path] if os.path.isfile(tasks_path)
             else sorted(glob.glob(os.path.join(tasks_path, "*.jsonl"))))
    for fp in files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)



@torch.no_grad()
def fast_calc_scores(queries, answers, tok, model, PAD_ID=13):
    """calc_scores but use_cache=False (no KV cache: scoring is one forward, not
    generation) -> lower memory, allows a bigger batch, much faster. vocab is 16
    so full logits are tiny. Returns total answer NLL per (query, answer)."""
    bqt, bat, bt, bl = [], [], [], []
    for q, a in zip(queries, answers):
        qt = tok.encode(q); at = tok.encode(a)
        bqt.append(qt); bat.append(at); bt.append(qt + at); bl.append(len(qt + at))
    m = max(bl)
    input_ids = torch.tensor([t + [PAD_ID] * (m - len(t)) for t in bt],
                             device=model.device)
    logits = model(input_ids=input_ids, use_cache=False,
                   return_dict=True).logits.float().cpu().log_softmax(-1)
    out = []
    for lg, qt, at in zip(logits, bqt, bat):
        ql = len(qt)
        al = lg[ql - 1:ql - 1 + len(at)]
        out.append(-al[torch.arange(len(at)), at].sum().item())
    return out


def scores_with_oom_retry(scorer, qs, ans, tok, model):
    """calc_scores over a list, halving the batch on CUDA OOM so an unattended
    run never dies on a memory spike (KV cache from use_cache=True). Returns
    NLLs in input order."""
    import torch
    try:
        return scorer(qs, ans, tok, model)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(qs) == 1:
            raise
        mid = len(qs) // 2
        print(f"[filter] OOM at batch {len(qs)} -> splitting", flush=True)
        return (scores_with_oom_retry(scorer, qs[:mid], ans[:mid], tok, model)
                + scores_with_oom_retry(scorer, qs[mid:], ans[mid:], tok, model))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True, help="raw jsonl dir or file")
    ap.add_argument("--out", default="out/scored.jsonl")
    ap.add_argument("--keep-frac", type=float, default=0.5,
                    help="fraction of hardest tasks to write to hard.jsonl")
    ap.add_argument("--min-nll", type=float, default=None,
                    help="alt to keep-frac: absolute per-token NLL threshold")
    ap.add_argument("--max-seq", type=int, default=2048,
                    help="skip tasks whose prompt+answer exceeds this")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--sample-frac", type=float, default=1.0, help="deterministic subsample fraction by instance_hash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-kv-cache", action="store_true", help="use_cache=False fast scorer (bigger batch, faster)")
    ap.add_argument("--qwen-dir", default=os.path.expanduser("~/arc-prize-2026/qwen"))
    args = ap.parse_args()

    sys.path.insert(0, args.qwen_dir)              # arc_loader + qwen_arm live here
    from arc_loader import QwenFormatter
    from qwen_arm import calc_scores, PAD_ID       # noqa: F401  (verbatim scorer)

    model, tok = load_base(args.model)
    fmt = QwenFormatter(tok)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):                   # resume
        with open(args.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["instance_hash"])
                except Exception:
                    pass
    print(f"[filter] resuming past {len(done)} scored tasks", flush=True)

    fout = open(args.out, "a")
    t0, n, skipped = time.time(), 0, 0
    batch = []                                     # (rec, query_text, answer_text)

    def flush(batch):
        nonlocal n
        if not batch:
            return
        qs = [b[1] for b in batch]
        ans = [b[2] for b in batch]
        nlls = fast_scores(qs, ans, tok, model)  # use_cache=False, batched
        for (rec, _, ans_text), nll in zip(batch, nlls):
            ntok = max(len(tok.encode(ans_text)), 1)
            rec_out = {"instance_hash": rec["instance_hash"],
                       "generator_hash": rec.get("generator_hash"),
                       "difficulty": rec.get("difficulty"),
                       "nll": float(nll), "ans_tok": ntok,
                       "nll_per_tok": float(nll) / ntok}
            fout.write(json.dumps(rec_out, separators=(",", ":")) + "\n")
            n += 1
        fout.flush()

    for rec in iter_tasks(args.tasks):
        if args.limit and (n + len(batch)) >= args.limit:
            break
        ih = rec["instance_hash"]
        if args.sample_frac < 1.0 and (int(ih[:8], 16) % 10000) >= args.sample_frac * 10000:
            continue
        if ih in done:
            continue
        train, test = rec["train"], rec["test"]
        t0_pair = test[0]
        query = fmt.fmt_train(train) + fmt.fmt_query([{"input": t0_pair["input"]}])
        answer = fmt.fmt_reply([t0_pair["output"]])
        if len(tok.encode(query)) + len(tok.encode(answer)) > args.max_seq:
            skipped += 1
            continue
        batch.append((rec, query, answer))
        if len(batch) >= args.batch:
            flush(batch); batch = []
            if n % 200 == 0:
                r = n / max(time.time() - t0, 1e-9)
                print(f"[filter] scored {n} | {r:.1f}/s | skipped {skipped}",
                      flush=True)
    flush(batch)
    fout.close()
    print(f"[filter] DONE scored {n} tasks ({skipped} too long) "
          f"in {(time.time()-t0)/60:.1f} min", flush=True)

    # ---- selection: write the hardest subset -------------------------------
    rows = [json.loads(l) for l in open(args.out)]
    if not rows:
        print("[filter] no rows to select from"); return
    npt = np.array([r["nll_per_tok"] for r in rows])
    if args.min_nll is not None:
        keep_mask = npt >= args.min_nll
        thr = args.min_nll
    else:
        thr = float(np.quantile(npt, 1.0 - args.keep_frac))
        keep_mask = npt >= thr
    hard_path = os.path.join(os.path.dirname(args.out) or ".", "hard.jsonl")
    kept = [r for r, k in zip(rows, keep_mask) if k]
    with open(hard_path, "w") as f:
        for r in kept:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"[filter] nll_per_tok: min={npt.min():.3f} med={np.median(npt):.3f} "
          f"max={npt.max():.3f} | threshold={thr:.3f}", flush=True)
    print(f"[filter] kept {len(kept)}/{len(rows)} hard tasks -> {hard_path}",
          flush=True)


if __name__ == "__main__":
    main()
