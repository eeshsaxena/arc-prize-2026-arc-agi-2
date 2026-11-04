#!/usr/bin/env python3
"""Continued-SFT of Qwen sft139 on difficulty-filtered hard tasks.

Path 2 ("reach") of the 2026-09-04 plan. difficulty_filter.py keeps the tasks
with the HIGHEST base-model test-answer NLL (hard.jsonl). Here we LoRA-SFT the
base to REDUCE that same NLL: loss is computed ONLY on the test-answer tokens —
exactly the quantity the filter scored. So the training objective and the
curriculum signal are the same measurement, which is the whole point (forum
733930, Ravindra: easy synthetic data doesn't move hard ARC-AGI-2).

Produces a NEW LoRA adapter on top of sft139. The Qwen arm then TTFTs from this
stronger base at judge time; this is NOT a submission by itself.

Config mirrors the public reproduction (733930, Koushik Rudra):
  LoRA r=256 + rslora, targets incl. embed_tokens/lm_head.

hard.jsonl carries only scores + instance_hash, so we JOIN back to out/raw/*.jsonl
for the actual grids. Run AFTER hard.jsonl exists and the GPU is free.

Usage (source env.sh first; add the qwen dir for shared primitives):
  source env.sh
  PYTHONPATH="$PYTHONPATH:$HOME/arc-prize-2026/qwen" \
    $PY continue_sft.py --model ../models --hard out/hard.jsonl --raw out/raw \
        --out out/sft_hard_lora --epochs 1 --lora-r 256 --max-seq 3072
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
import numpy as np
import torch

PAD_ID = 13          # <|endoftext|> in the 16-token grid vocab
IGN = -100


def build_model(model_path, lora_r, lora_alpha, grad_ckpt):
    """sft139 base + fresh LoRA. Same tokenizer surgery as qwen_arm.build_model
    (register user/assistant at existing ids 11/12; vocab stays 16, no resize)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tokenizers import AddedToken
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.add_tokens([AddedToken("user", normalized=False, special=False),
                    AddedToken("assistant", normalized=False, special=False)])
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, device_map={"": 0})
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, use_rslora=True,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                        "up_proj", "down_proj", "embed_tokens", "lm_head"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    return model, tok


def load_hard_tasks(hard_paths, raw_paths, limit=0):
    """hard.jsonl file(s) -> set(instance_hash); stream raw dir(s) and keep the
    matches. Accepts comma-separated lists so multiple filtered corpora (out +
    out2 + ...) train together. Returns full task records (with grids)."""
    if isinstance(hard_paths, str):
        hard_paths = [p for p in hard_paths.split(",") if p]
    if isinstance(raw_paths, str):
        raw_paths = [p for p in raw_paths.split(",") if p]
    keep = set()
    for hp in hard_paths:
        if not os.path.exists(hp):
            print(f"[sft] WARN hard file missing: {hp}", flush=True)
            continue
        with open(hp) as f:
            for line in f:
                line = line.strip()
                if line:
                    keep.add(json.loads(line)["instance_hash"])
    print(f"[sft] hard set: {len(keep)} instance_hashes from {len(hard_paths)} file(s)",
          flush=True)
    files = []
    for rp in raw_paths:
        files += ([rp] if os.path.isfile(rp)
                  else sorted(glob.glob(os.path.join(rp, "*.jsonl"))))
    tasks, seen = [], set()
    for fp in files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ih = rec.get("instance_hash")
                if ih in keep and ih not in seen:
                    seen.add(ih)
                    tasks.append(rec)
                    if limit and len(tasks) >= limit:
                        return tasks
    print(f"[sft] joined {len(tasks)}/{len(keep)} hard tasks to raw grids",
          flush=True)
    return tasks


def encode_example(rec, fmt, tok, max_seq):
    """Prompt = train pairs + test input; completion = test output. Loss only on
    the completion (labels = -100 over the prompt). Left-truncate the PROMPT if
    over budget so the answer always survives intact."""
    t0 = rec["test"][0]
    prompt = fmt.fmt_train(rec["train"]) + fmt.fmt_query([{"input": t0["input"]}])
    answer = fmt.fmt_reply([t0["output"]])
    p_ids = tok.encode(prompt)
    a_ids = tok.encode(answer)
    if len(a_ids) >= max_seq:              # pathological huge answer -> skip
        return None
    if len(p_ids) + len(a_ids) > max_seq:
        p_ids = p_ids[-(max_seq - len(a_ids)):]   # keep the tail of the prompt
    input_ids = p_ids + a_ids
    labels = [IGN] * len(p_ids) + a_ids
    return {"input_ids": input_ids, "labels": labels}


class Collator:
    """Pad input_ids with PAD_ID, labels with -100, build attention_mask."""
    def __call__(self, feats):
        m = max(len(f["input_ids"]) for f in feats)
        ii, lb, am = [], [], []
        for f in feats:
            n = len(f["input_ids"])
            pad = m - n
            ii.append(f["input_ids"] + [PAD_ID] * pad)
            lb.append(f["labels"] + [IGN] * pad)
            am.append([1] * n + [0] * pad)
        return {"input_ids": torch.tensor(ii, dtype=torch.long),
                "labels": torch.tensor(lb, dtype=torch.long),
                "attention_mask": torch.tensor(am, dtype=torch.long)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hard", default="out/hard.jsonl")
    ap.add_argument("--raw", default="out/raw")
    ap.add_argument("--out", default="out/sft_hard_lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lora-r", type=int, default=256)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=3072)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qwen-dir", default=os.path.expanduser("~/arc-prize-2026/qwen"))
    args = ap.parse_args()

    sys.path.insert(0, args.qwen_dir)
    from arc_loader import QwenFormatter
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    model, tok = build_model(args.model, args.lora_r, args.lora_alpha, args.grad_ckpt)
    fmt = QwenFormatter(tok)

    tasks = load_hard_tasks(args.hard, args.raw, args.limit)
    t0 = time.time()
    rows, skipped = [], 0
    for rec in tasks:
        ex = encode_example(rec, fmt, tok, args.max_seq)
        if ex is None:
            skipped += 1
            continue
        rows.append(ex)
    print(f"[sft] {len(rows)} examples ({skipped} skipped) in "
          f"{time.time()-t0:.0f}s", flush=True)
    if not rows:
        print("[sft] nothing to train on"); return
    ds = Dataset.from_list(rows)

    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, num_train_epochs=args.epochs,
        max_steps=args.max_steps, learning_rate=args.lr, warmup_steps=20,
        lr_scheduler_type="cosine", optim="adamw_8bit", bf16=True,
        logging_steps=10, save_strategy="steps", save_steps=500, save_total_limit=2,
        gradient_checkpointing=False, report_to=[], dataloader_num_workers=4)

    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=Collator())
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[sft] DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
