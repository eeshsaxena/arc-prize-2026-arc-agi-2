"""Volta-adapted Qwen arm: NVARC's per-puzzle LoRA-TTFT + turbo_dfs decoding,
rebuilt on plain transformers + peft + SDPA attention so it runs on a V100
(sm_70), which FlashAttention-2 / unsloth do not support.

Only three things changed vs the original arc_solver.py:
  1. model load: unsloth.FastLanguageModel -> transformers.AutoModelForCausalLM
     (attn_implementation="sdpa", bf16, local_files_only).
  2. LoRA: FastLanguageModel.get_peft_model -> peft.LoraConfig + get_peft_model.
  3. trainer: UnslothTrainer -> transformers.Trainer (+ the same completion-only
     collator); the 4-GPU multiprocessing queue -> a single-GPU loop.
turbo_dfs / inference_turbo_dfs / calc_scores are copied verbatim (pure HF).

NOT YET GPU-TESTED. First run on the V100 is a supervised feasibility/memory
pass: expect to tune MAX_SEQ_LEN / gradient_checkpointing for 16 GB.
"""
import os, io, gc, time, bz2, pickle, logging, argparse
from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForLanguageModeling)
from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                  set_peft_model_state_dict)
from arc_loader import ArcDataset, QwenFormatter

logging.disable(logging.WARNING)

ARC_VOCAB = {str(i): i for i in range(10)}
ARC_VOCAB.update({"Ċ": 10, "<|im_end|>": 15})
ARC_TOKENS = list(ARC_VOCAB.values())
USER_TOKEN_ID = 11
ASSISTANT_TOKEN_ID = 12
PAD_ID = 13
EOS_ID = 15


class QwenDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    def torch_call(self, examples):
        batch = super().torch_call(examples)
        for i in range(len(examples)):
            labels = batch["input_ids"][i].clone()
            user_start_idx = np.where(labels == USER_TOKEN_ID)[0].tolist()
            assistant_start_idx = np.where(labels == ASSISTANT_TOKEN_ID)[0].tolist()
            start_idx = sorted(user_start_idx + assistant_start_idx)
            end_idx = np.where(labels == EOS_ID)[0]
            batch["labels"][i, :] = -100
            for j, (start, end) in enumerate(zip(start_idx, end_idx)):
                assert start < end
                if j % 2 == 1:
                    start += 2
                    end += 1
                    batch["labels"][i, start:end] = labels[start:end]
        return batch


# ---- decoding / scoring: verbatim from arc_solver.py (pure HF, Volta-safe) ----
def turbo_dfs(model, logits, max_new_tokens, max_score, scores, pos, cache, start_time, end_time):
    n = logits.size(0)
    nll = torch.tensor(scores, dtype=torch.float32).view(n, 1) - logits.float().cpu().log_softmax(-1)
    suffixes = defaultdict(list)
    candidates = dict()
    for i in range(n):
        candidates[i] = []
        for t in ARC_TOKENS:
            score = nll[i, t].item()
            if score < max_score:
                if t == EOS_ID:
                    suffixes[i].append((score, [t]))
                elif max_new_tokens > 1:
                    candidates[i].append((score, t))
    for i in range(n):
        candidates[i] = sorted(candidates[i], key=lambda x: x[0])
    while time.time() - start_time < 540 and time.time() < end_time:
        batch_tokens, batch_scores, num_alive_beams = [], [], 0
        for i in range(n):
            if len(candidates[i]) == 0:
                batch_tokens.append(PAD_ID); batch_scores.append(1000)
            else:
                score, t = candidates[i].pop(0)
                batch_tokens.append(t); batch_scores.append(score); num_alive_beams += 1
        if num_alive_beams == 0:
            break
        outputs = model(
            input_ids=torch.tensor(batch_tokens, device=model.device, dtype=torch.long).view(-1, 1),
            position_ids=torch.full((n, 1), pos, device=model.device),
            past_key_values=cache, return_dict=True, use_cache=True,
        )
        next_suffixes = turbo_dfs(model, outputs.logits[:, -1], max_new_tokens - 1,
                                  max_score, batch_scores, pos + 1,
                                  outputs.past_key_values, start_time, end_time)
        for batch_id, beams in next_suffixes.items():
            for score, suffix_tokens in beams:
                suffix_tokens.insert(0, batch_tokens[batch_id])
                suffixes[batch_id].append((score, suffix_tokens))
    return suffixes


@torch.no_grad()
def inference_turbo_dfs(model, prefix_tokens, max_new_tokens, max_score, end_time):
    input_ids = torch.tensor(prefix_tokens, device=model.device, dtype=torch.long)
    outputs = model(input_ids=input_ids, return_dict=True, use_cache=True)
    suffixes = turbo_dfs(model, outputs.logits[:, -1], max_new_tokens, max_score,
                         [0.0] * input_ids.size(0), input_ids.size(1),
                         outputs.past_key_values, time.time(), end_time)
    return [(bid, sorted(beams, key=lambda x: x[0])) for bid, beams in suffixes.items()]


@torch.no_grad()
def calc_scores(queries, answers, tokenizer, model):
    bqt, bat, bt, bl = [], [], [], []
    for query, answer in zip(queries, answers):
        qt = tokenizer.encode(query); at = tokenizer.encode(answer)
        bqt.append(qt); bat.append(at); bt.append(qt + at); bl.append(len(qt + at))
    max_len = max(bl)
    input_ids = torch.tensor([t + [PAD_ID] * (max_len - len(t)) for t in bt],
                             device=model.device, dtype=torch.long)
    logits = model(input_ids=input_ids, return_dict=True, use_cache=True).logits.float().cpu().log_softmax(-1)
    result = []
    for lg, qt, at in zip(logits, bqt, bat):
        ql = len(qt)
        al = lg[ql - 1:ql - 1 + len(at)]
        result.append(-al[torch.arange(len(at)), at].sum().item())
    return result


# ---------------------------- single-GPU driver ----------------------------
def build_model(model_path, max_seq_length, grad_ckpt):
    # 4-bit QLoRA: base weights ~3.5GB (vs 6.9GB bf16) so Qwen fits in a
    # V100 shared with other jobs. compute in bf16, nf4 + double-quant.
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    from tokenizers import AddedToken
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    # This custom grid vocab holds 'user'/'assistant' at ids 11/12, but the fast
    # tokenizer can't emit them from text ("user"->[]), so the role markers the
    # model was trained on go missing -> breaks label masking AND inference.
    # Registering them maps to the EXISTING ids 11/12 (vocab stays 16, no resize).
    tokenizer.add_tokens([AddedToken("user", normalized=False, special=False),
                          AddedToken("assistant", normalized=False, special=False)])
    # bf16 (NOT 4-bit): Volta lacks fast int4 kernels so QLoRA is slow here;
    # on the exclusive 16GB V100 bf16 fits and runs at native speed.
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True, device_map={"": 0},
    )
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=64, lora_alpha=32, lora_dropout=0.0, bias="none", use_rslora=True,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                        "up_proj", "down_proj", "embed_tokens", "lm_head"],
    )
    model = get_peft_model(model, lora)
    return model, tokenizer


@torch.inference_mode()
def greedy_generate(model, prefix_tokens, max_new_tokens):
    """Argmax decode — always yields one grid, for the fallback path."""
    dev = next(model.parameters()).device
    cur = torch.tensor([prefix_tokens], device=dev)
    past, out = None, []
    for _ in range(max_new_tokens):
        res = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = res.past_key_values
        nxt = int(res.logits[0, -1].argmax())
        out.append(nxt)
        if nxt == 15:  # <|im_end|>
            break
    return out


def greedy_fallback(eval_ds, test_id_to_subkeys, puzzle_ds_multi, formatter,
                    tokenizer, model, max_new_tokens, out_dir, max_seq_length, end_time):
    """For any test with NO turbo_dfs candidate, emit a greedy best-effort grid
    so every test has >=1 candidate (nothing lost). beam_score=999 marks it a
    low-confidence fallback so it never outranks a real DFS candidate."""
    import gc
    gc.collect(); torch.cuda.empty_cache()
    for _tid, sks in test_id_to_subkeys.items():
        if not sks:
            continue
        if any(os.path.exists(os.path.join(out_dir, s)) for s in sks):
            continue
        sk = sks[0]
        try:
            gc.collect(); torch.cuda.empty_cache()
            ptoks = [tokenizer.encode(eval_ds.get(sk, formatter)["input"])]
            array = None
            for _sid, _sb in inference_turbo_dfs(model, ptoks, max_new_tokens, 1000.0, end_time):
                for _bs, _toks in _sb:
                    array = formatter.convert_tokens_to_array(_toks)
                    if array is not None:
                        break
                if array is not None:
                    break
            if array is None:
                continue
            solution = puzzle_ds_multi.invert_mod(array, sk, inv_perm=True)
            bk = sk.split(".")[0]
            ad = ArcDataset(keys=[bk], queries={bk: puzzle_ds_multi.queries.get(bk)},
                            replies={bk: [solution.tolist()]})
            ad = ad.augment(seed=hash(bk) % 1024**2)
            ad = ad.cut_to_len(formatter=formatter, name="input",
                               max_len=max_seq_length - max_new_tokens)
            aug_scores = []
            for s in ad.as_list(formatter):
                aug_scores += calc_scores([s["input"]], [s["reply"]], tokenizer, model)
            decoded = [{"beam_score": 999.0, "score_aug": aug_scores, "solution": solution}]
            with bz2.BZ2File(os.path.join(out_dir, sk), "w") as f:
                pickle.dump(decoded, f)
            print(f"[qwen] greedy-fallback candidate for {sk}", flush=True)
        except Exception as e:
            print(f"[qwen] fallback failed for {sk}: {type(e).__name__}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", required=True, help="ARC test challenges json")
    ap.add_argument("--out", default="inference_outputs")
    ap.add_argument("--max-seq-length", type=int, default=8192)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1, help="cap TTFT steps (-1 = full epoch)")
    ap.add_argument("--time-budget", type=float, default=1e9, help="seconds")
    ap.add_argument("--limit", type=int, default=0, help="only first N puzzles (debug)")
    args = ap.parse_args()

    end_time = time.time() + args.time_budget
    os.makedirs(args.out, exist_ok=True)

    model, tokenizer = build_model(args.model, args.max_seq_length, args.grad_ckpt)
    default_weights = {k: v.clone().detach()
                       for k, v in get_peft_model_state_dict(model, adapter_name="default").items()}
    collator = QwenDataCollatorForCompletionOnlyLM(tokenizer=tokenizer, mlm=False)
    formatter = QwenFormatter(tokenizer=tokenizer)
    max_new_tokens = formatter.max_new_tokens()
    max_score = -np.log(0.03)  # relaxed: recover large-output tasks

    train_args = dict(
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        num_train_epochs=1, max_steps=args.max_steps, warmup_steps=2, max_grad_norm=1.0,
        learning_rate=5e-5, optim="adamw_8bit", weight_decay=0.0,
        lr_scheduler_type="cosine", seed=42, report_to="none",
        save_strategy="no", logging_strategy="no", bf16=True,
        dataloader_num_workers=0, gradient_checkpointing=False,  # done in build_model (kbit)
        remove_unused_columns=False,
    )
    # Drop any args this transformers version doesn't accept (5.x renamed several).
    import inspect
    _valid = set(inspect.signature(TrainingArguments.__init__).parameters)
    _dropped = [k for k in train_args if k not in _valid]
    if _dropped:
        print(f"[qwen] dropping unsupported TrainingArguments: {_dropped}")
    train_args = {k: v for k, v in train_args.items() if k in _valid}

    arc_test = ArcDataset.from_file(args.test)
    keys = sorted(arc_test.keys)
    if args.limit:
        keys = keys[:args.limit]
    # resume markers live in a SIBLING dir so --out holds only dump files
    # (load_qwen_dump iterates --out and bz2-opens every entry).
    done_dir = args.out.rstrip("/\\") + "_state"
    os.makedirs(done_dir, exist_ok=True)

    for kn, key in enumerate(keys):
        if time.time() > end_time:
            print("[qwen] global time budget hit"); break
        if os.path.exists(os.path.join(done_dir, key)):
            print(f"[qwen] skip {key} (already done)"); continue
        start_time = time.time()
        try:
            torch.cuda.reset_peak_memory_stats()
            set_peft_model_state_dict(model, {k: v.clone() for k, v in default_weights.items()},
                                      adapter_name="default")
            model.train()

            puzzle_ds = arc_test.change_keys([key])
            train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=1)
            train_ds = train_ds.cut_to_len(formatter=formatter, name="text", max_len=args.max_seq_length)
            rows = [{"input_ids": tokenizer.encode(e["text"])} for e in train_ds.as_list(formatter)]

            with io.StringIO() as buf, redirect_stdout(buf), redirect_stderr(buf):
                trainer = Trainer(model=model, args=TrainingArguments(output_dir=args.out + "/_t", **train_args),
                                  train_dataset=Dataset.from_list(rows), data_collator=collator)
                stats = trainer.train()
                del trainer
            model.eval()
            for _p in model.parameters():      # free TTFT gradients before decode
                _p.grad = None
            gc.collect(); torch.cuda.empty_cache()
            mb = torch.cuda.max_memory_allocated() // 1024**2
            cur = torch.cuda.memory_allocated() // 1024**2
            torch.cuda.reset_peak_memory_stats()
            print(f"[qwen {kn+1}/{len(keys)}] {key} trained ({mb}MB peak, {cur}MB after cleanup) loss={stats.training_loss:.3f}")

            puzzle_ds_multi = puzzle_ds.split_multi_replies()
            eval_ds = puzzle_ds_multi.augment(n=2, seed=2)
            eval_ds = eval_ds.cut_to_len(formatter=formatter, name="input", max_len=args.max_seq_length - max_new_tokens)

            test_id_to_subkeys = defaultdict(list)
            for subkey in sorted(eval_ds.keys):
                test_id_to_subkeys[subkey.split(".")[0].split("_")[1]].append(subkey)
            batches = []
            for _tid, sk in test_id_to_subkeys.items():
                for pair in ([0, 4], [2, 6], [8, 12], [10, 14]):
                    b = []
                    for off in pair:
                        b.extend(sk[off:off + 2])
                    batches.append(b)

            with torch.inference_mode():
                known_scores = {}
                all_subkeys = [sk for b in batches for sk in b]
                for subkey in all_subkeys:
                    if time.time() - start_time > 1200 or time.time() > end_time:
                        print(f"[qwen] per-puzzle timeout for {key}"); break
                    # ONE prompt per call: batched prompts differ in length
                    # (rotations change token count) -> torch.tensor ragged crash
                    ptoks = [tokenizer.encode(eval_ds.get(subkey, formatter)["input"])]
                    for _sid, scored_beams in inference_turbo_dfs(model, ptoks, max_new_tokens, max_score, end_time):
                        bk = subkey.split(".")[0]
                        decoded = []
                        for beam_score, toks in scored_beams:
                            array = formatter.convert_tokens_to_array(toks)
                            if array is None:
                                continue
                            solution = puzzle_ds_multi.invert_mod(array, subkey, inv_perm=True)
                            gid = (bk, tuple(map(tuple, solution)))
                            if gid in known_scores:
                                aug_scores = known_scores[gid]
                            else:
                                ad = ArcDataset(keys=[bk], queries={bk: puzzle_ds_multi.queries.get(bk)},
                                                replies={bk: [solution.tolist()]})
                                ad = ad.augment(seed=hash(bk) % 1024**2)
                                ad = ad.cut_to_len(formatter=formatter, name="input", max_len=args.max_seq_length - max_new_tokens)
                                aq, aa = [], []
                                for s in ad.as_list(formatter):
                                    aq.append(s["input"]); aa.append(s["reply"])
                                aug_scores = []      # batch-1 to bound memory (16GB card)
                                for _j in range(len(aq)):
                                    aug_scores += calc_scores(aq[_j:_j+1], aa[_j:_j+1], tokenizer, model)
                                known_scores[gid] = aug_scores
                            decoded.append({"beam_score": beam_score, "score_aug": aug_scores, "solution": solution})
                        if decoded:
                            with bz2.BZ2File(os.path.join(args.out, subkey), "w") as f:
                                pickle.dump(decoded, f)
                pass  # fallback disabled; relaxed max_score handles coverage
        except Exception as e:
            import traceback
            print(f"[qwen] ERROR on {key}: {type(e).__name__}: {e}")
            traceback.print_exc()
        open(os.path.join(done_dir, key), "w").close()
        print(f"[qwen] finished {key} in {time.time()-start_time:.1f}s")

    open(os.path.join(done_dir, "_ALL_DONE"), "w").close()
    print("[qwen] ALL puzzles processed")


if __name__ == "__main__":
    main()
