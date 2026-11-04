#!/usr/bin/env python3
"""EXP-Q tokenizer gate: the 48 G2c prompts must tokenize identically with every arm's tokenizer files.

  /workspace/venv/bin/python /workspace/kit/tok_gate.py /workspace/models/fp8 /workspace/models/cyankiwi_awq /workspace/models/redhat_int4
"""
import json, os, sys

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
from qwen_phase import build_text  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def ids_of(tok, msgs):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                   reasoning_effort="xhigh")
    return text, tok(text, add_special_tokens=False)["input_ids"]


def main():
    dirs = sys.argv[1:]
    tasks = json.load(open(os.path.join(KIT, "arc-agi_evaluation2_challenges.json")))
    keys = json.load(open(os.path.join(KIT, "g2c_targets.json")))
    toks = {d: AutoTokenizer.from_pretrained(d) for d in dirs}
    bad = 0
    for k in keys:
        tid, idx = k.rsplit("_", 1)
        msgs = [{"role": "user", "content": build_text(tasks[tid], int(idx))}]
        res = {d: ids_of(t, msgs) for d, t in toks.items()}
        texts = {r[0] for r in res.values()}
        idss = {tuple(r[1]) for r in res.values()}
        if len(texts) != 1 or len(idss) != 1:
            bad += 1
            print(f"MISMATCH {k}: {len(texts)} distinct prompt texts, {len(idss)} distinct id lists")
    # also the special tokens our harness relies on
    for name in ("<think>", "</think>", "<|im_end|>"):
        got = {d: t.convert_tokens_to_ids(name) for d, t in toks.items()}
        if len(set(got.values())) != 1:
            bad += 1
            print("MISMATCH special token", name, got)
    print("TOKENIZER_GATE_OK" if bad == 0 else f"TOKENIZER_GATE_FAIL ({bad})")


if __name__ == "__main__":
    main()
