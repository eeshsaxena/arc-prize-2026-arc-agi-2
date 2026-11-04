"""Render Mode R / Mode A prompts with the real Qwen3.8 chat template and count tokens (offline check).

Usage: python -I check_render.py <port_dir> <chat_template.jinja> <tokenizer.json> <challenges.json> <out_dir>
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1])
import arc_code_harness as H  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

render = H.make_renderer(sys.argv[2])
tok = Tokenizer.from_file(sys.argv[3])
ch = json.load(open(sys.argv[4], encoding="utf-8"))
out_dir = sys.argv[5]
os.makedirs(out_dir, exist_ok=True)
tid = sorted(ch)[0]
task = ch[tid]

p_r = H.refine_prompt(task, [], render)
cand = H.Candidate(code="def transform(grid):\n    return grid\n", train_score=0.42, verified=False,
                   test_grids=[None], source="R1", feedback="Example 1: wrong output shape: yours is 3x3, expected 5x5.")
p_r2 = H.refine_prompt(task, [cand, cand], render)

msgs = [{"role": "system", "content": H.A_SYSTEM},
        {"role": "user", "content": H.A_USER.format(problem=H.problem_text(task))},
        {"role": "assistant", "content": "", "reasoning_content": "Let me look at the sizes.",
         "tool_calls": [{"type": "function", "function": {"name": "python",
                                                          "arguments": {"code": "print(len(train))"}}}]},
        {"role": "tool", "content": "3\n[Round 1/12 done; 11 rounds and about 90K tokens left]"}]
p_a_keep = render(msgs, tools=H.A_TOOLS, preserve_thinking=True)
p_a_drop = render(msgs, tools=H.A_TOOLS, preserve_thinking=False)
p_a_final = render(msgs + [{"role": "user", "content": H.A_FINAL}], tools=H.A_TOOLS, enable_thinking=False)

for name, p in (("R_iter1", p_r), ("R_iter2", p_r2), ("A_keep", p_a_keep), ("A_drop", p_a_drop), ("A_final", p_a_final)):
    open(os.path.join(out_dir, "%s_%s.txt" % (tid, name)), "w", encoding="utf-8").write(p)
    print(name, "tokens", len(tok.encode(p).ids), "| ends with", repr(p[-40:]))
print("A_keep has reasoning:", "Let me look at the sizes." in p_a_keep, "| A_drop has reasoning:",
      "Let me look at the sizes." in p_a_drop)
print("tool call rendered:", "<function=python>" in p_a_keep, "| tool response:", "<tool_response>" in p_a_keep)
