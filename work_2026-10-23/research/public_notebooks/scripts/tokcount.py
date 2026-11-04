"""Token cost of our arcprize-JSON prompt vs madarshbb's compact digit-row prompt (Qwen2.5 tokenizer as proxy)."""
import json, glob, os, sys, statistics as st
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
ev = sys.argv[2]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
# our prompt (copied from qwen_phase.py build_text)
PROMPT_HEAD = ("You are participating in a puzzle solving competition. You are an expert at solving puzzles.\n\n"
    "Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or "
    "transformation in the training examples that maps the input to the output, then apply that pattern "
    "to the test input to give a final output.\n\nRespond in the format of the training output examples\n\n")
def jgrid(g): return "[" + ",\n".join(json.dumps(r) for r in g) + "]"
def ours(task, i):
    parts = [PROMPT_HEAD, "--Training Examples--"]
    for k, p in enumerate(task["train"]):
        parts.append(f"--Example {k}-- \n\n INPUT: \n\n{jgrid(p['input'])}\n\nOUTPUT: \n\n{jgrid(p['output'])}\n")
    parts += ["--End of Training Examples--\n", "--Test Input--", jgrid(task["test"][i]["input"]), "--End of Test Input--\n", "Your response:"]
    return "\n".join(parts)
def gtext(g): return "\n".join("".join(str(v) for v in r) for r in g)
def show(g, n): return f"{n} ({len(g)}x{len(g[0])}):\n{gtext(g)}"
DI = ("Solve this ARC puzzle. The examples share one hidden transformation rule. Work out the rule, check it against every example, then apply it to the test input(s).\n\n"
      "At the very end of your answer, give each test output grid as rows of digits inside its own ```grid code block, in test order, with nothing else in the block.")
def theirs(task):
    parts = [DI, ""]
    for k, p in enumerate(task["train"], 1):
        parts += [f"## Example {k}", show(p["input"], "Input"), show(p["output"], "Output"), ""]
    for j, t in enumerate(task["test"], 1):
        parts += [f"## Test input {j}", show(t["input"], "Input"), ""]
    return "\n".join(parts).rstrip()
n = lambda s: len(tok.encode(s).ids)
ours_per_out, theirs_per_task, ours_per_task, outs, multi = [], [], [], 0, 0
ans_json, ans_rows = [], []
for f in sorted(glob.glob(os.path.join(ev, "*.json"))):
    t = json.load(open(f))
    nt = len(t["test"]); outs += nt; multi += nt > 1
    o = [n(ours(t, i)) for i in range(nt)]
    ours_per_out += o; ours_per_task.append(sum(o)); theirs_per_task.append(n(theirs(t)))
    for p in t["train"]:
        ans_json.append(n(jgrid(p["output"]))); ans_rows.append(n(gtext(p["output"])))
print(f"tasks {len(theirs_per_task)} outputs {outs} multi-test tasks {multi}")
print(f"ours per output: mean {st.mean(ours_per_out):.0f} median {st.median(ours_per_out):.0f}")
print(f"ours summed per task: mean {st.mean(ours_per_task):.0f}; theirs per task: mean {st.mean(theirs_per_task):.0f} median {st.median(theirs_per_task):.0f}")
print(f"prompt-token ratio ours/theirs (sum over tasks): {sum(ours_per_task)/sum(theirs_per_task):.2f}")
print(f"grid tokens (train outputs): JSON mean {st.mean(ans_json):.0f} vs digit rows {st.mean(ans_rows):.0f} -> ratio {sum(ans_json)/sum(ans_rows):.2f}")
g = [[0,1,2,3],[4,5,6,7]]
print("JSON tokens sample:", tok.encode(jgrid(g)).tokens)
print("rows tokens sample:", tok.encode(gtext(g)).tokens)
