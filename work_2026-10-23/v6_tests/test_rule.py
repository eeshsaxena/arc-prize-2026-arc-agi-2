"""v6 A1 rule fidelity (CPU only).
1) the vendored parse_row_line / expected_shape in qwen_phase.py are the research versions (patterns, a
   differential run over every line of the 48 G2c traces, every eval2 output);
2) qwen_phase.new_rows / prompt_rows / the watch reproduce the simulation's per-trace new-row counts and abort
   decisions (abort_inputs_exact.json) at 24K / 32K / 40K, with the trace cut where the live stream would be.
Run: python v6_tests/test_rule.py"""
import ast, importlib.util, json, os, sys
from tokenizers import Tokenizer

ROOT = "C:/Users/eeshs/Downloads/arc-prize-2026"
spec = importlib.util.spec_from_file_location("qp", ROOT + "/work_2026-10-07/hybrid/qwen_phase.py")
qp = importlib.util.module_from_spec(spec); spec.loader.exec_module(qp)
sys.path.insert(0, ROOT + "/work_2026-10-23/research2/trace_mining")
import grid_extract as ge  # noqa: E402  (functions only; safe to import)

# expected_shape from trace_mining.py without running that script: pull the def + the shape lambda out of its AST
tm_src = open(ROOT + "/work_2026-10-23/research2/trace_mining/trace_mining.py", encoding="utf-8").read()
tm_ast = ast.parse(tm_src)
ns = {}
for node in tm_ast.body:
    if (isinstance(node, ast.FunctionDef) and node.name == "expected_shape") or \
            (isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "shape" for t in node.targets)):
        exec(compile(ast.Module([node], []), "tm", "exec"), ns)
tm_expected_shape = ns["expected_shape"]

FAIL = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))
    if not ok:
        FAIL.append(name)

# ---- 1) vendored code
for nm in ("INNER_LIST", "TRAIL_JUNK", "PAYLOAD_END", "LABEL_LIKE", "LABEL_HEAD"):
    check(f"pattern {nm} identical", getattr(qp, nm).pattern == getattr(ge, nm).pattern)
check("ARROWS identical", qp.ARROWS == ge.ARROWS)
TR = [json.loads(l) for l in open(ROOT + "/work_2026-10-07/qwen38/g2c_results/g2c_traces.jsonl", encoding="utf-8")]
lines = [ln for r in TR for ln in r["stage1_text"].split("\n")]
extra = ["Row 3: [1, 2, 3]", "r2: 4,0,0,0,4 -> 8 7 7 7 8", "44404", "[[1, 2], [3, 4]]", "x \u2192 1 2 3",
         "Row 1: 0 4 4 0 \u2190 changed", "row12: [0,0,0] (same)", "", "   ", "1" * 31, "abc 1 2 3"]
diff = [l for l in lines + extra if qp.parse_row_line(l) != ge.parse_row_line(l)]
check("parse_row_line differential", not diff, f"{len(lines) + len(extra)} lines, {len(diff)} differ")
CH = json.load(open(ROOT + "/kaggle/combined/arc-agi_evaluation2_challenges.json"))
outs = [(t, i) for t in CH for i in range(len(CH[t]["test"]))]
bad = [(t, i) for t, i in outs if qp.expected_shape(CH[t], i) != tm_expected_shape(CH[t], i)]
check("expected_shape identical on every eval2 output", not bad, f"{len(outs)} outputs, {len(bad)} differ")

# ---- 1b) the possessive TRAIL_JUNK / LABEL_LIKE / LABEL_HEAD (2026-10-24) behave exactly like the simulated originals
import random, re, time, types  # noqa: E402
ORIG = {"TRAIL_JUNK": r"(\s*(\([^()]*\)|<-.*|←.*|#.*|//.*|\.\.\.|[.;,])\s*)+$".replace(r"←", "←"),
        "LABEL_LIKE": r"^\W{0,3}(?:[A-Za-z][A-Za-z']*\s*){0,3}\d{0,2}\s*(?:\([^()]*\))?\s*[:=\-|\[\]>]*\s*$",
        "LABEL_HEAD": r"^\W{0,3}((?:[A-Za-z][A-Za-z']*\s*){1,3})?(\d{1,2})\b"}
ORE = {k: re.compile(v) for k, v in ORIG.items()}
g_orig = dict(qp.__dict__, **ORE)
orig_prl = types.FunctionType(qp.parse_row_line.__code__, g_orig)
rng = random.Random(3)
atoms = [" ", "  ", "\t", ".", "...", ";", ",", "(1,2)", "(", ")", "#x", "//c", "<- x", "← y", "1", "2 3", "[1, 2]", "]", "x",
         "Ab", "x'", "Row 3:", "-", "|", ">", ":", "=", "!", "→"]
fuzz = ["".join(rng.choice(atoms) for _ in range(rng.randint(0, 10))) for _ in range(100000)]
corpus = [l for l in lines if len(l.strip()) <= 400]
sig = lambda m: None if m is None else (m.span(), m.groups())
d_sub = sum(qp.TRAIL_JUNK.sub("", s.strip()) != ORE["TRAIL_JUNK"].sub("", s.strip()) for s in corpus + fuzz)
d_lab = sum(sig(getattr(qp, k).match(s.strip())) != sig(ORE[k].match(s.strip())) for k in ("LABEL_LIKE", "LABEL_HEAD") for s in corpus + fuzz)
d_prl = sum(qp.parse_row_line(s) != orig_prl(s) for s in corpus + fuzz)
check("possessive patterns == originals (TRAIL_JUNK.sub, LABEL_* match spans/groups, parse_row_line)",
      d_sub == d_lab == d_prl == 0, f"{len(corpus)} G2c lines + {len(fuzz)} fuzz: {d_sub}/{d_lab}/{d_prl} differ")
worst = 0.0
for s in ("| " + ". " * 24 + "|", "| " + ". " * 30 + "|", "... " * 99 + "x", "R" * 380 + "!x [1, 2]", "Row" * 120 + " [1, 2]"):
    t0 = time.perf_counter(); qp.parse_row_line(s); worst = max(worst, time.perf_counter() - t0)
check("timing regression: parse_row_line('| ' + '. '*24 + '|') and other adversarial lines each < 50 ms",
      worst < 0.05, f"worst {worst * 1000:.2f} ms")

# ---- 2) exact reproduction of the simulation
D = {x["key"]: x for x in json.load(open(ROOT + "/work_2026-10-23/research2/addendum_checks/abort_inputs_exact.json"))}
TOK = Tokenizer.from_file(ROOT + "/work_2026-10-23/qwen38_tokenizer/tokenizer.json")
T = lambda g: tuple(map(tuple, g))
n_cmp = n_cnt_ok = 0
dec_diff, closed_only = [], []
aborts = {c: 0 for c in (24576, 32768, 40960)}
for r in TR:
    key = r["key"]; tid, ti = key.rsplit("_", 1); ti = int(ti); task = CH[tid]; text = r["stage1_text"]
    # the simulation's prompt-row set, rebuilt independently of qwen_phase.prompt_rows
    pg = {T(p["input"]) for p in task["train"]} | {T(p["output"]) for p in task["train"]} | {T(p["input"]) for p in task["test"]}
    prow_sim = {row for g in pg for row in g}
    if qp.prompt_rows(task) != prow_sim:
        FAIL.append("prompt_rows " + key)
    exp, _ = qp.expected_shape(task, ti)
    W, prow = (exp[1] if exp else None), qp.prompt_rows(task)
    watch = lambda t: "</think>" in t or len(qp.new_rows(t, W, prow)) >= 1  # exactly solve()'s watch, M = 1
    starts = [o[0] for o in TOK.encode(text, add_special_tokens=False).offsets]
    for c0 in (24576, 32768, 40960):
        sim = D[key][f"c{c0}"]
        # what the live stream holds when st["tokens"] first reaches c0: the first c0 tokens' characters
        prefix = text[:starts[c0]] if len(starts) > c0 else None
        if prefix is not None:
            n_cmp += 1
            cnt = len(qp.new_rows(prefix, W, prow))
            n_cnt_ok += cnt == sim["newrows"]
            if cnt != sim["newrows"]:
                print(f"   count differs {key} c{c0}: live {cnt} vs sim {sim['newrows']}")
        live_abort = prefix is not None and not watch(prefix)
        sim_abort = sim["kind"] != "nat" and sim["newrows"] < 1
        aborts[c0] += live_abort
        if live_abort != sim_abort:
            # expected only for traces that closed </think> before c0 but ran past c0 (answer section): the
            # simulation could abort those, the spec'd watch never cuts a trace that has stopped thinking
            if prefix is not None and "</think>" in prefix and sim_abort and not live_abort:
                closed_only.append((key, c0))
            else:
                dec_diff.append((key, c0, live_abort, sim_abort))
check("prompt_rows == simulation prompt-row set (48 tasks)", not any(f.startswith("prompt_rows") for f in FAIL))
check("new-row counts == simulation", n_cnt_ok == n_cmp, f"{n_cnt_ok}/{n_cmp} (trace, cutoff) pairs equal")
check("abort decisions == simulation", not dec_diff,
      f"aborts live 24K/32K/40K = {aborts[24576]}/{aborts[32768]}/{aborts[40960]}; "
      f"{len(closed_only)} sim-only aborts of already-closed traces {closed_only}; other diffs {dec_diff}")
check("32K/M1 abort count == 20 (addendum: 20 G2c abort candidates)", aborts[32768] + sum(1 for k, c in closed_only if c == 32768) == 20,
      f"live {aborts[32768]}")
print("RESULT", "ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
