import json, sys, random, statistics
sys.path.insert(0, sys.argv[1])
import arc_code_harness as H
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[2])
ch = json.load(open(sys.argv[3]))
ids = [l.strip() for l in open(sys.argv[4]) if l.strip()]
code_ids = set(l.strip() for l in open(sys.argv[5]) if l.strip())
random.seed(0)
CODE = open(sys.argv[6], encoding='utf-8').read()  # a realistic ~150-line transform program
ntok = lambda s: len(tok.encode(s).ids)
print('code tokens', ntok(CODE))
def wrong(g, frac=0.15):
    out = [r[:] for r in g]
    for r in out:
        for j in range(len(r)):
            if random.random() < frac: r[j] = (r[j] + 1) % 10
    return out
rows = []
for tid in ids:
    t = ch[tid]
    res = [{"ok": True, "grid": wrong(p["output"]), "error": None} for p in t["train"]]
    fb, sc, ok = H.feedback(res, t["train"])
    cands = [H.Candidate(code=CODE, train_score=0.8 + 0.05 * k, verified=False, test_grids=[], source="", feedback=fb) for k in range(3)]
    P = []
    for k in range(4):
        text = H.R_PROMPT.format(problem=H.problem_text(t))
        if k:
            top = sorted(cands[:k], key=lambda c: c.train_score, reverse=True)[:3][::-1]
            text += H.R_FEEDBACK.format(solutions="\n\n".join(H.R_SOLUTION_BLOCK.format(k=i + 1, code=c.code, feedback=c.feedback, score=c.train_score) for i, c in enumerate(top)))
        P.append(ntok(text) + 30)
    caps = H.R_THINK_CAPS
    worst = [P[k] + caps[k] + 2 * H.R_CODE_CAP for k in range(4)]
    rows.append((tid, tid in code_ids, P, worst))
over = [(r[0], r[2], r[3]) for r in rows if max(r[3]) > 81920 - 16]
print('tasks', len(rows))
for k in range(4):
    v = [r[2][k] for r in rows]; vc = [r[2][k] for r in rows if r[1]]
    print('iter', k + 1, 'prompt tokens all median %d p90 %d max %d | code-routed median %d max %d' % (statistics.median(v), sorted(v)[int(0.9 * len(v))], max(v), statistics.median(vc), max(vc)))
print('tasks whose worst-case request (prompt + cap + 2*6144) exceeds 81904:', len(over))
for o in over: print('  ', o)
