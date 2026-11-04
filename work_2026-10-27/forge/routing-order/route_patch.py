#!/usr/bin/env python3
"""Proposed drop-in for qwen_phase.route() (version 7 snapshot) + an offline check on eval2.

order = "v7": exactly version 7: (no-candidate, votes, prompt tokens).
order = "r1": candidate tier first (votes asc, prompt asc) but expected-output >= 600 cells LAST inside it (bm8 'B');
              no-candidate tier: single-test outputs before multi-test ones (per-task scoring: w = 1 vs 1/2), and
              inside the single-test ones prompts >= 13,950 route-tokens (= 14,000 templated) first.
order = "r2": r1, but single-test no-candidate outputs with prompts >= 13,950 route-tokens go before EVERYTHING.
Any exception while building the new key falls back to the v7 key for that output (the queue SET never changes).

Run: python route_patch.py  -> asserts identical key sets for all orders on eval2 (votes = V100 route_feats top_votes,
with the T420-unreached tasks given 0 votes like a hidden run), prints where the moved outputs land."""
import importlib.util, json, os, sys
R = 'C:/Users/eeshs/Downloads/arc-prize-2026/'
LONG_MIN = 13950
BIG_CELLS = 600


def route(tasks, votes, route_votes, tok, order="v7", build_text=None, expected_shape=None):
    items = []
    for tid, t in tasks.items():
        multi = len(t["test"]) > 1
        for i in range(len(t["test"])):
            k = f"{tid}_{i}"
            v = votes.get(k, 0)
            if v < route_votes:
                n = len(tok(build_text(t, i))["input_ids"])
                key = (0, 1 if v == 0 else 0, 0, 0, 0, v, n)            # v7 order
                if order in ("r1", "r2"):
                    try:
                        exp, _ = expected_shape(t, i)
                        big = int(v > 0 and exp is not None and exp[0] * exp[1] >= BIG_CELLS)
                        long1 = v == 0 and not multi and n >= LONG_MIN
                        key = (0 if (order == "r2" and long1) else 1, 1 if v == 0 else 0, big,
                               int(v == 0 and multi), int(not long1), v, n)
                    except Exception:
                        pass
                items.append((key, v, n, k))
    items.sort()
    return [(k, v, n) for _, v, n, k in items]


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('qp', R + 'work_2026-10-27/v7_snapshot/qwen_phase.py')
    QP = importlib.util.module_from_spec(spec); spec.loader.exec_module(QP)
    from tokenizers import Tokenizer
    TK = Tokenizer.from_file(R + 'work_2026-10-23/qwen38_tokenizer/tokenizer.json')
    tok = lambda s: {"input_ids": TK.encode(s).ids}
    tasks = json.load(open(R + 'work_2026-10-07/hybrid/rehearsal/ev2_ch.json'))
    rf = {r['key']: r for r in json.load(open(R + 'work_2026-10-07/qwen38/route_feats_eval2.json'))}
    os.environ['BM4_QUIET'] = '1'
    sys.path.insert(0, R + 'work_2026-10-23/research2/budget_math/')
    import bm4_designs as D
    _, reached = D.nv_part(dict(D.BASE, S=420, cap=61440, rv=3, sweep_margin=12))
    votes = {k: (r.get('top_votes') or 0) for k, r in rf.items() if reached[k] and (r.get('top_votes') or 0) > 0}
    qs = {o: route(tasks, votes, 3, tok, o, QP.build_text, QP.expected_shape) for o in ('v7', 'r1', 'r2')}
    ref = QP.route(tasks, votes, 3, tok)
    assert ref == qs['v7'], 'v7 order must reproduce version 7 route() exactly'
    assert set(x[0] for x in qs['v7']) == set(x[0] for x in qs['r1']) == set(x[0] for x in qs['r2'])
    pos = {o: {k: i for i, (k, v, n) in enumerate(q)} for o, q in qs.items()}
    print(f'queue {len(ref)} outputs; identical sets: OK; v7 key reproduces qwen_phase.route(): OK')
    moved = sorted(pos['v7'], key=lambda k: pos['v7'][k] - pos['r2'][k])
    for k in moved[:6] + moved[-6:]:
        print(f'  {k:12s} v7 pos {pos["v7"][k]:3d}  r1 pos {pos["r1"][k]:3d}  r2 pos {pos["r2"][k]:3d}')
