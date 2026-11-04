#!/usr/bin/env python3
"""Extract every grid a Qwen3.8 reasoning trace writes, with its character offset.

Three extractors, merged and de-duplicated:
  J  JSON-style [[...],[...]] blocks (bracket-matched, may span lines)
  B  blocks of consecutive "row lines" of equal width (bracketed lists, digit rows,
     "row3: 0 4 4 0", "r2: 4,0,0,0,4 -> 8 7 7 7 8", compact "44444")
  A  labelled-row assembly across non-adjacent lines ("Row12: [...]" ... text ... "Row13: [...]"),
     emitted at the end of each increasing-index pass, merged with earlier passes of the same label
Each event = (grid as tuple of tuples, end_char_offset, source).
"""
import json, re

ARROWS = ("->", "=>", "→", "⇒", "⟶")
INNER_LIST = re.compile(r"\[([\d\s,]*)\]")
PAYLOAD_END = re.compile(r"(?<![\w.])((?:\d[ \t,]*)+)$")
# 2026-10-24 (v6 review): possessive forms, identical results on single lines (0 differences on every G2c line and
# 300K fuzz strings) but linear instead of exponential (TRAIL_JUNK: '| ' + '. ' * 24 + '|' took 10 s) or cubic
# (word groups: a 380-letter run before a row took 0.66 s). qwen_phase.py vendors exactly these patterns.
# Python < 3.11 has no possessive quantifiers: there the original (slow on such lines, same results) is used.
try:
    TRAIL_JUNK = re.compile(r"(?:\s*+(?:\([^()]*\)|<-.*|←.*|#.*|//.*|\.\.\.|[.;,])\s*+)++$")
    LABEL_LIKE = re.compile(r"^\W{0,3}(?:[A-Za-z][A-Za-z']*+\s*+){0,3}+\d{0,2}\s*(?:\([^()]*\))?\s*[:=\-|\[\]>]*\s*$")
    LABEL_HEAD = re.compile(r"^\W{0,3}((?:[A-Za-z][A-Za-z']*+\s*+){1,3}+)?(\d{1,2})\b")
except re.error:
    TRAIL_JUNK = re.compile(r"(\s*(\([^()]*\)|<-.*|←.*|#.*|//.*|\.\.\.|[.;,])\s*)+$")
    LABEL_LIKE = re.compile(r"^\W{0,3}(?:[A-Za-z][A-Za-z']*\s*){0,3}\d{0,2}\s*(?:\([^()]*\))?\s*[:=\-|\[\]>]*\s*$")
    LABEL_HEAD = re.compile(r"^\W{0,3}((?:[A-Za-z][A-Za-z']*\s*){1,3})?(\d{1,2})\b")


def _cells(payload):
    p = payload.strip().strip(",").strip()
    if not p:
        return None
    toks = [t for t in re.split(r"[\s,]+", p) if t]
    if len(toks) == 1:
        t = toks[0]
        if not t.isdigit() or len(t) > 30:
            return None
        return [int(c) for c in t]          # compact row "44404" (also a single cell)
    if all(len(t) == 1 and t.isdigit() for t in toks):
        return [int(t) for t in toks]
    return None


def parse_row_line(line):
    """-> (label_key, label_idx, row) or None."""
    s = line.strip()
    if not s or len(s) > 400:
        return None
    s = TRAIL_JUNK.sub("", s)
    row, prefix = None, None
    if s.endswith("]") or s.endswith("],") or s.endswith("]]"):
        ms = list(INNER_LIST.finditer(s))
        if ms:
            m = ms[-1]
            tail = s[m.end():]
            if re.fullmatch(r"[\]\s,]*", tail):
                row = _cells(m.group(1))
                prefix = s[:m.start()]
    if row is None:
        m = PAYLOAD_END.search(s)
        if m:
            row = _cells(m.group(1))
            prefix = s[:m.start()]
    if row is None or not (1 <= len(row) <= 30):
        return None
    has_arrow = any(a in prefix for a in ARROWS)
    if not (has_arrow or LABEL_LIKE.match(prefix) or re.fullmatch(r"[\[\s]*", prefix)):
        return None
    key, idx = None, None
    mh = LABEL_HEAD.match(s)
    if mh and (mh.group(1) or re.match(r"^\W{0,3}\d{1,2}\s*[:=)\]]|^\W{0,3}\d{1,2}\s+\[", s)):
        key = (mh.group(1) or "#").strip().lower()
        idx = int(mh.group(2))
    return key, idx, row


def json_grids(text):
    """Bracket-matched [[...]] blocks -> list of (grid, start, end)."""
    out, i, n = [], 0, len(text)
    allowed = set("0123456789, \t\r\n[]")
    while True:
        j = text.find("[", i)
        if j < 0:
            break
        k = j + 1
        while k < n and text[k] in " \t\r\n":
            k += 1
        if k >= n or text[k] != "[":
            i = j + 1
            continue
        depth, p, ok = 0, j, False
        while p < n and p - j < 6000:
            c = text[p]
            if c not in allowed:
                break
            if c == "[":
                depth += 1
                if depth > 2:
                    break
            elif c == "]":
                depth -= 1
                if depth == 0:
                    ok = True
                    break
            p += 1
        if ok:
            try:
                g = json.loads(text[j:p + 1])
                if valid(g):
                    out.append((tuple(map(tuple, g)), j, p + 1))
                    i = p + 1
                    continue
            except Exception:
                pass
        i = j + 1
    return out


def valid(g):
    return (isinstance(g, list) and 0 < len(g) <= 30 and all(isinstance(r, list) and 0 < len(r) <= 30 for r in g)
            and len({len(r) for r in g}) == 1 and all(isinstance(c, int) and 0 <= c <= 9 for r in g for c in r))


def extract(text):
    events = []
    jg = json_grids(text)
    for g, a, b in jg:
        events.append((g, b, "J"))
    spans = [(a, b) for _, a, b in jg]
    si = 0
    # line pass
    pos = 0
    lines = []
    for ln in text.split("\n"):
        lines.append((ln, pos, pos + len(ln)))
        pos += len(ln) + 1
    block = []          # list of (row, end, key, idx)
    state = {}          # key -> {idx: (row, end)}
    lastidx = {}        # key -> (last idx in current pass, end of last row)

    def flush_block():
        if block:
            w = len(block[0][0])
            if all(len(r[0]) == w for r in block):
                events.append((tuple(tuple(r[0]) for r in block), block[-1][1], "B"))
        block.clear()

    def emit_state(key):
        d = state.get(key)
        if not d:
            return
        base = 0 if 0 in d else (1 if 1 in d else None)
        if base is None:
            return
        rows, i = [], base
        while i in d:
            rows.append(d[i])
            i += 1
        if len(rows) >= 1 and len({len(r[0]) for r in rows}) == 1:
            events.append((tuple(tuple(r[0]) for r in rows), lastidx[key][1], "A"))

    for ln, a, b in lines:
        while si < len(spans) and spans[si][1] < a:
            si += 1
        inside = si < len(spans) and spans[si][0] <= b and spans[si][1] >= a
        pr = None if inside else parse_row_line(ln)
        if pr is None:
            flush_block()
            continue
        key, idx, row = pr
        if block:
            pk, pi = block[-1][2], block[-1][3]
            if len(row) != len(block[-1][0]) or (key != pk) or (idx is not None and pi is not None and idx <= pi):
                flush_block()
        block.append((row, b, key, idx))
        if key is not None and idx is not None:
            if key in lastidx and idx <= lastidx[key][0]:
                emit_state(key)
            state.setdefault(key, {})[idx] = (row, b)
            lastidx[key] = (idx, b)
    flush_block()
    for key in list(lastidx):
        emit_state(key)
    # de-duplicate: same grid ending within 400 chars of an earlier event = one write
    events.sort(key=lambda e: e[1])
    out = []
    for g, e, src in events:
        if any(g == g2 and abs(e - e2) < 400 for g2, e2, _ in out[-12:]):
            continue
        out.append((g, e, src))
    return out


GRID_RE = re.compile(r"\[\s*\[[\d,\s\[\]]*\]\s*\]")


def parse_grid(text):
    """Exact copy of qwen_phase.parse_grid (the harness answer parser)."""
    best = None
    for m in GRID_RE.finditer(text):
        try:
            g = json.loads(m.group(0))
        except Exception:
            continue
        if valid(g):
            best = g
    if best is not None:
        return best
    rows = []
    for line in text.strip().splitlines()[::-1]:
        s = line.strip().replace(" ", "")
        if s and s.isdigit():
            rows.append([int(c) for c in s])
        elif rows:
            break
    rows = rows[::-1]
    return rows if rows and valid(rows) else None
