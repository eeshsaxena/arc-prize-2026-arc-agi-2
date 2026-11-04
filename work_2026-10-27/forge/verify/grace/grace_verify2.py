#!/usr/bin/env python3
"""Part 2: paired FULL accounting (both commits observed), flagged vs unflagged control, with per-event listing and
token cost; plus commit-noise check (how often a single later commit flips relative to an adjacent commit).
Run: python grace_verify2.py (imports grace_verify's trace table; writes grace_verify2_output.txt)"""
import io, contextlib, os, collections
HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    import grace_verify as G
OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); OUT.append(s); print(s)
EXT = 8192
for lo, hi in ((24576, 49152), (40960, 49152)):
    for flag in (True, False):
        g = n = lost = won = 0; cost = 0; ev = []
        for t in G.traces:
            for c in (24576, 32768, 40960, 45056, 49152):
                if c < lo or c > hi or not G.thinking_at(t, c): continue
                if (G.rows_at(t, c) >= 3) != flag: continue
                base = t["rep"].get(c)
                if base is None: continue
                if t["close"] is not None and t["close"] <= c + EXT:
                    ext = t["correct"]; cst = t["close"] - c; how = "nat"
                else:
                    later = [cc for cc in sorted(t["rep"]) if cc >= c + EXT]
                    if not later: continue
                    ext = t["rep"][later[0]]; cst = EXT; how = f"cmt@{later[0]}"
                n += 1; cost += cst
                d = int(ext) - int(base); g += d
                if d: ev.append(f"{t['set']}:{t['key']}@{c}->{how}:{d:+d}")
        P(f"caps {lo}-{hi} {'FLAGGED  ' if flag else 'unflagged'}: paired units {n:3d} net {g:+d} per-unit {g / n if n else 0:+.3f} "
          f"cost {cost / 1e3:.0f}K -> {g / (cost / 1e6) if cost else 0:+.1f}/1M | {ev}")
# commit noise: adjacent G2c caps where the trace is still thinking at both: flip rate
flips = coll = 0
up = down = 0
for t in G.traces:
    caps = [c for c in sorted(t["rep"]) if G.thinking_at(t, c) or (c == 61440 and t["mode"] != "natural")]
    for a, b in zip(caps, caps[1:]):
        coll += 1
        if t["rep"][a] != t["rep"][b]:
            flips += 1
            up += int(t["rep"][b]); down += int(t["rep"][a])
P(f"adjacent forced-commit pairs {coll}: flips {flips} (up {up}, down {down})")
with open(os.path.join(HERE, "grace_verify2_output.txt"), "w") as f:
    f.write("\n".join(OUT) + "\n")
