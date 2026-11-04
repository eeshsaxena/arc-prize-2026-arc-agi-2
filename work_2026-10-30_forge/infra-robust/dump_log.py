"""Flatten a Kaggle notebook log (JSON list of {stream_name,time,data}) to 't  stream  text' lines.
Usage: python dump_log.py <log> [--grep REGEX] [--skip-server]"""
import json, re, sys
p = sys.argv[1]
pat = None
skip_server = "--skip-server" in sys.argv
if "--grep" in sys.argv:
    pat = re.compile(sys.argv[sys.argv.index("--grep") + 1])
rows = json.load(open(p, encoding="utf-8"))
for r in rows:
    for line in r["data"].replace("\r", "").split("\n"):
        if not line.strip():
            continue
        if skip_server and "server: Avg prompt" in line:
            continue
        if pat and not pat.search(line):
            continue
        print(f"{r['time']:9.1f} {r['stream_name'][:3]} {line[:260]}")
