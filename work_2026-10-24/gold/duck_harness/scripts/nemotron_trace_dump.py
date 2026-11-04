"""Static inspection of NVIDIA Nemotron-SFT-ARC-AGI-v1 trace rows (JSON only, nothing executed).

Usage: python -I nemotron_trace_dump.py <jsonl_part> <row_index|stats> [out_txt]
"""
import json
import sys
import collections

sys.stdout.reconfigure(encoding="utf-8")


def load(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    rows = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # truncated last line of a range request
    return rows


def dump_row(r, out):
    m = r["messages"]
    out.append("TOOLS: " + ", ".join(t["name"] for t in r["tools"]))
    out.append("=== SYSTEM\n" + m[0]["content"])
    out.append("=== USER (head 600 / tail 900)\n" + m[1]["content"][:600] + "\n...\n" + m[1]["content"][-900:])
    for x in m[2:]:
        if x["role"] == "assistant":
            out.append("=== ASSISTANT content: " + str(x.get("content") or "")[:600])
            out.append("    reasoning chars %d" % len(x.get("reasoning_content") or ""))
            for tc in x.get("tool_calls") or []:
                out.append("    TOOLCALL %s %s" % (tc["function"]["name"], str(tc["function"]["arguments"])[:1500]))
        else:
            out.append("=== %s\n%s" % (x["role"], str(x.get("content") or "")[:3000]))


def stats(rows, out):
    c_tools = collections.Counter()
    n_tool_msgs = []
    reasoning_chars = []
    sys_prompts = collections.Counter()
    tool_name_calls = collections.Counter()
    for r in rows:
        c_tools[tuple(t["name"] for t in r["tools"])] += 1
        msgs = r["messages"]
        n_tool_msgs.append(sum(1 for x in msgs if x["role"] == "tool"))
        reasoning_chars.append(sum(len(x.get("reasoning_content") or "") for x in msgs if x["role"] == "assistant"))
        sys_prompts[msgs[0]["content"][:120]] += 1
        for x in msgs:
            for tc in x.get("tool_calls") or []:
                tool_name_calls[tc["function"]["name"]] += 1
    out.append("rows %d" % len(rows))
    out.append("tool sets: %s" % dict(c_tools))
    out.append("tool calls by name: %s" % dict(tool_name_calls))
    out.append("tool msgs per row: %s" % sorted(n_tool_msgs))
    out.append("reasoning chars per row (sorted): %s" % sorted(reasoning_chars))
    out.append("distinct system-prompt heads: %d" % len(sys_prompts))
    all_tools = {}
    for r in rows:
        for t in r["tools"]:
            all_tools[t["name"]] = t
    out.append("ALL TOOL SCHEMAS:\n" + json.dumps(all_tools, indent=1))


def main():
    rows = load(sys.argv[1])
    out = []
    if sys.argv[2] == "stats":
        stats(rows, out)
    else:
        dump_row(rows[int(sys.argv[2])], out)
    text = "\n".join(out)
    if len(sys.argv) > 3:
        open(sys.argv[3], "w", encoding="utf-8").write(text)
    print(text[:20000])


if __name__ == "__main__":
    main()
