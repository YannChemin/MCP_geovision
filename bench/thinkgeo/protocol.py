"""Prompt and reply protocol of the ThinkGeo harness.

The agent sees the query, the tools of that query (names, descriptions,
arguments from the benchmark's own metadata) and the files, and answers with
one JSON object per step:

    {"thought": "...", "tool": "<name>", "arguments": {...}}   a tool call
    {"thought": "...", "answer": "..."}                         the final answer

Tool results come back as user messages "Observation from <tool>: ...". This
plays the role of lagent's ReAct format in the authors' harness, with JSON
instead of free text so that small local models can be parsed reliably.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import json

SYSTEM = """You are a remote sensing assistant that solves a task step by step with tools.
You cannot see the images yourself: look at them only through the tools.

Tools:
{tools}

Files: {files}

At each step reply with ONE JSON object and nothing else:
- to call a tool: {{"thought": "<why>", "tool": "<tool name>", "arguments": {{<argument>: <value>, ...}}}}
- to finish: {{"thought": "<why>", "answer": "<final answer in one or two sentences>"}}
Use the file paths exactly as listed. Bounding boxes are written "(x1, y1, x2, y2)" in pixels.
Call one tool per step and wait for its observation."""


def describe_tools(tools: list[dict]) -> str:
    lines = []
    for t in tools:
        args = []
        for a in t.get("inputs", []):
            s = f"{a['name']} ({a['type']}{', optional' if a.get('optional') else ''}"
            if a.get("optional") and a.get("default") is not None:
                s += f", default {json.dumps(a['default'])}"
            s += ")"
            if a.get("description"):
                s += f": {a['description']}"
            args.append(s)
        lines.append(f"- {t['name']}: {(t.get('description') or '').strip()}\n  arguments: " + "; ".join(args))
    return "\n".join(lines)


def system_prompt(query: dict) -> str:
    files = ", ".join(f["path"] for f in query.get("files", [])) or "none"
    return SYSTEM.format(tools=describe_tools(query["tools"]), files=files)


def to_messages(query: dict, history: list[dict]) -> list[dict]:
    """Benchmark dialog turns (gold or the agent's own) as chat messages."""
    msgs = [{"role": "system", "content": system_prompt(query)}]
    for m in history:
        if m["role"] == "user":
            msgs.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant" and "tool_calls" in m:
            f = m["tool_calls"][0]["function"]
            msgs.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"thought": m.get("thought", ""), "tool": f["name"], "arguments": f["arguments"]}),
                }
            )
        elif m["role"] == "assistant":
            msgs.append(
                {"role": "assistant", "content": json.dumps({"thought": m.get("thought", ""), "answer": m.get("content", "")})}
            )
        elif m["role"] == "tool":
            c = m["content"]
            text = c.get("content") if isinstance(c, dict) else c
            msgs.append({"role": "user", "content": f"Observation from {m.get('name', 'tool')}: {text}"})
    return msgs


def _first_json(text: str) -> dict | None:
    """The first balanced JSON object in a reply (models wrap it in prose or fences).

    The text is scanned as it is: a fence around the object holds no brace, and
    fences inside a JSON string (Python code for Solver or Plot) must survive.
    """
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                elif ch != "\\":
                    esc = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_step(reply: str, tool_names: list[str]) -> dict:
    """A reply as a benchmark dialog turn; ``error`` set when it cannot be used.

    The returned turn has the benchmark's shape: ``tool_calls`` for a tool
    call, ``content`` for an answer. A turn with ``error`` counts as an
    unaligned step, as in the authors' scoring.
    """
    d = _first_json(reply)
    if not isinstance(d, dict):
        return {"role": "assistant", "content": reply.strip(), "error": "no JSON object in the reply", "raw": reply}
    if d.get("tool"):
        name = str(d["tool"])
        args = d.get("arguments") if isinstance(d.get("arguments"), dict) else {}
        turn = {
            "role": "assistant",
            "thought": str(d.get("thought", "")),
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
        }
        if name not in tool_names:
            turn["error"] = f"unknown tool {name}"
        return turn
    if "answer" in d:
        return {"role": "assistant", "thought": str(d.get("thought", "")), "content": str(d["answer"])}
    return {"role": "assistant", "content": reply.strip(), "error": "JSON without tool or answer", "raw": reply}
