"""ThinkGeo scores, as the authors' ``ThinkGeoBenchEvaluator`` computes them.

Source: ~/dev/ThinkGeo, opencompass/opencompass/datasets/ThinkGeo_bench.py
(Apache-2.0). Two changes, both forced by the offline contract:

- the answer is judged by the benchmark's own yes/no ``evaluation``
  questions, put to a local language model (the authors use gpt-4o-mini
  for that judge in end-to-end mode);
- the sentence-similarity answer score (all-mpnet-base-v2 through
  sentence-transformers and PyTorch) is left out; it is reported as absent,
  not as zero.

Step mode (``every_with_gt``): for each gold assistant turn, the agent's
prediction given the gold history. ``inst_align`` = same kind of turn (tool
or answer) without error, over all gold turns; ``tool_acc`` = same tool
name; ``arg_acc`` = same name and identical arguments (dict equality, as
the authors); ``arg_acc_equiv`` (ours, reported apart) also accepts omitted
optional arguments at their default, case and spacing, and Calculator
expressions of equal value; answers judged as above.

End-to-end mode (``every``): the agent's own run. Answer accuracy = all
evaluation questions answered yes; tool F1 per category (perception,
operation, logic) from tool names called against the gold ones.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

PERCEPTION = {
    "OCR",
    "ImageDescription",
    "RegionAttributeDescription",
    "TextToBbox",
    "ChangeDetection",
    "ObjectDetection",
    "SegmentObjectPixels",
}
OPERATION = {"DrawBox", "AddText", "GoogleSearch"}
LOGIC = {"Calculator", "Solver", "Plot", "MathOCR", "CountGivenObject"}
IMAGEGEN = {"DrawBox", "AddText", "Plot"}

JUDGE_SYSTEM = "Only respond with 'Yes' or 'No'."


def _defaults() -> dict[str, dict]:
    """Optional arguments and their defaults per tool, from the benchmark's toolmeta.json."""
    import json
    import os
    from pathlib import Path

    p = Path(os.environ.get("THINKGEO_DIR", Path.home() / "RSDATA" / "benchmarks" / "ThinkGeo")) / "toolmeta.json"
    try:
        meta = json.loads(p.read_text())
    except OSError:
        return {}
    return {n: {i["name"]: i.get("default") for i in t.get("inputs", []) if i.get("optional")} for n, t in meta.items()}


_DEFAULTS: dict | None = None


def _calc(expr: str) -> float | None:
    import math

    try:
        names = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        names.update(math=math, round=round, abs=abs, min=min, max=max, sum=sum)
        return float(eval(str(expr), {"__builtins__": {}}, names))
    except Exception:  # noqa: BLE001
        return None


def args_equivalent(name: str, pred: dict, gold: dict) -> bool:
    """Arguments equal once omitted optional ones take their defaults, strings
    are compared trimmed and case-insensitive, and Calculator expressions by
    their value (relative 1e-6). Not in the authors' scoring: reported apart."""
    global _DEFAULTS
    if _DEFAULTS is None:
        _DEFAULTS = _defaults()
    d = _DEFAULTS.get(name, {})
    p = {**{k: v for k, v in d.items() if v is not None}, **pred}
    g = {**{k: v for k, v in d.items() if v is not None}, **gold}
    if name == "Calculator" and "expression" in p and "expression" in g:
        a, b = _calc(p["expression"]), _calc(g["expression"])
        if a is None or b is None or abs(a - b) > 1e-6 * max(1.0, abs(b)):
            return False
        p, g = {k: v for k, v in p.items() if k != "expression"}, {k: v for k, v in g.items() if k != "expression"}
    norm = lambda v: v.strip().lower() if isinstance(v, str) else v
    return {k: norm(v) for k, v in p.items()} == {k: norm(v) for k, v in g.items()}


def tool_type(name: str) -> str:
    if name in PERCEPTION:
        return "perception"
    if name in OPERATION:
        return "operation"
    if name in LOGIC:
        return "logic"
    return "none"


def kind(turn: dict) -> str:
    if "tool_calls" in turn:
        return "tool"
    return "answer" if turn.get("role") == "assistant" else "tool_return"


def judge(llm, answer: str, evaluation: list[dict]) -> list[str]:
    """The benchmark's yes/no questions about one answer, with the authors' prompt."""
    out = []
    for q in evaluation:
        question = q["question"].strip().rstrip("?")
        prompt = (
            f"Response: {answer}\nGiven the above response, answer the following question in Yes or No.\nQuestion: {question}?"
        )
        reply = llm.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}], max_tokens=3)
        r = reply.strip().lower()
        out.append("yes" if r.startswith("yes") else "no" if r.startswith("no") else r)
    return out


def score_step(records: list[dict]) -> dict:
    """Step-mode metrics from records {id, step, gold, pred, judge?}."""
    n_turns = n_tool = n_answer = 0
    align = tool_acc = arg_acc = arg_eq = calls = errors = 0
    answer_yes, answer_judged = 0, 0
    by_tool: dict[str, list[int]] = {}
    for r in records:
        g, p = r["gold"], r["pred"]
        gk, pk = kind(g), kind(p)
        n_turns += 1
        if pk == gk and "error" not in p:
            align += 1
        if gk == "tool":
            n_tool += 1
            name = g["tool_calls"][0]["function"]["name"]
            by_tool.setdefault(name, [0, 0])[1] += 1
        if pk == "tool":
            calls += 1
            errors += "error" in p
        if pk == gk == "tool":
            pf, gf = p["tool_calls"][0]["function"], g["tool_calls"][0]["function"]
            if pf["name"] == gf["name"]:
                tool_acc += 1
                by_tool[gf["name"]][0] += 1
                arg_acc += pf["arguments"] == gf["arguments"]
                arg_eq += args_equivalent(gf["name"], pf["arguments"], gf["arguments"])
        elif gk == "answer":
            n_answer += 1
            if r.get("judge") is not None:
                answer_judged += 1
                answer_yes += bool(r["judge"]) and all(a == "yes" for a in r["judge"])
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return {
        "turns": n_turns,
        "inst_align": pct(align, n_turns),
        "tool_acc": pct(tool_acc, n_tool),
        "arg_acc": pct(arg_acc, n_tool),
        "arg_acc_equiv": pct(arg_eq, n_tool),
        "answer_acc_judge": pct(answer_yes, answer_judged),
        "answers_judged": answer_judged,
        "answers_total": n_answer,
        "tool_call": calls,
        "tool_call_error": errors,
        "tool_acc_by_tool": {k: pct(v[0], v[1]) for k, v in sorted(by_tool.items(), key=lambda kv: -kv[1][1])},
        "answer_acc_similarity": None,
    }


def score_e2e(records: list[dict]) -> dict:
    """End-to-end metrics from records {id, gold_dialog, pred_dialog, judge, has_answer_ref}."""
    total = {"perception": 0, "operation": 0, "logic": 0}
    predicted = dict(total)
    hit = dict(total)
    n_ref = yes = calls = errors = finished = 0
    for r in records:
        pred = [t for t in r["pred_dialog"] if t.get("role") == "assistant"]
        gold = [t for t in r["gold_dialog"] if t.get("role") == "assistant"]
        if r.get("has_answer_ref"):
            n_ref += 1
            yes += bool(r.get("judge")) and all(a == "yes" for a in r["judge"])
        finished += bool(pred) and kind(pred[-1]) == "answer" and "error" not in pred[-1]
        names = []
        for t in pred:
            if "tool_calls" in t:
                calls += 1
                errors += "error" in t
                n = t["tool_calls"][0]["function"]["name"]
                names.append(n)
                if tool_type(n) in predicted:
                    predicted[tool_type(n)] += 1
        for t in gold:
            if "tool_calls" in t:
                n = t["tool_calls"][0]["function"]["name"]
                c = tool_type(n)
                if c in total:
                    total[c] += 1
                    hit[c] += n in names
    f1 = {}
    for c in total:
        p = hit[c] / (predicted[c] + 1e-5)
        rc = hit[c] / (total[c] + 1e-8)
        f1[c] = round(100 * 2 * p * rc / (p + rc + 1e-5), 2)
    return {
        "queries": len(records),
        "answer_acc_judge": round(100 * yes / n_ref, 2) if n_ref else None,
        "answers_judged": n_ref,
        "finished": finished,
        "tool_call": calls,
        "tool_call_error": errors,
        "p_f1": f1["perception"],
        "o_f1": f1["operation"],
        "l_f1": f1["logic"],
    }
