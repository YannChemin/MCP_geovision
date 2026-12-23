# SPDX-License-Identifier: Unlicense
"""Tests of the ThinkGeo harness (bench/thinkgeo): reply parsing, scoring,
the light tools and a step run against a fake model. No model, GPU or
network is used."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from thinkgeo import protocol, score
from thinkgeo.tools import ToolError, Tools, parse_box

QUERY = {
    "tools": [
        {
            "name": "Calculator",
            "description": "A calculator.",
            "inputs": [{"name": "expression", "type": "text", "optional": False}],
        },
        {
            "name": "TextToBbox",
            "description": "Detect.",
            "inputs": [
                {"name": "image", "type": "image", "optional": False},
                {"name": "text", "type": "text", "optional": False},
                {"name": "top1", "type": "bool", "optional": True, "default": True},
            ],
        },
    ],
    "files": [{"type": "image", "path": "image/x.jpg"}],
    "dialogs": [
        {"role": "user", "content": "Area of the pool at 0.5 m GSD?"},
        {
            "role": "assistant",
            "thought": "Find it.",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "TextToBbox", "arguments": {"image": "image/x.jpg", "text": "pool", "top1": True}},
                }
            ],
        },
        {"role": "tool", "name": "TextToBbox", "content": {"type": "text", "content": "(0, 0, 10, 20), score 90"}},
        {
            "role": "assistant",
            "thought": "Area.",
            "tool_calls": [
                {"type": "function", "function": {"name": "Calculator", "arguments": {"expression": "10*20*0.5*0.5"}}}
            ],
        },
        {"role": "tool", "name": "Calculator", "content": {"type": "text", "content": "50.0"}},
        {"role": "assistant", "content": "The pool covers about 50 square meters."},
    ],
    "gt_answer": ["The pool covers about 50 square meters."],
    "evaluation": [{"question": "Is the area between 45 and 55 square meters?", "answer": "Yes"}],
}


def test_parse_step_shapes():
    names = ["Calculator", "TextToBbox"]
    t = protocol.parse_step(
        'Sure!\n```json\n{"thought": "x", "tool": "Calculator", "arguments": {"expression": "1+1"}}\n```', names
    )
    assert t["tool_calls"][0]["function"] == {"name": "Calculator", "arguments": {"expression": "1+1"}} and "error" not in t
    a = protocol.parse_step('{"thought": "done", "answer": "It is {big}."}', names)
    assert a["content"] == "It is {big}." and "tool_calls" not in a
    assert protocol.parse_step("no json here", names)["error"]
    assert protocol.parse_step('{"tool": "Google", "arguments": {}}', names)["error"] == "unknown tool Google"
    # A fence inside a JSON string (Solver code) is kept, as the gold arguments hold it.
    code = protocol.parse_step('```json\n{"tool": "Calculator", "arguments": {"expression": "```python\\n1\\n```"}}\n```', names)
    assert code["tool_calls"][0]["function"]["arguments"]["expression"] == "```python\n1\n```"


def test_messages_follow_history():
    msgs = protocol.to_messages(QUERY, QUERY["dialogs"][:3])
    assert msgs[0]["role"] == "system" and "TextToBbox" in msgs[0]["content"] and "image/x.jpg" in msgs[0]["content"]
    assert json.loads(msgs[2]["content"])["tool"] == "TextToBbox"
    assert msgs[3] == {"role": "user", "content": "Observation from TextToBbox: (0, 0, 10, 20), score 90"}


def test_step_scores():
    gold = QUERY["dialogs"]
    good = {"id": "1", "step": 1, "gold": gold[1], "pred": gold[1]}
    # Same tool, top1 left at its default, expression of equal value written otherwise.
    eq = {
        "id": "1",
        "step": 3,
        "gold": gold[3],
        "pred": {
            "role": "assistant",
            "tool_calls": [{"function": {"name": "Calculator", "arguments": {"expression": "0.25 * (10 * 20)"}}}],
        },
    }
    ans = {"id": "1", "step": 5, "gold": gold[5], "pred": {"role": "assistant", "content": "50 m2"}, "judge": ["yes"]}
    s = score.score_step([good, eq, ans])
    assert s["inst_align"] == 100.0 and s["tool_acc"] == 100.0
    assert s["arg_acc"] == 50.0 and s["arg_acc_equiv"] == 100.0
    assert s["answer_acc_judge"] == 100.0 and s["answer_acc_similarity"] is None
    bad = dict(ans, pred={"role": "assistant", "content": "x", "error": "no JSON object in the reply"}, judge=[])
    s = score.score_step([bad])
    assert s["inst_align"] == 0.0 and s["answer_acc_judge"] == 0.0
    assert score.args_equivalent("TextToBbox", {"image": "a", "text": "Pool "}, {"image": "a", "text": "pool", "top1": True})


def test_e2e_scores():
    rec = {"id": "1", "gold_dialog": QUERY["dialogs"], "pred_dialog": QUERY["dialogs"], "has_answer_ref": True, "judge": ["yes"]}
    s = score.score_e2e([rec])
    assert s["answer_acc_judge"] == 100.0 and s["finished"] == 1 and s["p_f1"] > 99 and s["l_f1"] > 99


def test_light_tools(tmp_path):
    from PIL import Image

    (tmp_path / "image").mkdir()
    Image.new("RGB", (40, 30), "white").save(tmp_path / "image" / "x.jpg")
    t = Tools(tmp_path, tmp_path / "work")
    assert t.Calculator("round(math.sqrt(16) * 2.5, 1)") == "10.0"
    with pytest.raises(ToolError):
        t.Calculator("().__class__")
    assert t.Solver("def solution():\n    return str(6 * 7)") == "42"
    assert t.Solver("```python\ndef solution():\n    return str(6 * 7)\n```") == "42"  # Fenced, as the gold.
    with pytest.raises(ToolError):
        t.Solver("def solution():\n    raise ValueError('nope')")
    out = Path(t.DrawBox("image/x.jpg", "(1, 2, 20, 25)", "a"))
    assert out.is_file() and out.parent == tmp_path / "work"
    assert parse_box("box (5, 6, 1, 2)") == (1, 2, 5, 6)
    with pytest.raises(ToolError):
        t.call("Nope", {})


def test_step_run_with_fake_model(tmp_path, monkeypatch):
    from thinkgeo import run

    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "ThinkGeoBench.json").write_text(json.dumps({"1": QUERY}))
    monkeypatch.setattr(run, "BENCH", bench)
    replies = iter(
        [
            '{"tool": "TextToBbox", "arguments": {"image": "image/x.jpg", "text": "pool", "top1": true}}',
            '{"tool": "Calculator", "arguments": {"expression": "50"}}',
            '{"answer": "About 50 square meters."}',
            "Yes",
        ]
    )

    class Fake:
        def __init__(self, model, url, **kw):
            self.model, self.url, self.calls, self.seconds = model, url, 0, 0.0

        def chat(self, messages, **kw):
            self.calls += 1
            return next(replies)

    monkeypatch.setattr(run, "LLM", Fake)
    monkeypatch.setenv("METAMONITOR_SPOOL", str(tmp_path / "slots"))
    assert run.main(["--mode", "step", "--model", "fake", "--out", str(tmp_path / "out")]) == 0
    s = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert s["turns"] == 3 and s["tool_acc"] == 100.0 and s["arg_acc"] == 50.0 and s["answer_acc_judge"] == 100.0
    assert json.loads((tmp_path / "slots" / "thinkgeo-step-fake").read_text())["state"] == "done"
    # A second run resumes: nothing left to ask the model.
    assert run.main(["--mode", "step", "--model", "fake", "--out", str(tmp_path / "out")]) == 0
    # --redo-ids sets the query's records aside (backup kept) and asks the model again.
    replies = iter(
        [
            '{"tool": "TextToBbox", "arguments": {"image": "image/x.jpg", "text": "pool", "top1": true}}',
            '{"tool": "Calculator", "arguments": {"expression": "5 * 10"}}',
            '{"answer": "About 50 square meters."}',
            "Yes",
        ]
    )
    assert run.main(["--mode", "step", "--model", "fake", "--out", str(tmp_path / "out"), "--redo-ids", "1"]) == 0
    assert len(list((tmp_path / "out").glob("records.redone-*.jsonl"))) == 1
    s = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert s["turns"] == 3 and next(replies, None) is None  # Every turn was asked again.
    assert json.loads((tmp_path / "out" / "meta.json").read_text())["redone_records"] == 3


def test_offline_search_matches_names_only(tmp_path, monkeypatch):
    """GoogleSearch answers place names, longest first, and misses plain words."""
    import sqlite3

    db = tmp_path / "geonames.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE g (name TEXT, fclass TEXT, fcode TEXT, cc TEXT, admin1 TEXT, lat REAL, lon REAL, pop INTEGER)")
    rows = [("House", 64), ("Rosa", 13443), ("Santa Rosa", 178000), ("Dubai", 3790000)]
    con.executemany("INSERT INTO g VALUES (?, 'P', 'PPL', 'XX', '01', 0, 0, ?)", rows)
    con.commit()
    con.close()
    monkeypatch.setenv("GEOVISION_GEONAMES_INDEX", str(db))
    t = Tools(tmp_path, tmp_path / "work")
    assert t.GoogleSearch("average cost to clean a flooded house").startswith("No local result")
    assert t.GoogleSearch("Santa Rosa wildfire year").startswith("1 - Santa Rosa (")
    assert t.GoogleSearch("population of Dubai").startswith("1 - Dubai (")
    assert t.GoogleSearch("Dubai").startswith("1 - Dubai (")
