"""Run the ThinkGeo benchmark with local models, offline.

    python -m thinkgeo.run --mode step --model qwen2.5-coder:14b --url http://localhost:11435/v1
    python -m thinkgeo.run --mode e2e  --model ... --vlm-model qwen2.5vl:3b --vlm-url http://localhost:11434/v1
    python -m thinkgeo.run --mode step --model ... --score-only

(run from ~/dev/MCP_geovision/bench, or with that folder on PYTHONPATH).

Modes, as the authors' harness (~/dev/ThinkGeo, opencompass):
- ``step`` (``every_with_gt``): at every gold assistant turn the model sees
  the gold history and predicts the next turn; no tool is run.
- ``e2e`` (``every``): the model runs the whole task, with the local tools
  of tools.py.

Results go to <benchmark>/runs/<mode>_<model>/: ``records.jsonl`` (one line
per step or query, appended as it goes, so an interrupted run resumes
where it stopped), ``meta.json`` (models, endpoints, power state, timings)
and ``scores.json``. Progress is reported to MetaMonitor
(https://github.com/YannChemin/MetaMonitor) in the slot
``thinkgeo-<mode>-<model>``.

SPDX-License-Identifier: Unlicense
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

from . import score
from .llm import LLM
from .protocol import parse_step, to_messages

BENCH = Path(os.environ.get("THINKGEO_DIR", Path.home() / "RSDATA" / "benchmarks" / "ThinkGeo"))


def _slot_dir() -> Path:
    base = os.environ.get("METAMONITOR_SPOOL")
    if base:
        return Path(base)
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "metamonitor" / "slots"


def publish(slot: str, name: str, done: int, total: int, detail: str, state: str = "running") -> None:
    """MetaMonitor slot (https://github.com/YannChemin/MetaMonitor); best effort, atomic."""
    try:
        d = _slot_dir()
        d.mkdir(parents=True, exist_ok=True)
        body = {
            "name": name,
            "percent": round(100 * done / max(total, 1), 1),
            "detail": detail,
            "state": state,
            "pid": os.getpid(),
        }
        tmp = d / f".{slot}.tmp"
        tmp.write_text(json.dumps(body))
        tmp.replace(d / slot)
    except OSError:
        pass


def power_state() -> str:
    try:
        r = subprocess.run(["upower", "-d"], capture_output=True, text=True, timeout=10, check=False)
        on = re.search(r"on-battery:\s+(\w+)", r.stdout)
        return "battery" if on and on.group(1) == "yes" else "mains"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def load(ids: list[str] | None = None, limit: int | None = None) -> dict[str, dict]:
    data = json.loads((BENCH / "ThinkGeoBench.json").read_text())
    keys = ids or list(data)
    if limit:
        keys = keys[:limit]
    return {k: data[k] for k in keys}


def _done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # A line cut by an interruption is redone.
    return out


def set_aside(path: Path, ids: set[str]) -> int:
    """Move the records of the given queries to a dated backup, so that the run redoes them."""
    records = _done(path)
    keep = [r for r in records if str(r["id"]) not in ids]
    gone = [r for r in records if str(r["id"]) in ids]
    if gone:
        backup = path.with_name(f"records.redone-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
        backup.write_text("".join(json.dumps(r) + "\n" for r in gone))
        tmp = path.with_name(".records.jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        tmp.replace(path)
    return len(gone)


def run_step(queries: dict, llm: LLM, judge: LLM, out: Path, slot: str) -> list[dict]:
    rec_path = out / "records.jsonl"
    records = _done(rec_path)
    seen = {(r["id"], r["step"]) for r in records}
    todo = [(k, i) for k, q in queries.items() for i, m in enumerate(q["dialogs"]) if m["role"] == "assistant"]
    total, n = len(todo), len(seen)
    with rec_path.open("a") as f:
        for k, i in todo:
            if (k, i) in seen:
                continue
            q = queries[k]
            names = [t["name"] for t in q["tools"]]
            t0 = time.monotonic()
            try:
                reply = llm.chat(to_messages(q, q["dialogs"][:i]))
                pred = parse_step(reply, names)
            except httpx.TransportError:
                raise
            except Exception as e:  # noqa: BLE001
                pred = {"role": "assistant", "content": "", "error": f"model call failed: {e}"}
            rec = {"id": k, "step": i, "gold": q["dialogs"][i], "pred": pred, "seconds": round(time.monotonic() - t0, 2)}
            gold = q["dialogs"][i]
            if "tool_calls" not in gold and q.get("evaluation") and "tool_calls" not in pred and "error" not in pred:
                rec["judge"] = score.judge(judge, pred.get("content", ""), q["evaluation"])
            elif "tool_calls" not in gold and q.get("evaluation"):
                rec["judge"] = []  # No answer given: judged as wrong.
            f.write(json.dumps(rec) + "\n")
            f.flush()
            records.append(rec)
            n += 1
            publish(slot, f"ThinkGeo step {llm.model}", n, total, f"query {k} step {i} ({n}/{total})")
    return records


def run_e2e(queries: dict, llm: LLM, judge: LLM, tools, out: Path, slot: str, max_turns: int = 12) -> list[dict]:
    from .tools import ToolError

    rec_path = out / "records.jsonl"
    records = _done(rec_path)
    seen = {r["id"] for r in records}
    total, n = len(queries), len(seen)
    with rec_path.open("a") as f:
        for k, q in queries.items():
            if k in seen:
                continue
            names = [t["name"] for t in q["tools"]]
            history = [q["dialogs"][0]]
            t0, tool_s = time.monotonic(), 0.0
            for _ in range(max_turns):
                try:
                    turn = parse_step(llm.chat(to_messages(q, history)), names)
                except httpx.TransportError:
                    raise
                except Exception as e:  # noqa: BLE001
                    turn = {"role": "assistant", "content": "", "error": f"model call failed: {e}"}
                history.append(turn)
                if "tool_calls" not in turn:
                    break
                fn = turn["tool_calls"][0]["function"]
                t1 = time.monotonic()
                try:
                    if "error" in turn:
                        raise ToolError(turn["error"])
                    obs = tools.call(fn["name"], fn["arguments"])
                except Exception as e:  # noqa: BLE001
                    turn["error"] = turn.get("error") or f"{type(e).__name__}: {e}"
                    obs = f"Error: {turn['error']}"
                tool_s += time.monotonic() - t1
                history.append({"role": "tool", "name": fn["name"], "content": {"type": "text", "content": obs}})
            last = history[-1]
            rec = {
                "id": k,
                "gold_dialog": q["dialogs"],
                "pred_dialog": history,
                "has_answer_ref": bool(q.get("evaluation")),
                "seconds": round(time.monotonic() - t0, 2),
                "tool_seconds": round(tool_s, 2),
            }
            if q.get("evaluation"):
                ok = last.get("role") == "assistant" and "tool_calls" not in last and "error" not in last
                rec["judge"] = score.judge(judge, last.get("content", ""), q["evaluation"]) if ok else []
            f.write(json.dumps(rec) + "\n")
            f.flush()
            records.append(rec)
            n += 1
            publish(slot, f"ThinkGeo e2e {llm.model}", n, total, f"query {k} ({n}/{total})")
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["step", "e2e"], required=True)
    ap.add_argument("--model", required=True, help="agent model name at --url")
    ap.add_argument("--url", default=os.environ.get("THINKGEO_LLM_URL", "http://localhost:11434/v1"))
    ap.add_argument("--judge-model", help="judge model (default: the agent model)")
    ap.add_argument("--judge-url")
    ap.add_argument("--vlm-model", help="vision model for the description tools (e2e)")
    ap.add_argument("--vlm-url")
    ap.add_argument("--sam-device", help="sam3cl device (e2e), e.g. a name substring")
    ap.add_argument(
        "--sam-threshold", type=float, default=0.2, help="sam3cl text threshold (e2e); its scores on overhead images run 0.2-0.4"
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="comma-separated query ids")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--redo-ids", help="comma-separated query ids whose records are set aside (backup kept) and run again")
    a = ap.parse_args(argv)

    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", a.model)
    out = a.out or BENCH / "runs" / f"{a.mode}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    slot = f"thinkgeo-{a.mode}-{tag}"
    queries = load(a.ids.split(",") if a.ids else None, a.limit)

    redo = 0
    if a.redo_ids and not a.score_only:
        redo = set_aside(out / "records.jsonl", set(a.redo_ids.split(",")))
        print(f"{redo} records set aside to be run again", file=sys.stderr)
    if a.score_only:
        records = _done(out / "records.jsonl")
    else:
        llm = LLM(a.model, a.url)
        judge = LLM(a.judge_model or a.model, a.judge_url or a.url)
        meta = {
            "mode": a.mode,
            "agent": {"model": a.model, "url": a.url},
            "judge": {"model": judge.model, "url": judge.url},
            "vlm": {"model": a.vlm_model, "url": a.vlm_url or a.url} if a.vlm_model else None,
            "sam_threshold": a.sam_threshold if a.mode == "e2e" else None,
            "queries": len(queries),
            "laptop_power": power_state(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "redone_records": redo,
        }
        t0 = time.monotonic()
        try:
            if a.mode == "step":
                records = run_step(queries, llm, judge, out, slot)
            else:
                from .tools import Tools

                vlm = LLM(a.vlm_model, a.vlm_url or a.url) if a.vlm_model else None
                tools = Tools(BENCH, out / "work", vlm=vlm, sam_device=a.sam_device, sam_threshold=a.sam_threshold)
                records = run_e2e(queries, llm, judge, tools, out, slot, a.max_turns)
                meta["sam3cl_load_seconds"] = round(tools.sam_load_s, 1)
        except BaseException as e:
            publish(slot, f"ThinkGeo {a.mode} {a.model}", 0, 1, f"stopped: {type(e).__name__}: {e}"[:200], "failed")
            raise
        meta.update(
            finished=time.strftime("%Y-%m-%d %H:%M:%S"),
            seconds=round(time.monotonic() - t0, 1),
            agent_calls=llm.calls,
            agent_seconds=round(llm.seconds, 1),
            judge_calls=judge.calls,
            laptop_power_end=power_state(),
        )
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    ids = set(queries)
    records = [r for r in records if r["id"] in ids]
    s = score.score_step(records) if a.mode == "step" else score.score_e2e(records)
    (out / "scores.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    if not a.score_only:
        publish(slot, f"ThinkGeo {a.mode} {a.model}", 1, 1, f"done: {len(records)} records", "done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
