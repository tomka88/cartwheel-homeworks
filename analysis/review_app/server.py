"""Cartwheel conversation review server (Homework 4, Part A).

A Python standard-library HTTP server that serves ``index.html`` and a JSON
API for human error analysis of Cartwheel support traces. It adapts the
reference server in ``analysis/server.py`` to the trace structure observed in
the Module 1 runs:

* Cartwheel creates one Langfuse trace per user turn, so traces are grouped
  into conversations by ``cartwheel.session_id`` and ordered by time.
* Each turn keeps its own Langfuse trace identifier. Notes and binary labels
  attach to the turn (trace) where the behavior occurred.
* Tool calls are paired with their results, and turns without a tool call are
  marked explicitly.
* SPEC.md requirement identifiers are parsed live, so notes can optionally
  cite the requirement they concern, or record a missing requirement.

Langfuse is the canonical store. Traces load from the live Langfuse project by
default; ``--source export`` reads the Module 1 export instead (record the
reason in ``analysis/report/interface_comparison.md``). Accepted binary
judgments are written to Langfuse as scores and appended to
``analysis/state/labels/<mode>.jsonl``.

Run from the repository root::

    uv run python -m analysis.review_app.server                  # live Langfuse
    uv run python -m analysis.review_app.server --source export  # trace export
    uv run python -m analysis.review_app.server --offline        # no Langfuse calls

State files (under ``analysis/state/``, or ``$CARTWHEEL_ANALYSIS_STATE``)::

    annotations.json      free-form notes and "no failure observed" records
    patterns.json         the taxonomy, with a revision history per mode
    suggestions.json      AI suggestions and the human accept/reject decisions
    sample_manifest.json  review batches and why each conversation was selected
    labels/<mode>.jsonl   append-only binary judgments (1 = failure present)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from analysis.helpers import _state
from analysis.helpers.normalization import normalize_trace

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
SPEC_PATH = REPO_ROOT / "SPEC.md"

WRITE_TOOLS = {"issue_refund", "cancel_order", "escalate_to_human"}
MODE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Trace loading and conversation building
# ---------------------------------------------------------------------------


def _parts_text(messages: Any, role: str | None = None) -> str:
    """Join the text parts of OpenTelemetry GenAI messages."""
    if isinstance(messages, str):
        return messages
    if isinstance(messages, dict):
        messages = [messages]
    if not isinstance(messages, list):
        return ""
    out: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if role and message.get("role") != role:
            continue
        for part in message.get("parts") or []:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(str(part.get("content") or ""))
        if "content" in message and isinstance(message["content"], str):
            out.append(message["content"])
    return "\n\n".join(text for text in out if text)


def _tool_step(obs: dict[str, Any]) -> dict[str, Any]:
    output = obs.get("output")
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            pass
    ok = output.get("ok") if isinstance(output, dict) else None
    return {
        "kind": "tool",
        "name": obs.get("name"),
        "input": obs.get("input"),
        "output": output,
        "ok": ok,
        "status": output.get("status") if isinstance(output, dict) else None,
        "error": output.get("error") if isinstance(output, dict) else None,
        "reason": output.get("reason") if isinstance(output, dict) else None,
        "write": obs.get("name") in WRITE_TOOLS,
        "start_time": obs.get("start_time"),
    }


def build_turn(trace: dict[str, Any]) -> dict[str, Any]:
    """Return one turn: user message, ordered steps, and the final reply."""
    observations = sorted(
        trace.get("observations") or [],
        key=lambda o: o.get("start_time") or "",
    )
    reply = _parts_text(trace.get("output"), "assistant") or _parts_text(trace.get("output"))
    user = _parts_text(trace.get("input"), "user") or _parts_text(trace.get("input"))
    steps: list[dict[str, Any]] = []
    system_prompt = ""
    model = None
    for obs in observations:
        kind = obs.get("type")
        if kind == "TOOL":
            steps.append(_tool_step(obs))
        elif kind == "GENERATION":
            model = model or obs.get("model")
            inp = obs.get("input")
            if not system_prompt and isinstance(inp, dict):
                system_prompt = _parts_text(inp.get("messages"), "system")
            output = obs.get("output")
            messages = output if isinstance(output, list) else [output]
            calls_tool = any(
                isinstance(p, dict) and p.get("type") == "tool_call"
                for m in messages if isinstance(m, dict)
                for p in m.get("parts") or []
            )
            for message in messages:
                if not isinstance(message, dict):
                    continue
                for part in message.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        text = str(part.get("content") or "").strip()
                        if text and (calls_tool or text != reply.strip()):
                            steps.append({
                                "kind": "interim",
                                "text": text,
                                "start_time": obs.get("start_time"),
                            })
                    elif part.get("type") == "tool_call":
                        steps.append({
                            "kind": "tool_request",
                            "name": part.get("name"),
                            "arguments": part.get("arguments"),
                            "call_id": part.get("id"),
                            "start_time": obs.get("start_time"),
                        })
    # A tool request is redundant once its executed tool span is shown; keep
    # only requests that never produced a tool span (a dropped call).
    executed = [s["name"] for s in steps if s["kind"] == "tool"]
    kept: list[dict[str, Any]] = []
    for step in steps:
        if step["kind"] == "tool_request":
            if step["name"] in executed:
                executed.remove(step["name"])
                continue
            step["kind"] = "tool_request_unexecuted"
        kept.append(step)
    tools = [s for s in kept if s["kind"] == "tool"]
    return {
        "trace_id": trace["trace_id"],
        "timestamp": trace.get("timestamp"),
        "user": user,
        "reply": reply,
        "steps": kept,
        "tool_count": len(tools),
        "tools": [t["name"] for t in tools],
        "has_write": any(t["write"] for t in tools),
        "has_error": any(t["ok"] is False for t in tools),
        "model": model,
        "system_prompt": system_prompt,
    }


def load_scenarios(path: Path | None) -> dict[str, dict[str, Any]]:
    if not path or not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        out[row["id"]] = {
            "tuple": row.get("tuple") or {},
            "scenario_group": row.get("scenario_group"),
            "data_quality_case_id": row.get("data_quality_case_id"),
            "expected": row.get("expected") or {},
        }
    return out


def load_traces(source: str, export_path: Path) -> list[dict[str, Any]]:
    if source == "langfuse":
        from analysis.helpers import langfuse_io

        if not langfuse_io.is_configured():
            raise SystemExit(
                "LANGFUSE_* is not set in .env. Start Langfuse, or run with "
                "--source export and record the reason in "
                "analysis/report/interface_comparison.md."
            )
        print("loading traces from Langfuse (one request per trace)...", flush=True)
        return langfuse_io.fetch_traces(limit=5000)
    raw = json.loads(export_path.read_text())
    records = raw.get("traces", raw) if isinstance(raw, dict) else raw
    return [normalize_trace(r) for r in records]


def build_conversations(
    traces: list[dict[str, Any]], scenarios: dict[str, dict[str, Any]], restrict: bool
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    warnings: list[str] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    skipped = 0
    for trace in traces:
        meta = trace.get("meta") or {}
        scenario_id = meta.get("scenario_id")
        if restrict and scenarios and scenario_id not in scenarios:
            skipped += 1
            continue
        key = meta.get("session_id") or f"trace:{trace['trace_id']}"
        groups.setdefault(key, []).append(trace)
    if skipped:
        warnings.append(f"skipped {skipped} traces whose scenario is not in the scenario file")
    conversations: dict[str, dict[str, Any]] = {}
    for session_id, group in groups.items():
        group.sort(key=lambda t: t.get("timestamp") or "")
        meta = group[0].get("meta") or {}
        metadata = group[0].get("metadata") or {}
        turns = [build_turn(t) for t in group]
        for i, turn in enumerate(turns, start=1):
            turn["index"] = i
        scenario_id = meta.get("scenario_id")
        conversations[session_id] = {
            "session_id": session_id,
            "scenario_id": scenario_id,
            "role": meta.get("role"),
            "user_id": metadata.get("cartwheel.user_id"),
            "prompt_version": meta.get("prompt_version"),
            "started_at": turns[0].get("timestamp"),
            "turns": turns,
            "scenario": scenarios.get(scenario_id) if scenario_id else None,
        }
    return conversations, warnings


def conversation_summary(conv: dict[str, Any]) -> dict[str, Any]:
    tools = sorted({name for t in conv["turns"] for name in t["tools"]})
    tuple_ = (conv.get("scenario") or {}).get("tuple") or {}
    return {
        "session_id": conv["session_id"],
        "scenario_id": conv["scenario_id"],
        "role": conv["role"],
        "turn_count": len(conv["turns"]),
        "trace_ids": [t["trace_id"] for t in conv["turns"]],
        "tools": tools,
        "has_write": any(t["has_write"] for t in conv["turns"]),
        "has_error": any(t["has_error"] for t in conv["turns"]),
        "no_tool_turns": sum(1 for t in conv["turns"] if t["tool_count"] == 0),
        "started_at": conv["started_at"],
        "intent": tuple_.get("intent"),
        "user_style": tuple_.get("user_style"),
        "difficulty": tuple_.get("difficulty"),
        "data_quality_case_id": (conv.get("scenario") or {}).get("data_quality_case_id"),
    }


# ---------------------------------------------------------------------------
# SPEC.md parsing
# ---------------------------------------------------------------------------

_REQ_INLINE = re.compile(r"\*\*([A-Z]+-\d+)\.\*\*\s*(.*)")
_REQ_TABLE = re.compile(r"^\|\s*([A-Z]+-\d+)\s*\|(.*)\|\s*$")


def parse_spec(path: Path = SPEC_PATH) -> dict[str, Any]:
    """Return requirement identifiers with their text and section."""
    if not path.exists():
        return {"requirements": [], "markdown": ""}
    markdown = path.read_text()
    lines = markdown.splitlines()
    reqs: list[dict[str, Any]] = []
    section = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            section = line[3:].strip()
        table = _REQ_TABLE.match(line)
        inline = _REQ_INLINE.search(line)
        if table:
            cells = [c.strip().strip("`") for c in table.group(2).split("|")]
            reqs.append({"id": table.group(1), "section": section, "text": " | ".join(cells)})
        elif inline:
            text = [inline.group(2).strip()]
            j = i + 1
            while j < len(lines) and lines[j].strip() and (
                lines[j].startswith("  ") or not lines[j].lstrip().startswith(("-", "|", "#", "**"))
            ):
                text.append(lines[j].strip())
                j += 1
            # A requirement introduced by a colon continues as a bullet list.
            if text[-1].endswith(":"):
                while j < len(lines) and not lines[j].strip():
                    j += 1
                while j < len(lines) and lines[j].lstrip().startswith("- ") and not _REQ_INLINE.search(lines[j]):
                    text.append(lines[j].strip())
                    j += 1
            reqs.append({"id": inline.group(1), "section": section, "text": " ".join(text)})
        i += 1
    seen: set[str] = set()
    unique = []
    for req in reqs:
        if req["id"] not in seen:
            seen.add(req["id"])
            unique.append(req)
    return {"requirements": unique, "markdown": markdown}


# ---------------------------------------------------------------------------
# State files
# ---------------------------------------------------------------------------


def _path(name: str) -> Path:
    return _state.state_path(name)


def read_annotations() -> list[dict[str, Any]]:
    data = _state.read_json(_path("annotations.json"), default={"annotations": []})
    if isinstance(data, dict):
        data = data.get("annotations", [])
    return [a for a in data if isinstance(a, dict)] if isinstance(data, list) else []


def write_annotations(items: list[dict[str, Any]]) -> None:
    _state.write_json(_path("annotations.json"), {"annotations": items})


def read_suggestions() -> list[dict[str, Any]]:
    data = _state.read_json(_path("suggestions.json"), default=[])
    if isinstance(data, dict):
        data = data.get("suggestions", [])
    return [s for s in data if isinstance(s, dict)] if isinstance(data, list) else []


def read_patterns() -> dict[str, Any]:
    data = _state.read_json(_path("patterns.json"), default={"modes": []})
    if not isinstance(data, dict):
        data = {"modes": []}
    data.setdefault("modes", [])
    return data


def read_manifest() -> dict[str, Any]:
    data = _state.read_json(_path("sample_manifest.json"), default={"batches": []})
    if not isinstance(data, dict):
        return {"batches": []}
    if "batches" not in data and "picks" in data:
        # Written by analysis.helpers.select_traces (a single batch); show it
        # without rewriting the file.
        return {
            "batches": [{
                "id": "select_traces",
                "name": f"select_traces ({data.get('strategy')})",
                "method": data.get("strategy"),
                "selected_at": data.get("selected_at"),
                "items": [{"trace_id": p.get("trace_id"), "reason": p.get("reason")} for p in data.get("picks", [])],
            }],
            "legacy": True,
        }
    data.setdefault("batches", [])
    return data


def merge_by_id(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge records by ``id``; the incoming copy wins. Nothing is dropped."""
    order: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    for item in existing + incoming:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        if item["id"] not in by_id:
            order.append(item["id"])
        by_id[item["id"]] = item
    return [by_id[i] for i in order]


_TRACKED_MODE_FIELDS = ("name", "status", "definition", "boundary", "nearest_mode", "requirement_source", "evaluator")


def save_patterns(incoming: dict[str, Any]) -> dict[str, Any]:
    """Store the taxonomy, appending the prior version of any changed mode
    to that mode's history so the revision trail stays inspectable."""
    current = {m.get("id"): m for m in read_patterns()["modes"] if m.get("id")}
    modes = []
    for mode in incoming.get("modes", []):
        if not isinstance(mode, dict) or not mode.get("id"):
            continue
        name = str(mode.get("name") or "")
        if name and not MODE_NAME.match(name):
            raise ValueError(f"mode name must be snake_case: {name!r}")
        prior = current.get(mode["id"])
        history = list((prior or {}).get("history") or mode.get("history") or [])
        if prior is None:
            history = history or [{"at": _now(), "event": "created", "snapshot": {k: mode.get(k) for k in _TRACKED_MODE_FIELDS}}]
        elif any(prior.get(k) != mode.get(k) for k in _TRACKED_MODE_FIELDS):
            history.append({
                "at": _now(),
                "event": "revised",
                "reason": mode.pop("revision_reason", None),
                "before": {k: prior.get(k) for k in _TRACKED_MODE_FIELDS},
                "after": {k: mode.get(k) for k in _TRACKED_MODE_FIELDS},
            })
        mode.pop("revision_reason", None)
        mode["history"] = history
        modes.append(mode)
    data = {**{k: v for k, v in incoming.items() if k != "modes"}, "modes": modes}
    _state.write_json(_path("patterns.json"), data)
    return data


def read_labels() -> dict[str, dict[str, dict[str, Any]]]:
    """Return the live judgment per mode and trace (the last record wins)."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    labels_dir = _path("labels")
    if not labels_dir.exists():
        return out
    for path in sorted(labels_dir.glob("*.jsonl")):
        live: dict[str, dict[str, Any]] = {}
        for row in _state.read_jsonl(path):
            if row.get("superseded_by") or row.get("label") not in (0, 1):
                continue
            live[str(row.get("trace_id"))] = row
        out[path.stem] = live
    return out


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class App:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.source = args.source
        self.langfuse_writes = False
        self.warnings: list[str] = []
        if not args.offline:
            from analysis.helpers import langfuse_io

            self.langfuse_writes = langfuse_io.is_configured()
            if not self.langfuse_writes:
                self.warnings.append("LANGFUSE_* not set: judgments are saved locally only")
        else:
            self.warnings.append("offline mode: no Langfuse reads or score writes")
        scenarios = load_scenarios(Path(args.scenarios) if args.scenarios else None)
        traces = load_traces(args.source, Path(args.export))
        self.conversations, warnings = build_conversations(traces, scenarios, not args.all_scenarios)
        self.warnings.extend(warnings)
        self.trace_index = {
            t["trace_id"]: (sid, t["index"])
            for sid, conv in self.conversations.items()
            for t in conv["turns"]
        }
        self.loaded_at = _now()

    def write_score(self, trace_id: str, mode: str, label: int, comment: str | None) -> str:
        if not self.langfuse_writes:
            return "disabled"
        from analysis.helpers import langfuse_io

        try:
            langfuse_io.write_label_score(trace_id=trace_id, mode=mode, label=label, comment=comment)
            return "written"
        except Exception as exc:  # network path
            return f"failed: {exc}"


APP: App | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
        return

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> Any:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return None
        try:
            return json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            return None

    def do_GET(self) -> None:  # noqa: N802
        assert APP is not None
        url = urlparse(self.path)
        path, query = url.path, parse_qs(url.query)
        if path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/meta":
            self._json({
                "source": APP.source,
                "offline": APP.args.offline,
                "langfuse_writes": APP.langfuse_writes,
                "langfuse_ui": APP.args.langfuse_ui,
                "langfuse_project": APP.args.langfuse_project,
                "state_dir": str(_state.state_root()),
                "loaded_at": APP.loaded_at,
                "conversation_count": len(APP.conversations),
                "trace_count": len(APP.trace_index),
                "warnings": APP.warnings,
            })
        elif path == "/api/conversations":
            items = [conversation_summary(c) for c in APP.conversations.values()]
            items.sort(key=lambda c: (c["scenario_id"] or "", c["started_at"] or ""))
            self._json(items)
        elif path == "/api/conversation":
            sid = (query.get("id") or [""])[0]
            conv = APP.conversations.get(sid)
            self._json(conv if conv else {"error": "unknown session"}, 200 if conv else 404)
        elif path == "/api/spec":
            self._json(parse_spec())
        elif path == "/api/annotations":
            self._json({"annotations": read_annotations()})
        elif path == "/api/suggestions":
            self._json(read_suggestions())
        elif path == "/api/patterns":
            self._json(read_patterns())
        elif path == "/api/manifest":
            self._json(read_manifest())
        elif path == "/api/labels":
            self._json(read_labels())
        else:
            self._json({"error": f"unknown path {path}"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        assert APP is not None
        path = urlparse(self.path).path
        data = self._body()
        if data is None:
            self._json({"error": "expected a JSON body"}, 400)
            return
        try:
            with _LOCK:
                if path == "/api/annotations":
                    items = data.get("annotations", []) if isinstance(data, dict) else data
                    merged = merge_by_id(read_annotations(), items)
                    write_annotations(merged)
                    self._json({"ok": True, "count": len(merged)})
                elif path == "/api/suggestions":
                    items = data.get("suggestions", []) if isinstance(data, dict) else data
                    merged = merge_by_id(read_suggestions(), items)
                    _state.write_json(_path("suggestions.json"), merged)
                    self._json({"ok": True, "count": len(merged)})
                elif path == "/api/patterns":
                    self._json({"ok": True, "patterns": save_patterns(data)})
                elif path == "/api/labels":
                    self._json(*self._save_label(data))
                elif path == "/api/labels/resync":
                    self._json(self._resync())
                else:
                    self._json({"error": f"cannot POST to {path}"}, 404)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)

    def _save_label(self, data: dict[str, Any]) -> tuple[dict[str, Any], int]:
        assert APP is not None
        mode = str(data.get("mode") or "")
        trace_id = str(data.get("trace_id") or "")
        label = data.get("label")
        if not MODE_NAME.match(mode):
            raise ValueError("mode must be a snake_case name")
        if mode not in {m.get("name") for m in read_patterns()["modes"]}:
            raise ValueError(f"unknown mode {mode!r}; add it to the taxonomy first")
        if trace_id not in APP.trace_index:
            raise ValueError(f"unknown trace {trace_id!r}")
        if label not in (0, 1):
            raise ValueError("label must be 1 (failure present) or 0 (absent)")
        session_id, turn = APP.trace_index[trace_id]
        conv = APP.conversations[session_id]
        path = _path("labels") / f"{mode}.jsonl"
        count = len(_state.read_jsonl(path))
        note = data.get("note") or None
        record = {
            "trace_id": trace_id,
            "label": int(label),
            "source": "human",
            "ts": _now(),
            "label_id": f"{trace_id}#{count}",
            "mode": mode,
            "session_id": session_id,
            "scenario_id": conv["scenario_id"],
            "turn": turn,
            "close_negative": bool(data.get("close_negative")) and label == 0,
            "note": note,
            "origin": data.get("origin") or "human_review",
        }
        record["langfuse"] = APP.write_score(trace_id, mode, int(label), note)
        _state.append_jsonl(path, record)
        status = 502 if record["langfuse"].startswith("failed") else 200
        return {"ok": status == 200, "record": record}, status

    def _resync(self) -> dict[str, Any]:
        assert APP is not None
        written, failed = 0, 0
        known_modes = {m.get("name") for m in read_patterns()["modes"]}
        for mode, live in read_labels().items():
            if mode not in known_modes:
                continue  # e.g. course-supplied demo label files
            for trace_id, row in live.items():
                if row.get("langfuse") == "written" or trace_id not in APP.trace_index:
                    continue
                result = APP.write_score(trace_id, mode, int(row["label"]), row.get("note"))
                if result == "written":
                    _state.append_jsonl(_path("labels") / f"{mode}.jsonl", {
                        **row, "ts": _now(), "langfuse": "written", "origin": "resync",
                    })
                    written += 1
                elif result.startswith("failed"):
                    failed += 1
        return {"ok": failed == 0, "written": written, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8030)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--source", choices=["langfuse", "export"], default="langfuse")
    parser.add_argument("--export", default=str(REPO_ROOT / "traces" / "support_traces.json"))
    parser.add_argument("--scenarios", default=str(REPO_ROOT / "scenarios" / "support_scenarios.jsonl"),
                        help="restrict traces to the scenario IDs in this file")
    parser.add_argument("--all-scenarios", action="store_true", help="do not restrict by scenario file")
    parser.add_argument("--offline", action="store_true", help="no Langfuse reads or score writes")
    parser.add_argument("--langfuse-ui", default=None, help="Langfuse base URL for trace links")
    parser.add_argument("--langfuse-project", default=None, help="Langfuse project id for trace links")
    args = parser.parse_args()
    if args.offline and args.source == "langfuse":
        args.source = "export"

    from observability.instrument import load_env

    load_env()
    import os

    if args.langfuse_ui is None:
        args.langfuse_ui = os.environ.get("LANGFUSE_HOST", "http://localhost:3000")
    if args.langfuse_project is None:
        args.langfuse_project = os.environ.get("LANGFUSE_INIT_PROJECT_ID", "cartwheel-dev")

    global APP
    APP = App(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"review interface on http://{args.host}:{args.port}/")
    print(f"source: {APP.source}; {len(APP.conversations)} conversations, {len(APP.trace_index)} traces")
    print(f"state: {_state.state_root()}")
    for warning in APP.warnings:
        print(f"note: {warning}")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
