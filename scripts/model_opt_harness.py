"""Command and event adapters for one noninteractive optimization round."""

import json
import os
from pathlib import Path
import re
import shutil


HARNESSES = {"codex": "codex", "claude": "claude", "dsh": "dsh"}


def executable(name, settings):
    if name not in HARNESSES:
        raise ValueError(f"harness must be one of {', '.join(HARNESSES)}")
    configured = settings.get("executable", HARNESSES[name])
    if not isinstance(configured, str) or not configured:
        raise ValueError("executable must be a nonempty string")
    if settings.get("agent_prefix"):
        return configured
    path = shutil.which(str(Path(configured).expanduser()))
    if not path:
        raise ValueError(f"{name} executable not found: {configured}")
    return os.path.abspath(path)


def command(name, program, run, result):
    schema = run / "schema.json"
    if name == "codex":
        return [program, "exec", "--disable", "multi_agent", "--disable", "multi_agent_v2",
                "--add-dir", str(run), "--json", "--output-schema", str(schema), "-o", str(result), "-"]
    if name == "claude":
        return [program, "--print", "--verbose", "--output-format", "stream-json",
                "--json-schema", schema.read_text(), "--disallowedTools", "Agent", "--add-dir", str(run)]
    return [program, "--profile", "headless", "--json", "--add-dir", str(run), "-"]


def events(path):
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def usage_event(name, event):
    kind = event.get("type")
    if name == "codex" and kind == "turn.completed":
        return event.get("usage")
    if name == "claude" and kind == "result":
        return event.get("usage")
    if name == "dsh" and kind == "status" and event.get("phase") == "step_end":
        return event.get("usage")
    return None


def read_usage(name, path):
    totals = {}
    for event in events(path):
        usage = usage_event(name, event)
        if isinstance(usage, dict):
            for key, value in usage.items():
                if type(value) is int:
                    totals[key] = totals.get(key, 0) + value
    return totals or None


def read_result(name, path, result):
    if name == "codex":
        return json.loads(result.read_text())
    if name == "claude":
        final = next((event for event in events(path) if event.get("type") == "result"), {})
        if final.get("is_error") or final.get("subtype") != "success":
            raise ValueError("Claude Code did not return a successful structured result")
        return final.get("structured_output")

    # DSH publishes final assistant text as one or more blocks after the last tool result.
    blocks = []
    final = None
    for event in events(path):
        if event.get("type") == "final":
            final = event
        elif event.get("type") == "text":
            blocks.append(event.get("text", ""))
        elif event.get("type") == "tool_result" or (
                event.get("type") == "status" and event.get("phase") == "step_start"):
            blocks.clear()
    if final is not None:
        reason = final.get("reason") or {}
        if reason.get("kind") != "completed" or not isinstance(final.get("text"), str):
            raise ValueError("DSH did not report a completed final result")
        response = final["text"].strip()
    else:
        response = "\n".join(blocks).strip()
    fence = re.search(r"(?:^|\n)```(?:json)?[ \t]*\n(.*?)\n```$", response, re.DOTALL)
    if fence:
        response = fence.group(1)
    try:
        return json.loads(response)
    except ValueError as error:
        raise ValueError("DSH did not end with a JSON result") from error
