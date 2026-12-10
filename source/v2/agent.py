"""Parse one generated JSON tool call and execute against a local order snapshot."""

from __future__ import annotations

import json

from .tools import execute, render_answer, validate_call


def parse_call(text: str) -> tuple[dict | None, str]:
    try:
        call = json.loads(text)
    except (TypeError, ValueError):
        return None, "invalid_json"
    if not isinstance(call, dict):
        return None, "json_not_object"
    valid, reason = validate_call(call)
    return call, "ok" if valid else reason


def run_agent(text: str, orders: dict[str, dict]) -> dict:
    call, parse_status = parse_call(text)
    if parse_status != "ok":
        observation = {"ok": False, "error": parse_status}
    else:
        observation = execute(call, orders)
    return {"parsed_call": call, "parse_status": parse_status,
            "observation": observation, "final_answer": render_answer(observation)}
