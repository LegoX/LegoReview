"""Read Harbor OpenHands trajectories and execution summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def infer_scaffold(trial_dir: Path, config: dict[str, Any] | None = None) -> str | None:
    config = config or _load_json(trial_dir / "config.json") or {}
    agent = config.get("agent")
    agent = agent if isinstance(agent, dict) else {}
    import_path = str(agent.get("import_path") or "").lower()
    if "openhands" in import_path:
        return "openhands"
    trajectory = _load_json(trial_dir / "agent/trajectory.json") or {}
    name = str((trajectory.get("agent") or {}).get("name") or "").lower()
    if "openhands" in name:
        return "openhands"
    if (trial_dir / "agent/openhands_sdk.txt").is_file():
        return "openhands"
    return None


def load_trajectory_summary(trial_dir: Path) -> dict[str, Any]:
    """Return step and token metrics from the OpenHands trajectory."""

    trajectory_path = trial_dir / "agent/trajectory.json"
    trajectory = _load_json(trajectory_path)
    if trajectory is None:
        return {
            "path": None,
            "format": None,
            "n_steps": None,
            "n_agent_steps": None,
            "n_tool_calls": None,
            "n_iterations": None,
            "token_usage": {},
        }

    steps = trajectory.get("steps") if isinstance(trajectory.get("steps"), list) else []
    agent_steps = [
        step
        for step in steps
        if isinstance(step, dict) and step.get("source") == "agent"
    ]
    tool_calls = 0
    llm_steps = 0
    for step in agent_steps:
        calls = step.get("tool_calls")
        if isinstance(calls, list):
            tool_calls += len(calls)
        if isinstance(step.get("metrics"), dict):
            llm_steps += 1
    metrics = trajectory.get("final_metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    raw_agent = trajectory.get("agent")
    raw_agent = raw_agent if isinstance(raw_agent, dict) else {}
    return {
        "path": str(trajectory_path),
        "format": "atif",
        "schema_version": trajectory.get("schema_version"),
        "n_steps": len(steps),
        "n_agent_steps": len(agent_steps),
        "n_llm_steps": llm_steps,
        "n_tool_calls": tool_calls,
        # Iterations count tool calls in the collected trajectory.
        "n_iterations": tool_calls,
        "token_usage": {
            "input": metrics.get("total_prompt_tokens"),
            "output": metrics.get("total_completion_tokens"),
            "cached": metrics.get("total_cached_tokens"),
            "cost_usd": metrics.get("total_cost_usd"),
        },
        # OpenHands embeds every tool JSON schema under agent.tool_definitions.
        # Copying that static payload into every collected row adds tens of KB
        # without describing the rollout, so retain only identity fields.
        "agent": {
            key: raw_agent.get(key)
            for key in ("name", "version", "model_name")
            if raw_agent.get(key) is not None
        },
    }


__all__ = ["infer_scaffold", "load_trajectory_summary"]
