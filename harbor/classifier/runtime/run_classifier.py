#!/usr/bin/env python3
"""Run the code-aware PR classifier and record request usage."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

RESULT = Path(os.environ.get("CLASSIFIER_RESULT_PATH", "/workspace/result.json"))


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def collect_usage(llm) -> dict:
    """Retain SDK records; do not turn its initial zero counters into usage."""
    final = dict.fromkeys((
        "total_prompt_tokens", "total_completion_tokens", "total_cached_tokens",
        "total_cost_usd",
    ))
    try:
        metrics = llm.metrics.model_dump(mode="json")
    except Exception as error:
        return {
            "schema_version": "classifier-usage", "sdk_metrics": None,
            "metrics_error_type": type(error).__name__, "response_count": None,
            "token_usage_complete": None, "cost_coverage_complete": None,
            "final_metrics": final,
        }
    responses = metrics.get("response_latencies")
    usages = metrics.get("token_usages")
    costs = metrics.get("costs")
    response_ids = (
        [entry["response_id"] for entry in responses]
        if isinstance(responses, list) else None
    )
    count = len(response_ids) if response_ids is not None else None
    # SDK 1.33 appends latency once per returned response, and usage only when
    # the provider supplies meaningful usage. A tool fan-out is not more calls.
    # Counter preserves multiplicity even if a provider reuses response IDs.
    complete = (
        count is not None and count > 0 and isinstance(usages, list)
        and Counter(entry["response_id"] for entry in usages)
        == Counter(response_ids)
    )
    cost_complete = (
        count is not None and count > 0 and isinstance(costs, list)
        and len(costs) == count
    )
    accumulated = metrics.get("accumulated_token_usage")
    if complete and isinstance(accumulated, dict):
        for target, source in (
            ("total_prompt_tokens", "prompt_tokens"),
            ("total_completion_tokens", "completion_tokens"),
            ("total_cached_tokens", "cache_read_tokens"),
        ):
            final[target] = accumulated.get(source)
    if cost_complete:
        final["total_cost_usd"] = metrics.get("accumulated_cost")
    return {
        "schema_version": "classifier-usage", "sdk_metrics": metrics,
        "response_count": count, "response_ids": response_ids,
        "response_count_source": "llm.metrics.response_latencies",
        "token_usage_records": len(usages) if isinstance(usages, list) else None,
        "token_usage_complete": complete,
        "cost_records": len(costs) if isinstance(costs, list) else None,
        "cost_coverage_complete": cost_complete, "final_metrics": final,
        "note": "SDK-reported usage for returned responses, not an HTTP attempt "
                "or billing counter. Missing usage/cost coverage leaves totals null; "
                "recorded subtotals remain in sdk_metrics. SDK cache/reasoning "
                "detail defaults are retained without inventing provider values.",
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def save_artifacts(conversation, llm, *, logs_dir: Path, trajectory_path: Path,
                   model: str, pool: list[str], exception_type: str | None):
    """Save raw SDK events and Harbor-readable metrics, including failed runs."""
    usage = collect_usage(llm)
    usage.update(runtime_status="failed" if exception_type else "completed",
                 exception_type=exception_type)
    _write_json(logs_dir / "usage.json", usage)
    events, export_errors = [], []
    try:
        for index, event in enumerate(conversation.state.events):
            try:
                events.append(json.loads(event.model_dump_json()))
            except Exception as error:
                export_errors.append({"event_index": index,
                                      "exception_type": type(error).__name__})
    except Exception as error:
        export_errors.append({"exception_type": type(error).__name__})
    _write_json(trajectory_path, {
        "events": events, "runtime": "classifier",
        "stuck_detection": False,
        "model": model, "model_pool": pool, "result_written": RESULT.exists(),
        "runtime_status": usage["runtime_status"], "exception_type": exception_type,
        "events_complete": not export_errors, "event_export_errors": export_errors,
        "final_metrics": usage["final_metrics"], "usage": usage,
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--trajectory-path", default=None)
    args, _unknown = parser.parse_known_args()

    from openhands.sdk import LLM, Agent, Conversation, Tool
    from openhands.tools.file_editor import FileEditorTool
    from openhands.tools.grep import GrepTool
    from openhands.tools.terminal import TerminalTool

    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Keep one upstream alias for the session to reuse its prefix cache.
    pool = [m.strip() for m in os.environ.get("LLM_MODEL_POOL", "").split(",")
            if m.strip()]
    model = random.SystemRandom().choice(pool) if pool else os.environ.get(
        "LLM_MODEL", "")
    llm_kwargs: dict[str, object] = {
        "model": model,
        "api_key": os.environ.get("LLM_API_KEY", "dummy"),
        "base_url": os.environ.get("LLM_BASE_URL"),
        "stream": True,
        "timeout": float(os.environ.get("LLM_TIMEOUT", "900")),
    }
    effort = os.environ.get("LLM_REASONING_EFFORT")
    if effort:
        llm_kwargs["reasoning_effort"] = None if effort == "none" else effort
    temperature = os.environ.get("LLM_TEMPERATURE")
    if temperature:
        llm_kwargs["temperature"] = float(temperature)
    extra_body = os.environ.get("LITELLM_EXTRA_BODY")
    if extra_body:
        llm_kwargs["litellm_extra_body"] = json.loads(extra_body)
    llm = LLM(**llm_kwargs)  # type: ignore[arg-type]

    agent = Agent(
        llm=llm,
        tools=[
            Tool(name=FileEditorTool.name),
            Tool(name=GrepTool.name),
            Tool(name=TerminalTool.name),
        ],
    )
    max_iterations = _int_env("MAX_ITERATIONS", 80)
    conversation = Conversation(
        agent=agent,
        workspace=os.environ.get("AGENT_WORKSPACE", "/workspace"),
        max_iteration_per_run=max_iterations,
        stuck_detection=False,
    )
    exception_type = None
    try:
        conversation.send_message(args.instruction)
        conversation.run()
    except BaseException as error:
        exception_type = type(error).__name__
        raise
    finally:
        try:
            save_artifacts(
                conversation, llm, logs_dir=logs_dir,
                trajectory_path=Path(args.trajectory_path) if args.trajectory_path
                else logs_dir / "trajectory.json",
                model=model, pool=pool,
                exception_type=exception_type,
            )
        except Exception as error:  # noqa: BLE001
            if exception_type is None:
                raise
            # A storage/export failure must not hide the original agent failure.
            print(f"Classifier telemetry export failed: {type(error).__name__}",
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
