"""Classifier metrics preserve recorded responses without inventing missing usage."""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[2] / (
    "harbor/classifier/runtime/run_classifier.py"
)
SPEC = importlib.util.spec_from_file_location("classifier_runtime_telemetry", PATH)
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


def sdk_metrics(count=8):
    usage = [{
        "model": "synthetic-model", "response_id": f"response-{i}",
        "prompt_tokens": 100 + i, "completion_tokens": 10 + i,
        "cache_read_tokens": 2, "cache_write_tokens": 0, "reasoning_tokens": 3,
        "context_window": 32768, "per_turn_token": 110 + 2 * i,
    } for i in range(count)]
    accumulated = {key: sum(row[key] for row in usage) for key in (
        "prompt_tokens", "completion_tokens", "cache_read_tokens",
        "cache_write_tokens", "reasoning_tokens",
    )}
    return {
        "model_name": "synthetic-model", "accumulated_cost": count * 0.125,
        "max_budget_per_task": None, "accumulated_token_usage": accumulated,
        "response_latencies": [{"model": "synthetic-model", "latency": 1.25,
                                "response_id": row["response_id"]} for row in usage],
        "token_usages": usage,
        "costs": [{"model": "synthetic-model", "cost": 0.125, "timestamp": i}
                  for i in range(count)],
    }


def llm(snapshot):
    return SimpleNamespace(metrics=SimpleNamespace(
        model_dump=lambda **kwargs: copy.deepcopy(snapshot),
    ))


def event(value):
    return SimpleNamespace(model_dump_json=lambda: json.dumps(value))


def test_exact_eight_response_usage_and_raw_records_are_retained():
    snapshot = sdk_metrics()
    result = runtime.collect_usage(llm(snapshot))
    assert result["response_count"] == 8
    assert result["response_ids"] == [f"response-{i}" for i in range(8)]
    assert result["token_usage_complete"] is True
    assert result["cost_coverage_complete"] is True
    assert result["final_metrics"] == {
        "total_prompt_tokens": 828, "total_completion_tokens": 108,
        "total_cached_tokens": 16, "total_cost_usd": 1.0,
    }
    assert result["sdk_metrics"] == snapshot


def test_reused_provider_ids_do_not_collapse_response_count():
    snapshot = sdk_metrics(2)
    for key in ("response_latencies", "token_usages"):
        for row in snapshot[key]:
            row["response_id"] = "reused-id"
    result = runtime.collect_usage(llm(snapshot))
    assert result["response_count"] == 2
    assert result["token_usage_complete"] is True
    assert result["final_metrics"]["total_prompt_tokens"] == 201


@pytest.mark.parametrize("missing", ["all", "one", "wrong_identity"])
def test_missing_usage_never_becomes_a_complete_zero_or_partial_total(missing):
    snapshot = sdk_metrics()
    if missing == "all":
        snapshot["token_usages"] = []
        snapshot["accumulated_token_usage"] = sdk_metrics(0)["accumulated_token_usage"]
    elif missing == "one":
        snapshot["token_usages"].pop()
    else:
        snapshot["token_usages"][-1]["response_id"] = "different-response"
    result = runtime.collect_usage(llm(snapshot))
    assert result["response_count"] == 8
    assert result["token_usage_complete"] is False
    assert all(result["final_metrics"][key] is None for key in (
        "total_prompt_tokens", "total_completion_tokens", "total_cached_tokens",
    ))
    assert result["sdk_metrics"] == snapshot


def test_no_usage_records_and_unknown_cost_keep_null_totals():
    result = runtime.collect_usage(llm(sdk_metrics(0)))
    assert result["response_count"] == 0
    assert set(result["final_metrics"].values()) == {None}
    snapshot = sdk_metrics(2)
    snapshot["costs"] = []
    snapshot["accumulated_cost"] = 0.0
    result = runtime.collect_usage(llm(snapshot))
    assert result["final_metrics"]["total_cost_usd"] is None
    assert result["final_metrics"]["total_prompt_tokens"] == 201


def test_unavailable_metrics_are_not_reported_as_zero():
    result = runtime.collect_usage(SimpleNamespace())
    assert result["response_count"] is None
    assert result["sdk_metrics"] is None
    assert result["metrics_error_type"] == "AttributeError"
    assert set(result["final_metrics"].values()) == {None}


def test_raw_tool_events_do_not_inflate_response_count(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "RESULT", tmp_path / "result.json")
    # Two tool actions from each response still represent eight LLM responses.
    raw = [{"kind": "ActionEvent", "llm_response_id": f"response-{i // 2}",
            "tool_call_id": f"tool-{i}", "action": {"command": f"echo {i}"}}
           for i in range(16)]
    runtime.save_artifacts(
        SimpleNamespace(state=SimpleNamespace(events=[event(row) for row in raw])),
        llm(sdk_metrics()), logs_dir=tmp_path,
        trajectory_path=tmp_path / "trajectory.json",
        model="synthetic-model", pool=[],
        exception_type=None,
    )
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    usage = json.loads((tmp_path / "usage.json").read_text())
    assert trajectory["events"] == raw
    assert trajectory["events_complete"] is True
    assert trajectory["usage"] == usage
    assert usage["response_count"] == 8


def test_one_event_export_error_does_not_discard_other_events(tmp_path):
    def broken_event():
        raise ValueError("event cannot serialize")

    raw = {"kind": "MessageEvent", "source": "user", "id": "original"}
    runtime.save_artifacts(
        SimpleNamespace(state=SimpleNamespace(events=[
            event(raw), SimpleNamespace(model_dump_json=broken_event), event(raw),
        ])), llm(sdk_metrics(1)), logs_dir=tmp_path,
        trajectory_path=tmp_path / "trajectory.json", model="synthetic-model", pool=[],
        exception_type="RuntimeError",
    )
    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    assert trajectory["events"] == [raw, raw]
    assert trajectory["events_complete"] is False
    assert trajectory["event_export_errors"] == [
        {"event_index": 1, "exception_type": "ValueError"},
    ]
    assert trajectory["runtime_status"] == "failed"


def install_fake_sdk(monkeypatch, tmp_path, *, fail_run=False):
    calls = {"run": 0, "messages": []}

    def make_llm(**kwargs):
        calls["llm_kwargs"] = kwargs
        return llm(sdk_metrics())

    class Conversation:
        def __init__(self, **kwargs):
            calls["conversation_kwargs"] = kwargs
            self.state = SimpleNamespace(events=[event({"kind": "ActionEvent"})])

        def send_message(self, message):
            calls["messages"].append(message)

        def run(self):
            calls["run"] += 1
            if fail_run:
                raise RuntimeError("original failure")

    sdk = ModuleType("openhands.sdk")
    sdk.LLM, sdk.Agent, sdk.Conversation, sdk.Tool = (
        make_llm, lambda **kwargs: kwargs, Conversation, lambda **kwargs: kwargs,
    )
    for name in ("openhands", "openhands.tools"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "openhands.sdk", sdk)
    for module_name, tool_name in (
        ("file_editor", "FileEditorTool"), ("grep", "GrepTool"),
        ("terminal", "TerminalTool"),
    ):
        name = f"openhands.tools.{module_name}"
        module = ModuleType(name)
        setattr(module, tool_name, SimpleNamespace(name=module_name))
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runtime, "RESULT", tmp_path / "missing-result.json")
    monkeypatch.setenv("LLM_MODEL", "synthetic-model")
    monkeypatch.setenv("LLM_MODEL_POOL", "")
    monkeypatch.setenv("MAX_ITERATIONS", "80")
    monkeypatch.setattr(sys, "argv", [
        "classifier", "--instruction", "fixed instruction", "--logs-dir", str(tmp_path),
    ])
    return calls


@pytest.mark.parametrize("failed", [False, True])
def test_finally_preserves_success_and_failure_telemetry(tmp_path, monkeypatch, failed):
    calls = install_fake_sdk(monkeypatch, tmp_path, fail_run=failed)
    if failed:
        with pytest.raises(RuntimeError, match="original failure"):
            runtime.main()
    else:
        assert runtime.main() == 0
    trace = json.loads((tmp_path / "trajectory.json").read_text())
    usage = json.loads((tmp_path / "usage.json").read_text())
    assert trace["events"] == [{"kind": "ActionEvent"}]
    assert trace["usage"] == usage
    assert trace["final_metrics"]["total_prompt_tokens"] == 828
    assert trace["runtime_status"] == ("failed" if failed else "completed")
    assert trace["exception_type"] == ("RuntimeError" if failed else None)
    assert calls["run"] == 1
    assert calls["messages"] == ["fixed instruction"]
    assert calls["conversation_kwargs"]["max_iteration_per_run"] == 80
    assert calls["conversation_kwargs"]["stuck_detection"] is False
    assert trace["result_written"] is False


def test_export_error_does_not_mask_original_agent_failure(tmp_path, monkeypatch):
    install_fake_sdk(monkeypatch, tmp_path, fail_run=True)

    def cannot_write(*args, **kwargs):
        raise OSError("storage failure")

    monkeypatch.setattr(runtime, "save_artifacts", cannot_write)
    with pytest.raises(RuntimeError, match="original failure"):
        runtime.main()


@pytest.mark.parametrize("complete", [True, False])
def test_pinned_harbor_reads_exact_counts_and_unknowns(tmp_path, complete):
    adapter = pytest.importorskip("harbor.agents.custom.openhands_sdk")
    context_module = pytest.importorskip("harbor.models.agent.context")
    snapshot = sdk_metrics()
    if not complete:
        snapshot["token_usages"] = []
        snapshot["costs"] = []
    runtime.save_artifacts(
        SimpleNamespace(state=SimpleNamespace(events=[])), llm(snapshot),
        logs_dir=tmp_path, trajectory_path=tmp_path / "trajectory.json",
        model="synthetic-model", pool=[],
        exception_type=None,
    )
    context = context_module.AgentContext()
    adapter.CustomOpenHandsSDK.populate_context_post_run(SimpleNamespace(
        logs_dir=tmp_path, logger=SimpleNamespace(debug=lambda *args: None),
        _TRAJECTORY_FILENAME=adapter.CustomOpenHandsSDK._TRAJECTORY_FILENAME,
    ), context)
    assert context.n_input_tokens == (828 if complete else None)
    assert context.n_output_tokens == (108 if complete else None)
    assert context.n_cache_tokens == (16 if complete else None)
    assert context.cost_usd == (1.0 if complete else None)
