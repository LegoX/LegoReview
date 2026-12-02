"""The pinned Harbor route must log into the native trial, not the proxy cwd."""

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.runners import mixed
from benchmark_eval.martian_bench.scripts.verify_trial_weights import trial_models

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def logger():
    pytest.importorskip("litellm", reason="Run in the native Harbor/proxy environment")
    spec = importlib.util.spec_from_file_location(
        "release_trajectory_logger",
        ROOT / "harbor/scripts/serve_llm/trajectory_logger.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TrajectoryLogger()


@pytest.mark.parametrize("source", ["header", "nested_header", "metadata"])
def test_harbor_portable_route_writes_exact_native_trial(
    tmp_path, monkeypatch, logger, source,
):
    routing = pytest.importorskip("harbor.agents.custom.trajectory_routing")
    jobs = tmp_path / "jobs"
    trial = jobs / "onboarding-smoke-bm100-s1" / "BCR-0007__txcVNkc"
    agent = trial / "agent"
    agent.mkdir(parents=True)
    proxy_cwd = tmp_path / "proxy"
    proxy_cwd.mkdir()
    monkeypatch.chdir(proxy_cwd)
    monkeypatch.setenv("LITELLM_TRAJECTORY_JOBS_ROOT", str(jobs))
    route = routing.trajectory_output_route(agent, "litellm-trajectory.jsonl")
    assert route == f"{trial.parent.name}/{trial.name}"
    headers = {"x-trajectory-output-path": route}
    kwargs = {
        "model": "deepseek-v4-flash-0731",
        "messages": [{"role": "user", "content": "Synthetic routing regression"}],
    }
    if source == "header":
        kwargs["proxy_server_request"] = {"headers": headers}
    elif source == "nested_header":
        kwargs["litellm_params"] = {"proxy_server_request": {"headers": headers}}
    else:
        kwargs["metadata"] = {"trajectory_output_path": route}
    response = {"choices": [{"index": 0, "finish_reason": "stop", "message": {
        "role": "assistant", "content": "Synthetic callback record",
    }}]}
    start = datetime.now()
    record = logger._build_record(kwargs, response, start, start + timedelta(seconds=1))
    logger._write_record(record)
    path = agent / "litellm-trajectory.jsonl"
    assert json.loads(path.read_text())["trajectory_output_path"] == str(path)
    assert trial_models(trial) == {"deepseek-v4-flash-0731"}
    assert list(proxy_cwd.iterdir()) == []


def test_absolute_teacher_path_ignores_jobs_root(tmp_path, monkeypatch, logger):
    path = tmp_path / "teacher-trial/agent/litellm-trajectory.jsonl"
    monkeypatch.setenv("LITELLM_TRAJECTORY_JOBS_ROOT", "/unrelated/root")
    assert logger._extract_trajectory_output_path({
        "metadata": {"trajectory_output_path": str(path)}
    }) == str(path)
    logger._write_record({"trajectory_output_path": str(path)})
    assert path.is_file()


@pytest.mark.parametrize("route", ["job", "../trial", "job/..", "job//trial",
                                   "job/trial/agent", "job\\x/trial"])
def test_ambiguous_relative_routes_fail_closed(tmp_path, monkeypatch, logger, route):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITELLM_TRAJECTORY_JOBS_ROOT", str(tmp_path / "jobs"))
    with pytest.raises(ValueError, match="absolute filename or job/trial"):
        logger._write_record({"trajectory_output_path": route})
    assert list(tmp_path.iterdir()) == []


def test_portable_route_needs_explicit_absolute_root(tmp_path, monkeypatch, logger):
    monkeypatch.chdir(tmp_path)
    for configured in (None, "jobs"):
        if configured is None:
            monkeypatch.delenv("LITELLM_TRAJECTORY_JOBS_ROOT", raising=False)
        else:
            monkeypatch.setenv("LITELLM_TRAJECTORY_JOBS_ROOT", configured)
        with pytest.raises(ValueError, match="requires absolute"):
            logger._write_record({"trajectory_output_path": "job/trial"})
    assert list(tmp_path.iterdir()) == []


def test_portable_route_rejects_missing_trial_and_symlink_escape(
    tmp_path, monkeypatch, logger,
):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setenv("LITELLM_TRAJECTORY_JOBS_ROOT", str(jobs))
    with pytest.raises(ValueError, match="no existing trial"):
        logger._resolve_trajectory_output_path("job/trial")
    outside = tmp_path / "elsewhere"
    (outside / "trial/agent").mkdir(parents=True)
    (jobs / "job").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        logger._resolve_trajectory_output_path("job/trial")


@pytest.mark.asyncio
async def test_invalid_route_rejected_before_upstream_call(monkeypatch, logger):
    monkeypatch.delenv("LITELLM_TRAJECTORY_JOBS_ROOT", raising=False)
    with pytest.raises(ValueError, match="requires absolute"):
        await logger.async_pre_call_hook(None, None, {
            "proxy_server_request": {"headers": {
                "x-trajectory-output-path": "job/trial",
            }},
        }, "completion")


def test_mixed_proxy_binds_requested_jobs_root_not_ambient_value(tmp_path, monkeypatch):
    class Process:
        def poll(self):
            return None

    recorded = {}

    def popen(*args, **kwargs):
        recorded.update(kwargs["env"])
        return Process()

    monkeypatch.setenv("LITELLM_TRAJECTORY_JOBS_ROOT", "/another/run")
    monkeypatch.setattr(mixed.subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(mixed.subprocess, "Popen", popen)
    monkeypatch.setattr(mixed, "endpoint_json", lambda *a: {})
    mixed.start_proxy(4003, [{"upstream_base_url": "http://localhost:8000/v1"}],
                      "synthetic-test", tmp_path, external=True,
                      trajectory_jobs_root=tmp_path / "jobs")
    assert recorded["LITELLM_TRAJECTORY_JOBS_ROOT"] == str(tmp_path / "jobs")
