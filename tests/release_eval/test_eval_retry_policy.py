from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from benchmark_eval.martian_bench.config import ConfigError, load_config
from benchmark_eval.martian_bench.runners.common import (
    BUDGET_TERMINAL_RETRY_EXCLUSIONS,
    build_common_args,
)
from benchmark_eval.martian_bench.runners.run import _apply_overrides, _parser


def config_with_policy():
    config = load_config(
        "benchmark_eval/martian_bench/config/openhands_review_context.yaml"
    )
    args = _parser().parse_args(["--no-retry-budget-failures"])
    _apply_overrides(config, args)
    return config


def test_command_keeps_original_budgets_and_all_default_exclusions(tmp_path):
    config = config_with_policy()
    cmd = build_common_args(config, jobs_dir=tmp_path, harbor_bin="harbor")
    exclusions = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--retry-exclude"]
    assert set(exclusions) == set(BUDGET_TERMINAL_RETRY_EXCLUSIONS)
    assert cmd[cmd.index("--max-retries") + 1] == "2"
    assert cmd[cmd.index("--n-concurrent") + 1] == "16"
    assert cmd[cmd.index("--agent-timeout-multiplier") + 1] == "4.5"
    assert config["run"]["max_iterations"] == 500
    assert config["deployment"]["vllm"]["max_model_len"] == 524288


@pytest.mark.parametrize("option", [
    "--retry-exclude=AgentTimeoutError", "--retry-include", "--max-retries=9",
])
def test_extra_args_cannot_disable_policy(option):
    config = config_with_policy()
    args = _parser().parse_args([
        "--no-retry-budget-failures", "--harbor-arg=" + option,
    ])
    with pytest.raises(ConfigError, match="retry policy"):
        _apply_overrides(config, args)


@pytest.mark.parametrize("error,attempts", [
    ("AgentTimeoutError", 1),
    ("NonZeroAgentExitCodeError", 1),
    ("VerifierTimeoutError", 1),
    ("EnvironmentStartTimeoutError", 3),
])
def test_real_harbor_queue_preserves_terminal_attempt(
    tmp_path, monkeypatch, error, attempts,
):
    queue_module = pytest.importorskip("harbor.trial.queue")
    trial_module = pytest.importorskip("harbor.trial.trial")
    retry_module = pytest.importorskip("harbor.models.job.config")
    calls = []
    trial_dir = tmp_path / "trial"

    class FakeTrial:
        @classmethod
        async def create(cls, config):
            trial_dir.mkdir(exist_ok=True)
            (trial_dir / "failure.txt").write_text(error)
            return cls()

        def add_hook(self, *args):
            pass

        async def run(self):
            calls.append(error)
            return SimpleNamespace(exception_info=SimpleNamespace(exception_type=error))

    FakeTrial.trial_dir = trial_dir
    monkeypatch.setattr(trial_module, "Trial", FakeTrial)
    retry = retry_module.RetryConfig(
        max_retries=2,
        exclude_exceptions=set(BUDGET_TERMINAL_RETRY_EXCLUSIONS),
        min_wait_sec=0,
        max_wait_sec=0,
    )
    queue = queue_module.TrialQueue(n_concurrent=1, retry_config=retry)
    result = asyncio.run(queue.submit(SimpleNamespace(trial_name="trial")))
    assert result.exception_info.exception_type == error
    assert len(calls) == attempts
    assert (trial_dir / "failure.txt").read_text() == error
