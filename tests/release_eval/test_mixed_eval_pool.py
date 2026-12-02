from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from benchmark_eval.martian_bench.config import ConfigError, load_config, require_valid
from benchmark_eval.martian_bench.runners.mixed_pool import Pool


def rows(n=80):
    return [
        {
            "logical_job_suffix": f"-s{(i % 3) + 1}",
            "instance_id": f"t{i}",
            "queue_position": i + 1,
        }
        for i in range(n)
    ]


def finish(pool, tmp_path, job, task):
    p = tmp_path / f"{job}_{task}.json"
    p.write_text(json.dumps({"task_name": task, "finished_at": "2026-09-21T00:00:00Z"}))
    pool.finish(job, task, p)


def test_priority_identity_and_exact_global_32(tmp_path):
    data = rows()
    pool = Pool(tmp_path / "pool.sqlite3")
    pool.create(data, "model", 32)
    assert pool.claim("model-s2", "t1") is False
    granted = []
    for row in data[:32]:
        granted.append(
            pool.claim("model" + row["logical_job_suffix"], row["instance_id"])
        )
    assert all(granted)
    assert pool.snapshot()["counts"]["running"] == 32
    assert pool.claim("model-s3", "t32") is False
    with pytest.raises(ValueError, match="Duplicate"):
        pool.claim("model-s1", "t0")
    finish(pool, tmp_path, "model-s1", "t0")
    assert pool.claim("model-s3", "t32")
    assert pool.snapshot()["counts"]["running"] == 32
    with pytest.raises(FileExistsError):
        pool.create(data, "model", 32)


def test_concurrent_claim_of_same_identity_never_duplicates(tmp_path):
    pool = Pool(tmp_path / "pool.sqlite3")
    pool.create(rows(1), "model", 32)

    def claim():
        try:
            return pool.claim("model-s1", "t0")
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(lambda _: claim(), range(32)))
    assert sum(r is not False for r in results) == 1
    assert pool.snapshot()["counts"] == {"running": 1}


def test_full_pool_drains_without_duplicate_execution(tmp_path):
    data = rows(375)
    pool = Pool(tmp_path / "pool.sqlite3")
    pool.create(data, "model", 32)
    completed = set()
    for offset in range(0, len(data), 32):
        wave = data[offset : offset + 32]
        for r in wave:
            job = "model" + r["logical_job_suffix"]
            assert pool.claim(job, r["instance_id"])
        assert pool.snapshot()["counts"]["running"] <= 32
        for r in reversed(wave):
            job, task = "model" + r["logical_job_suffix"], r["instance_id"]
            assert (job, task) not in completed
            finish(pool, tmp_path, job, task)
            completed.add((job, task))
    assert len(completed) == 375
    assert pool.snapshot()["counts"] == {"done": 375}


def test_stop_never_reissues_running_or_failed_work(tmp_path):
    pool = Pool(tmp_path / "pool.sqlite3")
    pool.create(rows(3), "model", 32)
    pool.claim("model-s1", "t0")
    pool.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        pool.claim("model-s2", "t1")
    assert pool.snapshot()["counts"] == {"running": 1, "pending": 2}






def test_benchmark_default_and_reject_invalid_selection():
    from benchmark_eval.martian_bench.runners.mixed import parser, selected_benchmarks
    from benchmark_eval.martian_bench.runners.mixed_pool import select_benchmarks

    assert selected_benchmarks(parser().parse_args([])) == ["bm100"]
    assert selected_benchmarks(parser().parse_args([
        "--api-base-url-env", "API_URL",
    ])) == ["bm100"]
    for invalid in ([], ["unknown"], ["bm100", "bm100"]):
        with pytest.raises(ValueError, match="Select"):
            select_benchmarks([], invalid)
    with pytest.raises(ValueError, match="incomplete"):
        select_benchmarks([], ["bm100"])


def test_four_slots_never_admits_a_fifth_instance(tmp_path):
    pool = Pool(tmp_path / "pool.sqlite3")
    data = rows(5)
    pool.create(data, "api", 4)
    for row in data[:4]:
        assert pool.claim("api" + row["logical_job_suffix"], row["instance_id"])
    assert not pool.claim("api-s2", "t4")
    finish(pool, tmp_path, "api-s1", "t0")
    assert pool.claim("api-s2", "t4")
    assert pool.snapshot()["counts"]["running"] == 4


def test_single_upstream_contract_rejects_32():
    config = load_config(
        "benchmark_eval/martian_bench/config/openhands_review_context.yaml"
    )
    config["run"]["shared_pool"] = {
        "mode": "mixed-slow-first",
        "routing": "single-upstream",
        "public_endpoint": "http://proxy:4043/v1",
        "per_upstream_concurrency": 16,
        "upstreams": [{"upstream_base_url": "http://server:8000/v1", "capacity": 16}],
    }
    require_valid(config, check_paths=False)
    config["run"]["concurrency"] = 32
    with pytest.raises(ConfigError, match="shared_pool"):
        require_valid(config, check_paths=False)


def test_native_config_keeps_real_standard_command_semantics(tmp_path):
    pytest.importorskip("harbor.cli", reason="Requires the pinned Harbor environment")
    from benchmark_eval.martian_bench.runners.mixed import native_config
    from benchmark_eval.martian_bench.runners.openhands import build_openhands_args
    from benchmark_eval.martian_bench.runners.run import _apply_overrides, _parser

    config = load_config(
        "benchmark_eval/martian_bench/config/openhands_review_context.yaml"
    )
    _apply_overrides(
        config,
        _parser().parse_args(
            ["--no-retry-budget-failures", "--harbor-arg=--no-delete"]
        ),
    )
    command = build_openhands_args(config, jobs_dir=tmp_path, harbor_bin="harbor")
    c = native_config(command)
    assert c.n_concurrent_trials == 16
    assert c.agent_timeout_multiplier == 4.5
    assert c.agents[0].kwargs["max_iterations"] == 500
    assert c.retry.max_retries == 2
    assert {
        "AgentTimeoutError",
        "NonZeroAgentExitCodeError",
    } <= c.retry.exclude_exceptions
    assert c.environment.delete is False
    with pytest.raises(SystemExit):
        native_config(command + ["--unknown-new-flag"])


def test_native_job_manifest_keeps_rollout_completion_check(tmp_path):
    from benchmark_eval.martian_bench.runners.mixed import install_job_manifest
    from benchmark_eval.martian_bench.scripts.verify_openhands_job import (
        verify_openhands_job,
    )

    job = tmp_path / "model-s1"
    agent = job / "trial" / "agent"
    agent.mkdir(parents=True)
    (agent / "openhands_sdk.txt").write_text("Agent completed on rollout image\n")
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    source = manifests / "model-s1.run.json"
    source.write_text(json.dumps({
        "job_name": "model-s1",
        "model": "openai/model",
        "runtime_image": "jierun/c-oh-sdk-1.33.0:v0.1",
        "required_output": None,
        "include_default_tools": ["FinishTool", "ThinkTool"],
    }))
    assert not verify_openhands_job(job)["ok"]
    install_job_manifest(job, "openai/model")
    assert (job / "run_manifest.json").read_bytes() == source.read_bytes()
    assert verify_openhands_job(job)["ok"]
    install_job_manifest(job, "openai/model")


def test_native_job_manifest_rejects_wrong_identity_and_overwrite(tmp_path):
    from benchmark_eval.martian_bench.runners.mixed import install_job_manifest

    job = tmp_path / "model-s1"
    job.mkdir()
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    source = manifests / "model-s1.run.json"
    source.write_text(json.dumps({"job_name": "wrong", "model": "openai/model"}))
    with pytest.raises(ValueError, match="identity"):
        install_job_manifest(job, "openai/model")
    assert not (job / "run_manifest.json").exists()
    source.write_text(json.dumps({"job_name": "model-s1", "model": "openai/model"}))
    with pytest.raises(ValueError, match="identity"):
        install_job_manifest(job, "openai/other")
    (job / "run_manifest.json").write_text("original evidence")
    with pytest.raises(ValueError, match="different"):
        install_job_manifest(job, "openai/model")
    assert (job / "run_manifest.json").read_text() == "original evidence"
