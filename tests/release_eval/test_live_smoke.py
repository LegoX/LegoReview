"""Bounded onboarding cannot silently change full evaluation or drop failures."""

import json
from argparse import Namespace

import pytest

from benchmark_eval.martian_bench.config import require_valid
from benchmark_eval.martian_bench.runners import mixed
from benchmark_eval.martian_bench.runners.mixed_pool import (
    SMOKE_REASON,
    SMOKE_SCHEMA,
    SMOKE_SCOPE,
    Pool,
    digest,
    load_pool,
    smoke_population,
)
from benchmark_eval.martian_bench.scripts import score_parallel as sp
from benchmark_eval.prepare import write_json


@pytest.fixture
def smoke_pool(tmp_path):
    tasks = tmp_path / "tasks_review_smoke"
    ids = ["BCR-0007", "BCR-5327"]
    rows = []
    for key in ids:
        task = tasks / key
        task.mkdir(parents=True)
        (task / "task.toml").write_text('[metadata]\nname = "synthetic"\n')
        rows.append({
            "logical_job_suffix": "-bm100-s1", "instance_id": key,
            "queue_position": len(rows) + 1, "task_path": str(task),
            "task_files_sha256": {"task.toml": digest(task / "task.toml")},
            "predecessor_jobs": [], "eligible_from_start": True,
        })
    golden = tmp_path / "golden.json"
    write_json(golden, {key: {"instance_id": key, "golden_comments": ["defect"]
                            if key == ids[0] else []} for key in ids})
    build = tasks / "build_manifest.json"
    write_json(build, [{"instance_id": key} for key in ids])
    directory = tmp_path / "pool"
    directory.mkdir()
    pool = directory / "pool.jsonl"
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(directory / "manifest.json", {
        "schema_version": SMOKE_SCHEMA, "scope": SMOKE_SCOPE,
        "benchmarks": ["bm100"], "instance_ids": ids, "repeat_ids": [1],
        "tasks": 2, "repeats": 1, "identities": 2, "concurrency": 1,
        "source_population_size": 75, "sha256": {"pool.jsonl": digest(pool)},
        "golden_path": str(golden), "golden_sha256": digest(golden),
        "build_manifest_path": str(build), "build_manifest_sha256": digest(build),
    })
    return directory


def arguments(directory, *extra):
    args = mixed.parser().parse_args([
        "--api-base-url-env", "REVIEW_BASE_URL", "--model", "deepseek-v4-flash-0731",
        "--pool", str(directory), *extra,
    ])
    args.benchmarks = mixed.selected_benchmarks(args)
    return args


def test_smoke_requires_explicit_opt_in_and_one_slot(smoke_pool, tmp_path):
    with pytest.raises(ValueError, match="explicit --smoke"):
        mixed.run_population(arguments(smoke_pool))
    args = arguments(smoke_pool, "--smoke")
    rows, _ = mixed.run_population(args)
    assert args.concurrency == 1
    assert len(rows) == 2
    assert args.smoke_population["scope"] == SMOKE_SCOPE
    pool = Pool(tmp_path / "state.sqlite3")
    with pytest.raises(ValueError, match="global instance slots"):
        pool.create(rows, "smoke", 1)
    pool.create(rows, "smoke", 1, smoke=True)
    assert pool.claim("smoke-bm100-s1", "BCR-0007")
    assert not pool.claim("smoke-bm100-s1", "BCR-5327")


@pytest.mark.parametrize("options", [
    ["--concurrency", "4"], ["--api-reasoning-text", "optional"],
    ["--benchmarks", "martian"], ["--resume-plan", "prior.json"],
])
def test_smoke_cannot_change_protocol_or_expand_population(smoke_pool, options):
    with pytest.raises(ValueError, match="Smoke requires"):
        mixed.run_population(arguments(smoke_pool, "--smoke", *options))


def test_full_run_cannot_request_single_slot(smoke_pool):
    with pytest.raises(ValueError, match="One-slot"):
        mixed.run_population(arguments(smoke_pool, "--concurrency", "1"))


@pytest.mark.parametrize("change", ["missing", "duplicate", "new_file", "golden"])
def test_smoke_rejects_tampered_population(smoke_pool, change):
    manifest_path = smoke_pool / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows_path = smoke_pool / "pool.jsonl"
    rows = rows_path.read_text().splitlines()
    if change in ("missing", "duplicate"):
        rows_path.write_text("\n".join(rows[:1] if change == "missing" else rows * 2))
        manifest["sha256"]["pool.jsonl"] = digest(rows_path)
        write_json(manifest_path, manifest)
    elif change == "new_file":
        (smoke_pool.parent / "tasks_review_smoke/BCR-0007/new.txt").write_text(
            "unbound"
        )
    else:
        (smoke_pool.parent / "golden.json").write_text("{}")
    with pytest.raises(ValueError):
        load_pool(smoke_pool, allow_smoke=True)


def test_smoke_keeps_standard_model_settings(smoke_pool):
    args = arguments(smoke_pool, "--smoke")
    mixed.run_population(args)
    regular = arguments(smoke_pool)
    endpoint = {"base_url": "http://127.0.0.1:4002/v1"}
    tasks = smoke_pool.parent / "tasks_review_smoke"
    config = mixed.evaluation_config(args, "smoke-bm100-s1", tasks, endpoint)
    full = mixed.evaluation_config(regular, "full-bm100-s1", tasks, endpoint)
    for field in ("temperature", "reasoning_effort", "max_output_tokens",
                  "max_iterations", "agent_timeout_multiplier"):
        assert config["run"][field] == full["run"][field]
    assert config["run"]["nonstandard_reason"] == SMOKE_REASON
    assert config["agent"] == full["agent"]
    assert config["backend"] == full["backend"]
    assert config["run"]["max_iterations"] == 500
    assert config["run"]["max_output_tokens"] == 32768
    assert config["run"]["reasoning_effort"] == "max"
    config["run"].update(concurrency=1, shared_pool={
        "mode": "mixed-slow-first", "routing": "single-upstream",
        "public_endpoint": endpoint["base_url"], "per_upstream_concurrency": 1,
        "upstreams": [{"capacity": 1, "upstream_base_url": "https://provider/v1"}],
        "smoke_population": args.smoke_population,
    })
    require_valid(config, check_paths=True)
    del config["run"]["shared_pool"]["smoke_population"]
    with pytest.raises(ValueError, match="shared_pool"):
        require_valid(config, check_paths=True)


@pytest.fixture
def completed_smoke(smoke_pool, monkeypatch):
    population = smoke_population(smoke_pool)
    jobs = smoke_pool.parent / "jobs"
    monkeypatch.setattr(sp, "JOBS", jobs)
    job = "test-smoke-bm100-s1"
    (jobs / "manifests").mkdir(parents=True)
    write_json(jobs / "manifests" / f"{job}.run.json", {
        "job_name": job, "nonstandard_reason": SMOKE_REASON,
        "task_dir": str(smoke_pool.parent / "tasks_review_smoke"),
        "shared_pool": {"smoke_population": population,
                        "pool_manifest_sha256": population["pool_manifest_sha256"]},
    })
    executions = []
    for key in population["instance_ids"]:
        trial = jobs / job / f"{key}__abc"
        trial.mkdir(parents=True)
        write_json(trial / "result.json", {"task_name": key, "finished_at": "now"})
        executions.append({"job": job, "task": key, "state": "done",
                           "result_sha256": digest(trial / "result.json")})
    work = jobs / ".mixed/test-smoke"
    work.mkdir(parents=True)
    write_json(work / "status.json", {
        "status": "complete", "smoke_population": population,
    })
    write_json(work / "execution_receipt.json", {
        "counts": {"done": 2}, "capacity": 1, "executions": executions,
    })
    return Namespace(smoke_pool=smoke_pool, benchmark="bm100", shards=1,
                     allow_partial=False, subset=False, watch_completed=False,
                     golden=None, job=job)


def test_smoke_scoring_requires_all_original_terminal_results(completed_smoke):
    args = completed_smoke
    assert sp.smoke_contract(args)["instance_ids"] == ["BCR-0007", "BCR-5327"]
    path = sp.JOBS / args.job / "BCR-5327__abc/result.json"
    path.unlink()
    with pytest.raises(SystemExit, match="one result per task"):
        sp.smoke_contract(args)


def test_smoke_scoring_rejects_changed_terminal_result(completed_smoke):
    path = sp.JOBS / completed_smoke.job / "BCR-5327__abc/result.json"
    result = json.loads(path.read_text())
    result["exception_info"] = {"exception_type": "Changed"}
    write_json(path, result)
    with pytest.raises(SystemExit, match="changed after inference"):
        sp.smoke_contract(completed_smoke)


def test_smoke_scoring_disallows_partial_escape(completed_smoke):
    completed_smoke.allow_partial = True
    with pytest.raises(SystemExit, match="no partial"):
        sp.smoke_contract(completed_smoke)


def test_no_judge_pairs_is_not_live_acceptance(completed_smoke, monkeypatch):
    args = completed_smoke
    scores = sp.JOBS.parent / "scores"
    scores.mkdir()
    monkeypatch.setattr(sp, "SCORES", scores)
    merged, noguard = scores / "merged.json", scores / "noguard.json"
    write_json(merged, {"judge": {"model": "synthetic-test"}})
    write_json(noguard, {})
    write_json(scores / "merged_pairs.json", {"evaluations": {}})
    (scores / f"{args.job}_openhands.jsonl").write_text("")
    metrics = {"per_trial": [{"valid_output": True}, {"valid_output": True}]}
    with pytest.raises(SystemExit, match="zero judge pairs"):
        sp.write_smoke_receipt(args.job, sp.smoke_contract(args), metrics,
                               scores / "metrics.json", merged, noguard)
    receipt = json.loads((scores / f"{args.job}_smoke_receipt.json").read_text())
    assert receipt["scope"] == SMOKE_SCOPE
    assert receipt["acceptance_passed"] is False
