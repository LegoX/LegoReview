"""Publication pools preserve all repeat/task identities and immutable inputs."""

import json
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.runners.mixed_pool import load_pool
from benchmark_eval.prepare import make_pool


def tasks(root: Path, count: int = 75) -> Path:
    directory = root / "tasks_review_lego_review"
    for i in range(count):
        task = directory / f"BCR-{i:04d}"
        (task / "environment").mkdir(parents=True)
        (task / "task.toml").write_text('[metadata]\nname = "synthetic"\n')
        (task / "instruction.md").write_text("Review this synthetic change.\n")
        (task / "environment/Dockerfile").write_text("FROM scratch\n")
    return directory


def test_standalone_pool_has_three_complete_independent_repeats(tmp_path):
    directory = tasks(tmp_path)
    pool = tmp_path / "pool"
    make_pool(directory, pool)
    rows, _ = load_pool(pool)
    assert len(rows) == 225
    for repeat in (1, 2, 3):
        selected = [r for r in rows if r["logical_job_suffix"] == f"-bm100-s{repeat}"]
        expected = {p.name for p in directory.iterdir()}
        assert {r["instance_id"] for r in selected} == expected
    assert len({(r["logical_job_suffix"], r["instance_id"]) for r in rows}) == 225
    assert all(not r["predecessor_jobs"] and r["eligible_from_start"] for r in rows)


def test_pool_rejects_modified_input(tmp_path):
    directory = tasks(tmp_path)
    pool = tmp_path / "pool"
    make_pool(directory, pool)
    instruction = directory / "BCR-0000/instruction.md"
    instruction.write_text("Changed after binding\n")
    with pytest.raises(ValueError, match="Task changed"):
        load_pool(pool)


def test_pool_requires_complete_benchmark_and_new_directory(tmp_path):
    directory = tasks(tmp_path, 74)
    with pytest.raises(ValueError, match="75 tasks"):
        make_pool(directory, tmp_path / "pool")
    tasks(tmp_path / "full")
    pool = tmp_path / "pool"
    make_pool(tmp_path / "full/tasks_review_lego_review", pool)
    before = (pool / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        make_pool(tmp_path / "full/tasks_review_lego_review", pool)
    assert (pool / "manifest.json").read_bytes() == before


def test_unrecognized_scope_fails_closed(tmp_path):
    pool = tmp_path / "pool"
    make_pool(tasks(tmp_path), pool)
    path = pool / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["benchmarks"] = ["unknown"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="scope"):
        load_pool(pool)


def test_local_new_alias_keeps_reasoning_history(tmp_path, monkeypatch):
    from benchmark_eval.martian_bench.runners import mixed, template_contract
    from benchmark_eval.martian_bench.runners.openhands import build_openhands_args

    monkeypatch.setattr(template_contract, "load_template_manifest", lambda *a: {})
    args = mixed.parser().parse_args([
        "--model", "lego-review-model", "--checkpoint", "/models/checkpoint",
        "--template-manifest", str(tmp_path / "template.json"),
    ])
    config = mixed.evaluation_config(args, "job", tmp_path,
                                     {"base_url": "http://127.0.0.1:4002/v1"})
    assert config["agent"]["send_reasoning_content_models"] == ["lego-review-model"]
    command = build_openhands_args(config, jobs_dir=tmp_path / "jobs")
    assert 'SEND_REASONING_CONTENT_MODELS=["lego-review-model"]' in command
    assert config["deployment"]["vllm"]["tensor_parallel_size"] == 2
    assert config["deployment"]["vllm"]["data_parallel_size"] == 2
