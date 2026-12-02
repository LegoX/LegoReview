#!/usr/bin/env python3
"""Offline integration smoke using one synthetic PR and an explicitly stubbed score."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts/pipeline")]

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.pipeline.bind_defect_snapshots import bind
from scripts.pipeline.fetch_instance_patches import SCHEMA
from scripts.pipeline.oh_max_convert import (
    build_messages_from_logger_record,
    check_roles,
)
from scripts.pipeline.prepare_rollout_reference_inputs import prepare
from scripts.pipeline.render_pr_conversation import Context, render
from scripts.pipeline.trajectory_judgements import (
    digest,
    selection_path,
    write_selection,
)
from scripts.pipeline.verify_classifier_output import _facts, check, project


def run(*args: str | Path, cwd: Path = ROOT) -> str:
    result = subprocess.run(
        [str(x) for x in args], cwd=cwd, text=True, capture_output=True
    )
    if result.returncode:
        raise RuntimeError(f"{args[0:2]} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def cli(script: str, *args: str | Path) -> str:
    return run(sys.executable, ROOT / script, *args)


def rows(path: Path, values: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in values))


def smoke(work: Path) -> dict:
    repo = work / "synthetic-repo"
    repo.mkdir()
    run("git", "init", "-q", cwd=repo)
    run("git", "config", "user.name", "Synthetic fixture", cwd=repo)
    run("git", "config", "user.email", "fixture@example.invalid", cwd=repo)
    file = repo / "value.py"
    file.write_text("def first(items):\n    return None\n")
    run("git", "add", "value.py", cwd=repo)
    run("git", "commit", "-qm", "synthetic base", cwd=repo)
    base = run("git", "rev-parse", "HEAD", cwd=repo)
    file.write_text("def first(items):\n    return items[0]\n")
    patch = run("git", "diff", cwd=repo) + "\n"
    run("git", "commit", "-qam", "synthetic proposed change", cwd=repo)
    head = run("git", "rev-parse", "HEAD", cwd=repo)
    pr = {
        "repo": "synthetic/review-smoke",
        "number": 1,
        "url": "https://example.invalid/pull/1",
        "title": "Read the first item",
        "body": "Synthetic integration fixture.",
        "author": "author",
        "state": "MERGED",
        "merged": True,
        "created_at": "2026-01-01T00:00:00Z",
        "merged_at": "2026-01-02T00:00:00Z",
        "base_commit": base,
        "head_commit": head,
        "commits": [],
        "reviews": [
            {
                "id": i,
                "author": f"reviewer-{i}",
                "author_type": "User",
                "state": "CHANGES_REQUESTED",
                "body": "Empty inputs now raise an IndexError.",
                "submitted_at": f"2026-01-01T0{i}:00:00Z",
                "commit_id": head,
                "comments": [],
            }
            for i in (1, 2)
        ],
        "review_threads": [],
        "issue_comments": [],
        "timeline_events": [],
        "languages": ["Python"],
        "labels": [],
    }
    pool = work / "pool.jsonl"
    rows(pool, [pr])
    run(
        sys.executable,
        "-m",
        "lego_review.pr_filter.cli",
        "run",
        "--input",
        pool,
        "--output",
        work / "filter",
        "--policy-version",
        "pr_episode_instance_filter.complete-evidence-quorum",
    )
    cli(
        "scripts/pipeline/prepare_pool.py",
        "--filter-dir",
        work / "filter",
        "--output-dir",
        work / "bound-pool",
    )
    handoff = json.loads((work / "bound-pool/handoff.json").read_text())
    assert handoff["canonical_pr_episode_input"]["rows"] == 1
    ctx = Context(
        snapshots={
            head: {
                "merge_base_sha": base,
                "files": [
                    {
                        "filename": "value.py",
                        "status": "modified",
                        "patch": patch[patch.index("@@") :],
                        "additions": 1,
                        "deletions": 1,
                    }
                ],
            }
        },
        comments_collected=True,
    )
    document, diffs, facts = render(pr, ctx)
    f = _facts(document)
    result = {
        "pr": "synthetic/review-smoke#1",
        "messages": {m: "defect" for m in f["messages"]},
        "defects": [
            {
                "from": list(f["messages"]),
                "claim": "Empty input raises IndexError.",
                "category": "correctness",
                "priority": "P1",
                "introduced_in": "S1",
                "behavior": "changes_requested",
                "event": next(iter(f["messages"])),
            }
        ],
    }
    problems = check(result, document, diffs)
    assert not problems, problems
    verified = {"defects": project(result, document)}
    bound = bind(pr, verified, facts["snapshots"])
    slug = "synthetic__review-smoke__1"
    bound["slug"] = slug
    assert bound["severity"] == "major", bound
    assert bound["review_snapshot"] == head, bound
    rows(work / "teacher-eligible.jsonl", [bound])
    store = work / "patches.sqlite3"
    with sqlite3.connect(store) as db:
        db.executescript(SCHEMA)
        db.execute(
            "INSERT INTO patches (key,repo,base_sha,review_sha,"
            "merge_base_sha,status,patch) VALUES (?,?,?,?,?,?,?)",
            (f"{pr['repo']}@{base}..{head}", pr["repo"], base, head, base, "ok", patch),
        )
    cli(
        "scripts/pipeline/build_instance_set.py",
        "--routes",
        "defect",
        "--teacher-eligible",
        work / "teacher-eligible.jsonl",
        "--context-index",
        work / "bound-pool/context.jsonl",
        "--commits-index",
        work / "bound-pool/commits.jsonl",
        "--patch-store",
        store,
        "--require-patch",
        "--output-dir",
        work / "instances",
    )
    instances = list(
        map(json.loads, (work / "instances/defect.jsonl").read_text().splitlines())
    )
    assert len(instances) == 1
    parquet = work / "instances.parquet"
    pq.write_table(pa.Table.from_pylist(instances), parquet)
    task_args = (
        "--input-parquet",
        parquet,
        "--output-root",
        work / "tasks",
        "--shards",
        "1",
        "--workers",
        "1",
    )
    cli("scripts/pipeline/prepare_rollout_hf_tasks.py", *task_args)
    cli("scripts/pipeline/prepare_rollout_hf_tasks.py", *task_args)
    prepare([parquet], [work / "tasks/shard1.jsonl"], work / "references",
            "synthetic/tasks", "a" * 40)
    task_index = json.loads((work / "tasks/shard1.jsonl").read_text())
    task = Path(task_index["task_dir"])
    assert (
        json.loads((work / "tasks/manifest.json").read_text())["parts"][0]["n_skip"]
        == 1
    )
    for path in [task / "instruction.md", *list((task / "environment").iterdir())]:
        assert "Empty input raises IndexError." not in path.read_text()
    cli(
        "scripts/pipeline/prepare_rollout_staging.py",
        "--tasks-root",
        work / "tasks",
        "--shard",
        "1",
        "--staging",
        work / "staging",
    )
    run("git", "checkout", "-q", base, cwd=repo)
    run("git", "apply", task / "environment/pr.diff", cwd=repo)
    assert file.read_text() == "def first(items):\n    return items[0]\n"
    messages, error = build_messages_from_logger_record(
        {
            "request_body": {
                "messages": [{"role": "user", "content": "Review the change."}]
            },
            "response_body": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Synthetic report written.",
                        }
                    }
                ]
            },
        }
    )
    assert error is None and check_roles(messages)
    review = {
        "findings": [
            {
                "title": "[P1] Handle empty input",
                "body": "Empty input raises IndexError.",
                "priority": "P1",
                "confidence_score": 1.0,
                "code_location": {
                    "absolute_file_path": "/workspace/value.py",
                    "line_range": {"start": 2, "end": 2},
                },
            }
        ],
        "overall_correctness": "patch is incorrect",
        "overall_explanation": "Synthetic fixture.",
        "overall_confidence_score": 1.0,
    }
    trial_name = task_index["task_name"] + "__synthetic"
    trial = work / "jobs" / "synthetic-job" / trial_name
    (trial / "verifier").mkdir(parents=True)
    (trial / "agent").mkdir()
    (trial / "verifier/review.json").write_text(json.dumps(review))
    (trial / "config.json").write_text(
        json.dumps(
            {
                "task": {"path": str(task), "name": task_index["task_name"]},
                "agent": {
                    "import_path": (
                        "harbor.agents.custom.openhands_sdk:CustomOpenHandsSDK"
                    ),
                    "model_name": "synthetic-no-model",
                },
            }
        )
    )
    (trial / "result.json").write_text(
        json.dumps(
            {
                "task_name": task_index["task_name"],
                "finished_at": "2026-01-02T00:00:00Z",
            }
        )
    )
    rows(
        trial / "agent/litellm-trajectory.jsonl",
        [
            {
                "success": True,
                "request_body": {"messages": messages[:-1], "tools": []},
                "response_body": {"choices": [{"message": messages[-1]}]},
            }
        ],
    )
    os.environ["OH_TASK_INDEX_FILES"] = str(work / "tasks/shard1.jsonl")
    cli(
        "scripts/pipeline/oh_max_merge_jobs.py",
        "--jobs-dir",
        work / "jobs",
        "--out",
        work / "merged",
        "--job",
        "synthetic-job:synthetic",
    )
    assert json.loads((work / "merged/manifest.json").read_text())["n_trials"] == 1
    cli(
        "scripts/pipeline/oh_max_collect.py",
        "--merged",
        work / "merged",
        "--output",
        work / "collected.jsonl",
        "--reference-inputs", work / "references",
    )
    collected = json.loads((work / "collected.jsonl").read_text())
    assert collected["instance_id"] == slug
    assert collected["status"] == "completed", collected
    cli(
        "scripts/pipeline/oh_max_convert.py",
        "--merged",
        work / "merged",
        "--out-dir",
        work / "convert",
    )
    status = json.loads((work / "convert/convert_status.jsonl").read_text())
    assert status["crafter_ok"], status

    # Use a tiny local tokenizer for this offline smoke. It validates the real
    # Crafter conversion path, not production model token counts or templates.
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.chat_template = (
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
        "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    )
    tokenizer.save_pretrained(work / "tokenizer")
    cli(
        "scripts/pipeline/oh_max_crafter_process.py",
        "--im",
        work / "convert/im.jsonl",
        "--out-dir",
        work / "convert",
        "--tokenizer-name",
        work / "tokenizer",
        "--workers",
        "1",
    )
    assert json.loads((work / "convert/lf.stats.json").read_text())["n_fail"] == 0
    cli(
        "scripts/pipeline/oh_max_publish.py",
        "--im",
        work / "convert/im.jsonl",
        "--lf",
        work / "convert/lf.jsonl",
        "--traj",
        work / "collected.jsonl",
        "--convert-status",
        work / "convert/convert_status.jsonl",
        "--teacher",
        "synthetic-no-model",
        "--out-dir",
        work / "raw",
        "--no-upload",
    )
    cli(
        "scripts/pipeline/gate_trajectories.py",
        "--traj-dir",
        work / "raw/data",
        "--reference-inputs",
        work / "references",
        "--output-dir",
        work / "gates",
    )
    gate = json.loads((work / "gates/gates.jsonl").read_text())
    rows(
        work / "stubbed-scores.jsonl",
        [
            {
                "trial_id": trial_name,
                "slug": slug,
                "severity": "major",
                "request_sha256": "synthetic",
                "trial_sha256": gate["trial_sha256"],
                "n_findings": 1,
                "result": {
                    "score": 9,
                    "score_reason": "Explicit synthetic stub; no LLM called.",
                },
            }
        ],
    )
    journal = work / "stubbed-scores.jsonl"
    write_selection(journal, {trial_name: "synthetic"}, complete=True)
    (work / "manifest.json").write_text(json.dumps({
        "schema_version": "trajectory_judge", "trials": 1,
        "judgement_selection_sha256": digest(selection_path(journal).read_bytes()),
    }))
    cli(
        "scripts/pipeline/admit_trajectories.py",
        "--judgements",
        work / "stubbed-scores.jsonl",
        "--gates",
        work / "gates/gates.jsonl",
        "--output-dir",
        work / "admitted",
    )
    admitted = list(
        map(json.loads, (work / "admitted/defect_pass.jsonl").read_text().splitlines())
    )
    assert [r["trial_id"] for r in admitted] == [trial_name], admitted
    return {
        "passed": True,
        "synthetic_prs": 1,
        "model_calls": 0,
        "checks": [
            "filter and handoff",
            "render and evidence check",
            "S1 binding",
            "instance assembly",
            "task build and resume",
            "reference isolation",
            "local patch replay",
            "staging",
            "message normalization",
            "synthetic Harbor job merge",
            "real report collector",
            "real IM and LF conversion with local fixture tokenizer",
            "raw export",
            "deterministic gates",
            "admission with explicitly stubbed score",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        result = smoke(args.output_dir)
        (args.output_dir / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        with tempfile.TemporaryDirectory(prefix="lego-review-smoke-") as path:
            result = smoke(Path(path))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
