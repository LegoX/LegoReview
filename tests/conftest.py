"""Test configuration and shared fixtures."""

from datetime import datetime, timezone

import pytest

from lego_review.models.github import (
    Commit,
    PRData,
    Review,
    ReviewComment,
    ReviewState,
)


@pytest.fixture
def sample_review_comment() -> ReviewComment:
    return ReviewComment(
        id=1001,
        body="This could cause a null pointer exception on line 42.",
        path="src/main.py",
        line=42,
        original_line=42,
        diff_hunk=(
            "@@ -40,5 +40,7 @@\n def process(data):\n"
            "-    return data.value\n"
            "+    result = data.value\n+    return result"
        ),
        original_commit_id="abc123",
        commit_id="abc123",
        created_at=datetime(2025, 6, 1, 10, 0, 0, tzinfo=timezone.utc),
        author="coderabbitai[bot]",
    )


@pytest.fixture
def sample_review(sample_review_comment: ReviewComment) -> Review:
    return Review(
        id=2001,
        author="coderabbitai[bot]",
        author_type="Bot",
        state=ReviewState.COMMENTED,
        body="## Review Summary\nFound potential issues.",
        submitted_at=datetime(2025, 6, 1, 10, 0, 0, tzinfo=timezone.utc),
        commit_id="abc123",
        comments=[sample_review_comment],
    )


@pytest.fixture
def sample_fix_commit() -> Commit:
    return Commit(
        oid="def456",
        message="fix: handle null pointer in process()",
        committed_date=datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        author="developer",
        additions=3,
        deletions=1,
        changed_files=["src/main.py"],
    )


@pytest.fixture
def sample_pr_data(sample_review: Review, sample_fix_commit: Commit) -> PRData:
    return PRData(
        repo="owner/repo",
        number=42,
        url="https://github.com/owner/repo/pull/42",
        title="Add data processing feature",
        body="This PR adds a new data processing pipeline.",
        author="developer",
        state="MERGED",
        merged=True,
        merged_at=datetime(2025, 6, 1, 14, 0, 0, tzinfo=timezone.utc),
        merged_by="maintainer",
        created_at=datetime(2025, 6, 1, 8, 0, 0, tzinfo=timezone.utc),
        additions=50,
        deletions=10,
        changed_files=3,
        base_commit="base000",
        head_commit="head999",
        commits=[
            Commit(
                oid="abc123",
                message="feat: add data processing",
                committed_date=datetime(2025, 6, 1, 8, 0, 0, tzinfo=timezone.utc),
                author="developer",
                changed_files=["src/main.py", "src/utils.py"],
            ),
            sample_fix_commit,
        ],
        reviews=[sample_review],
    )


@pytest.fixture
def reference_bundle(tmp_path):
    """Materialize a host bundle and bind synthetic raw trials to it."""
    import hashlib
    import json

    from scripts.pipeline.prepare_rollout_reference_inputs import SCHEMA, load_bundle

    def build(rows, claim="Reference A", target=None):
        target = target or tmp_path / "references"
        target.mkdir(exist_ok=True)
        refs = []
        for row in rows:
            defect = row["task_type"] == "defect"
            refs.append({
                "instance_id": row["instance_id"], "slug": row["instance_id"],
                "task_type": row["task_type"], "title": "Fixture", "body": "Context",
                "base_commit": "b" * 40, "review_commit": "c" * 40,
                "source_row_sha256": "d" * 64, "task_manifest_sha256": "e" * 64,
                "severity": "major" if defect else None,
                "annotation": [{"id": "G0", "claim": claim, "category": "logic",
                                "verdict": "supported", "priority": "P1",
                                "scope": "introduced"}] if defect else [],
            })
        outputs = {}
        for name, values in {
            "references.jsonl": refs, "context.jsonl": refs,
            "defect.jsonl": [r for r in refs if r["task_type"] == "defect"],
            "clean.jsonl": [r for r in refs if r["task_type"] == "clean"],
        }.items():
            path = target / name
            path.write_text("".join(json.dumps(r) + "\n" for r in values))
            outputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (target / "manifest.json").write_text(json.dumps({
            "schema_version": SCHEMA, "outputs": outputs,
        }))
        records, _ = load_bundle(target)
        from scripts.pipeline.prepare_rollout_reference_inputs import BINDING_FIELDS
        for row in rows:
            row.update({k: records[row["instance_id"]][k] for k in BINDING_FIELDS})
        return target
    return build


@pytest.fixture
def selected_journal():
    """Use the real selection writer for offline admission fixtures."""
    import json

    from scripts.pipeline.trajectory_judgements import (
        digest,
        selection_path,
        write_selection,
    )

    def write(path, rows):
        requests = {r["trial_id"]: digest(r["trial_id"].encode()) for r in rows}
        path.write_text("".join(json.dumps({**r,
            "request_sha256": requests[r["trial_id"]]}) + "\n" for r in rows))
        write_selection(path, requests, complete=True)
        (path.parent / "manifest.json").write_text(json.dumps({
            "schema_version": "trajectory_judge", "trials": len(rows),
            "judgement_selection_sha256": digest(selection_path(path).read_bytes()),
        }))
    return write
