"""The compact reference schema must preserve all scoring renderings."""

from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from benchmark_eval.martian_bench.bm100.golden import (  # noqa: E402
    RENDERINGS,
    SELECTIONS,
    build,
)


def test_minimal_reference_preserves_scoring_and_does_not_invent_metadata(
    tmp_path: Path,
) -> None:
    finding = {
        "id": "f1", "claim": "Failure", "category": "An error occurs",
        "priority": "P1", "substantive": True, "trigger": "input",
        "expected_behavior": "success", "consequence": "failure",
    }
    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist([{
        "instance_id": "task", "pr_url": "https://example.org/1", "repo": "a/b",
        "review_language": "Python", "defects": [finding],
    }]), tmp_path / "data/test.parquet")

    for rendering in RENDERINGS:
        for selection in SELECTIONS:
            output, _ = build(tmp_path, rendering, selection)
            result = output["https://example.org/1"]
            assert len(result["golden_comments"]) == 1
            assert "Failure" in result["golden_comments"][0]["comment"]
            assert "human_verified" not in result
            assert "exhaustive_defect_recall_claimed" not in result


@pytest.mark.parametrize("verified", [None, False, True])
def test_human_flag_is_ignored_and_nullable_recall_metadata_is_preserved(
    tmp_path: Path, verified: bool | None,
) -> None:
    """Never export the removed flag, including from an older dataset."""
    (tmp_path / "data").mkdir()
    pq.write_table(pa.Table.from_pylist([{
        "instance_id": "clean", "pr_url": "https://example.org/clean", "repo": "a/b",
        "review_language": "Python", "defects": [],
        "human_verified": verified, "exhaustive_defect_recall_claimed": verified,
    }]), tmp_path / "data/test.parquet")

    output, summary = build(tmp_path, "claim", "all")
    result = output["https://example.org/clean"]
    assert result["golden_comments"] == []
    assert summary["n_instances"] == 1
    assert "human_verified" not in result
    if verified is None:
        assert "exhaustive_defect_recall_claimed" not in result
    else:
        assert result["exhaustive_defect_recall_claimed"] is verified


@pytest.mark.parametrize("rendering", RENDERINGS)
@pytest.mark.parametrize("selection", SELECTIONS)
def test_compact_and_legacy_references_keep_clean_and_substantive_scores(
    tmp_path: Path, rendering: str, selection: str,
) -> None:
    findings = [{
        "id": "f1", "claim": "Missing bounds check", "category": "Index error",
        "priority": "P1", "substantive": True, "trigger": "Empty input",
        "expected_behavior": "Return empty output", "consequence": "Exception",
    }, {
        "id": "f2", "claim": "Misleading message", "category": "Error reporting",
        "priority": "P3", "substantive": False, "trigger": "Invalid input",
        "expected_behavior": "Report the input", "consequence": "Wrong message",
    }]
    tasks = [
        {"instance_id": kind, "pr_url": f"https://example.org/{kind}", "repo": "a/b",
         "review_language": "Python", "defects": defects}
        for kind, defects in (("defect", findings), ("clean", []))
    ]
    outputs = {}
    for version in ("legacy", "compact"):
        dataset = tmp_path / version
        (dataset / "data").mkdir(parents=True)
        rows = tasks if version == "compact" else [
            {**row, "human_verified": True, "exhaustive_defect_recall_claimed": False,
             "annotation_file": f"annotations/{row['instance_id']}.json"}
            for row in tasks
        ]
        pq.write_table(pa.Table.from_pylist(rows), dataset / "data/test.parquet")
        outputs[version], summary = build(dataset, rendering, selection)
        assert [r["instance_id"] for r in outputs[version].values()] == ["defect", "clean"]
        assert summary["n_instances"] == 2
        assert summary["n_goldens"] == (1 if selection == "substantive" else 2)
        assert outputs[version]["https://example.org/clean"]["golden_comments"] == []
    for url, entry in outputs["compact"].items():
        assert entry["golden_comments"] == outputs["legacy"][url]["golden_comments"]
        assert "human_verified" not in entry
        assert "human_verified" not in outputs["legacy"][url]
