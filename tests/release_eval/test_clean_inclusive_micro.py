"""Independent arithmetic examples for the optional clean-inclusive report."""

import copy
import json

import pytest

from benchmark_eval.martian_bench.score import clean_inclusive_micro as cm
from benchmark_eval.martian_bench.score import micro_metrics as mm
from benchmark_eval.martian_bench.score.pr_metrics import digest


def trial(url, *, clean=False, candidates=0, high_fp=0, valid=True, retry=False):
    return {
        "golden_url": url, "job": "j", "model": "m",
        "golden_count": 0 if clean else 3,
        "p01_golden_count": 0 if clean else 2,
        "tp": 0 if clean else 2, "fp": 0 if clean else 1,
        "fn": 0 if clean else 1, "tp_p01": 0 if clean else 1,
        "fp_p01": high_fp, "fn_p01": 0 if clean else 1,
        "candidate_count": candidates,
        "valid_output": valid, "original_valid_output": valid or retry,
        "retry_as_no_output": retry,
        "clean_pass_rate_p1": float(valid and high_fp == 0) if clean else None,
    }


def baseline(rows):
    return {
        "policy": mm.POLICY, "scope": "complete_golden_cohort", "jobs": ["j"],
        "summary": mm.summarize(rows), "per_trial": rows, "sources": [],
        "aggregation_rule": {"retry": "preserve historical exclusions"},
    }


def test_clean_adds_fp_by_priority_but_not_tp_fn_or_recall():
    old = baseline([
        trial("defect"), trial("clean", clean=True, candidates=3, high_fp=1),
        trial("clean_missing", clean=True, valid=False),
        trial("clean_retry", clean=True, valid=False, retry=True),
    ])
    before = copy.deepcopy(old)
    out = cm.derive(old)
    s = out["summary"]
    assert (s["tp"], s["fp"], s["fn"]) == (2, 4, 1)
    assert s["precision"] == 1 / 3
    assert s["recall"] == 2 / 3
    assert s["f1"] == 4 / 9
    assert s["precision_p01"] == s["recall_p01"] == s["f1_p01"] == 0.5
    assert s["clean_fp_added"] == 3 and s["clean_fp_p01_added"] == 1
    assert s["failed_outputs"] == 2 and s["retry_no_output_trials"] == 1
    assert s["clean_pass_rate_p1"] == 0
    assert old == before
    assert out["per_trial"][0] == old["per_trial"][0]


def test_no_clean_pr_means_identical_metrics():
    old = baseline([trial("defect")])
    s = cm.derive(old)["summary"]
    assert {k: s[k] for k in old["summary"]} == old["summary"]


def test_missing_high_priority_pair_evidence_remains_missing():
    old = baseline([
        trial("defect", high_fp=None),
        trial("clean", clean=True, candidates=2, high_fp=1),
    ])
    s = cm.derive(old)["summary"]
    assert s["precision_p01"] is s["f1_p01"] is s["fp_p01"] is None
    assert s["recall_p01"] == 0.5 and s["clean_fp_p01_added"] == 1
    assert s["p01_audit_missing_trials"] == 1


@pytest.mark.parametrize("change", [
    {"candidate_count": -1}, {"candidate_count": 0, "fp_p01": 1},
    {"candidate_count": 1, "valid_output": False}, {"fp_p01": None},
])
def test_invalid_clean_counts_fail_closed(change):
    row = trial("clean", clean=True)
    row.update(change)
    with pytest.raises(ValueError):
        cm.derive(baseline([row]))


def test_does_not_overwrite_baseline_or_existing_output(tmp_path):
    src = tmp_path / "old.json"
    src.write_text(json.dumps(baseline([trial("defect")])))
    sha = digest(src)
    with pytest.raises(ValueError, match="new file"):
        cm.write_report(baseline_path=src, expected_sha256=sha, output=src)
    with pytest.raises(ValueError, match="hash"):
        cm.write_report(
            baseline_path=src, expected_sha256="wrong", output=tmp_path / "new",
        )
    dest = tmp_path / "new.json"
    cm.write_report(baseline_path=src, expected_sha256=sha, output=dest)
    with pytest.raises(ValueError, match="new file"):
        cm.write_report(baseline_path=src, expected_sha256=sha, output=dest)
    assert digest(src) == sha


def test_default_cli_exports_clean_inclusive_metrics(tmp_path, monkeypatch):
    calls = []

    def capture(**kwargs):
        calls.append(kwargs)
        return {"summary": {"policy": cm.POLICY}}

    monkeypatch.setattr(cm, "write_from_inputs", capture)
    assert mm.main(["--prefix", "m", "--state", str(tmp_path)]) == 0
    call = calls[0]
    assert (
        call["output"] == tmp_path / "scores/m-bm100_clean_inclusive_micro_metrics.json"
    )
    assert len(call["inputs"]) == 3
    assert call["inputs"][2][0].name == "m-bm100-s3_claim_all_noguard.json"
    assert cm.main([
        "--job", "m-s2", "--benchmark", "martian", "--state", str(tmp_path),
    ]) == 0
    assert calls[1]["output"].name == "m-s2_clean_inclusive_micro_metrics.json"
    assert len(calls[1]["inputs"]) == 1




def test_input_export_is_idempotent_and_archives_changed_report(tmp_path, monkeypatch):
    golden = tmp_path / "golden.json"
    golden.write_text("{}")
    report = baseline([
        trial("defect"), trial("clean", clean=True, candidates=3, high_fp=1),
    ])
    report["sources"] = [{"path": str(golden), "sha256": digest(golden)}]
    report["original_micro_by_job"] = []
    monkeypatch.setattr(mm, "write_report", lambda **kwargs: copy.deepcopy(report))
    output = tmp_path / "m_clean_inclusive_micro_metrics.json"
    result = cm.write_from_inputs(golden_path=golden, inputs=[], output=output)
    assert result["policy"] == cm.POLICY and result["summary"]["fp"] == 4
    original_hash = digest(output)
    repeated = cm.write_from_inputs(golden_path=golden, inputs=[], output=output)
    assert repeated == result and digest(output) == original_hash
    report["per_trial"][1]["candidate_count"] = 4
    result = cm.write_from_inputs(golden_path=golden, inputs=[], output=output)
    assert result["summary"]["fp"] == 5
    archived = tmp_path / ".history" / output.name / original_hash
    assert digest(archived) == original_hash


def test_input_export_cannot_replace_legacy_policy_or_source(tmp_path, monkeypatch):
    golden = tmp_path / "golden.json"
    golden.write_text("{}")
    report = baseline([trial("defect")])
    report["original_micro_by_job"] = []
    monkeypatch.setattr(mm, "write_report", lambda **kwargs: report)
    for output in [golden, tmp_path / "m_defect_micro_metrics.json"]:
        with pytest.raises(ValueError):
            cm.write_from_inputs(golden_path=golden, inputs=[], output=output)
    output = tmp_path / "old.json"
    output.write_text(json.dumps(report))
    before = digest(output)
    with pytest.raises(ValueError, match="another policy"):
        cm.write_from_inputs(golden_path=golden, inputs=[], output=output)
    assert digest(output) == before
