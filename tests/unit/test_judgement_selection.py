"""Real judge/admission entry points with only the paid request stubbed."""

import json
import sys

import pytest

from scripts.pipeline import admit_trajectories as admit
from scripts.pipeline import trajectory_judge as judge
from scripts.pipeline.trajectory_judgements import (
    load_current_judgements,
    selection_path,
)
from scripts.trajectory.attach_judge_to_hf import load_judgements as annotate


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def campaign(tmp_path, monkeypatch, reference_bundle):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.pipeline import gate_trajectories as gate_cli

    raw = tmp_path / "raw"
    raw.mkdir()
    trial = {
        "instance_id": "repo-1", "trial_id": "trial-1", "task_type": "defect",
        "repo": "org/repo", "pr_number": 1,
        "messages": '[{"role":"assistant","content":"done"}]',
        "review": json.dumps({"overall_correctness": "patch is incorrect",
                              "findings": [{"title": "Finding", "body": "Details",
                                            "priority": "P1"}]}),
    }
    gates = tmp_path / "gates/gates.jsonl"
    gate = {}
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    calls = []
    output = tmp_path / "judge"

    def invoke(claim="Reference A", model="A", tokens=12000,
               endpoint="http://fixture.invalid", fail=False):
        refs = reference_bundle([trial], claim)
        pq.write_table(pa.Table.from_pylist([trial]), raw / "trials.parquet")
        monkeypatch.setattr(sys, "argv", ["gate", "--traj-dir", str(raw),
            "--reference-inputs", str(refs), "--output-dir", str(gates.parent)])
        gate_cli.main()
        gate.clear()
        gate.update(json.loads(gates.read_text()))

        def request(*args, **kwargs):
            calls.append((args[2], args[3], kwargs))
            if fail:
                raise RuntimeError("synthetic network failure")
            return json.dumps({"matches": [], "score": 9, "score_reason": "stub"}), {}

        monkeypatch.setattr(judge, "call", request)
        monkeypatch.setattr(sys, "argv", ["judge", "--traj-dir", str(raw),
            "--reference-inputs", str(refs), "--output-dir", str(output),
            "--api-base", endpoint, "--model", model, "--max-tokens", str(tokens),
            "--workers", "1"])
        judge.main()

    invoke.trial = trial
    return invoke, calls, output / "judgements.jsonl", gate, gates


def test_changed_input_failure_cannot_reuse_old_score(
    campaign,
    tmp_path,
    monkeypatch,
):
    invoke, calls, journal, gate, gates = campaign
    invoke()
    invoke(claim="Reference B", fail=True)
    assert len(calls) == 2
    assert load_current_judgements(journal)["trial-1"]["result"] is None
    failed = set()
    assert annotate([journal], 8, {"trial-1": gate}, "fixture", failed) == {}
    assert failed == {"trial-1"}
    target = tmp_path / "admission"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit",
            "--judgements",
            str(journal),
            "--gates",
            str(gates),
            "--output-dir",
            str(target),
        ],
    )
    admit.main()
    assert not (target / "defect_pass.jsonl").read_text()
    # Returning to an older input can reuse its own score, never B's outcome.
    invoke()
    assert len(calls) == 2
    assert load_current_judgements(journal)["trial-1"]["result"]["score"] == 9
    annotated = annotate([journal], 8, {"trial-1": gate}, "fixture")
    assert annotated["trial-1"]["judge_pass"]


@pytest.mark.parametrize(
    "change",
    [{"model": "B"}, {"tokens": 11000}, {"endpoint": "http://different.invalid"}],
)
def test_cache_identity_binds_request_settings(campaign, change):
    invoke, calls, journal, _, _ = campaign
    invoke()
    invoke(**change)
    assert len(calls) == 2
    invoke(**change)
    assert len(calls) == 2
    current = load_current_judgements(journal)["trial-1"]
    assert current["model"] == change.get("model", "A")


def test_missing_running_or_changed_selection_fails_closed(campaign):
    invoke, _, journal, _, _ = campaign
    invoke()
    receipt = selection_path(journal)
    original = receipt.read_text()
    payload = json.loads(original)
    payload["status"] = "running"
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="incomplete"):
        load_current_judgements(journal)
    receipt.unlink()
    with pytest.raises(ValueError, match="Missing judgement selection"):
        load_current_judgements(journal)
    receipt.write_text(original)
    with journal.open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="journal changed"):
        load_current_judgements(journal)


def test_unselected_journal_is_rejected(tmp_path):
    journal = tmp_path / "scores.jsonl"
    jsonl(journal, [{"trial_id": "trial", "result": {"score": 9}}])
    with pytest.raises(ValueError, match="Missing judgement selection"):
        load_current_judgements(journal)


@pytest.mark.parametrize("mutation", ["old_request", "empty_population"])
def test_selection_alone_cannot_repoint_or_remove_current_results(campaign, mutation):
    invoke, _, journal, _, _ = campaign
    invoke()
    old = json.loads(journal.read_text())["request_sha256"]
    invoke(model="B")
    receipt = selection_path(journal)
    payload = json.loads(receipt.read_text())
    payload["requests"] = {"trial-1": old} if mutation == "old_request" else {}
    receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="differs from run manifest"):
        load_current_judgements(journal)


@pytest.mark.parametrize("change", [
    "review_body", "review_decision", "base_commit", "review_commit",
    "source_row_sha256", "task_manifest_sha256", "reference",
])
def test_current_gates_cannot_consume_score_for_other_inputs(
    campaign, tmp_path, monkeypatch, change,
):
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts.pipeline import gate_trajectories as gate_cli

    invoke, calls, journal, _, gates_path = campaign
    invoke()
    original_selection = selection_path(journal).read_bytes()
    part = tmp_path / "raw/trials.parquet"
    row = pq.read_table(part).to_pylist()[0]
    refs = tmp_path / "references"
    reference = json.loads((refs / "references.jsonl").read_text())
    if change.startswith("review_") and change != "review_commit":
        review = json.loads(row["review"])
        if change == "review_body":
            review["findings"][0]["body"] = "A different report"
        else:
            review["overall_correctness"] = "patch is correct"
        row["review"] = json.dumps(review)
    else:
        if change == "reference":
            reference["annotation"][0]["claim"] = "Different reference"
        else:
            reference[change] = row[change] = "f" * len(row[change])
        jsonl(refs / "references.jsonl", [reference])
        manifest = json.loads((refs / "manifest.json").read_text())
        manifest["outputs"]["references.jsonl"] = hashlib.sha256(
            (refs / "references.jsonl").read_bytes()).hexdigest()
        (refs / "manifest.json").write_text(json.dumps(manifest))
        row["reference_bundle_sha256"] = hashlib.sha256(
            (refs / "manifest.json").read_bytes()).hexdigest()
    pq.write_table(pa.Table.from_pylist([row]), part)
    monkeypatch.setattr(sys, "argv", ["gate", "--traj-dir", str(part.parent),
        "--reference-inputs", str(refs), "--output-dir", str(gates_path.parent)])
    gate_cli.main()  # The new gates are valid for their own bound raw input.
    gate = json.loads(gates_path.read_text())
    assert selection_path(journal).read_bytes() == original_selection
    assert load_current_judgements(journal)["trial-1"]["result"]["score"] == 9
    with pytest.raises(ValueError, match="input mismatch"):
        annotate([journal], 8, {"trial-1": gate}, "fixture")
    monkeypatch.setattr(sys, "argv", ["admit", "--judgements", str(journal),
        "--gates", str(gates_path), "--output-dir", str(tmp_path / "admit")])
    with pytest.raises(ValueError, match="input mismatch"):
        admit.main()
    assert not (tmp_path / "admit/defect_pass.jsonl").exists()
    assert len(calls) == 1


def test_semantically_same_report_serialization_keeps_identity():
    from scripts.pipeline.trajectory_judgements import trial_identity

    review = {"findings": [], "overall_correctness": "patch is correct"}
    row = {"instance_id": "a", "review": review}
    assert trial_identity(row) == trial_identity({**row,
        "review": json.dumps(review, indent=4, sort_keys=True)})


def test_unchanged_model_request_reuses_score_with_current_trial_binding(campaign):
    invoke, calls, journal, gate, _ = campaign
    invoke()
    report = json.loads(invoke.trial["review"])
    report["overall_correctness"] = "patch is correct"
    invoke.trial["review"] = json.dumps(report)
    invoke()
    assert len(calls) == 1
    selected = load_current_judgements(journal)["trial-1"]
    assert selected["trial_sha256"] == gate["trial_sha256"]
    assert len(journal.read_text().splitlines()) == 2
    assert not annotate([journal], 8, {"trial-1": gate}, "fixture")["trial-1"][
        "judge_pass"]
