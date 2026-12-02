import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/pipeline"))
import trajectory_judge_lib as judge  # noqa: E402

from lego_review.llm_receipts import RequestReceipts  # noqa: E402


def test_retry_and_missing_usage_preserve_result(tmp_path, monkeypatch):
    requests, sleeps = [], []

    def respond(request, timeout):
        requests.append(request.data)
        assert timeout == 300
        if len(requests) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "temporary", {}, None)
        return io.BytesIO(json.dumps({
            "id": "response-id", "model": "actual-model",
            "choices": [{"message": {"content": "answer"}}],
        }).encode())

    monkeypatch.setattr(judge.urllib.request, "urlopen", respond)
    monkeypatch.setattr(judge.time, "sleep", sleeps.append)
    path = tmp_path / "requests.jsonl"
    result = judge.call("https://example.invalid/v1", "secret-test-key", "model",
                        "private prompt", receipts=RequestReceipts(
                            path, trial_id="trial", request_sha256="semantic-input"))
    assert result == ("answer", {})
    assert sleeps == [2]
    assert len(requests) == 2 and requests[0] == requests[1]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    finished = [r for r in records if r["event"] == "finished"]
    assert len(finished) == 2
    assert finished[0]["status_code"] == 429
    assert finished[0]["error_type"] == "HTTPError"
    assert finished[1]["response_id"] == "response-id"
    assert all(r["usage"] is None for r in finished)
    assert all(r["request_sha256"] == "semantic-input" for r in records)
    assert "private prompt" not in path.read_text()
    assert "secret-test-key" not in path.read_text()


def test_receipt_failure_does_not_trigger_an_extra_api_call(tmp_path, monkeypatch):
    calls = []

    def respond(*args, **kwargs):
        calls.append(1)
        return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')

    receipt = RequestReceipts(tmp_path / "requests.jsonl")
    monkeypatch.setattr(judge.urllib.request, "urlopen", respond)

    def failed_finish(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(receipt, "finish", failed_finish)
    with pytest.raises(OSError, match="disk full"):
        judge.call("https://example.invalid/v1", "key", "model", "prompt",
                   receipts=receipt)
    assert len(calls) == 1
