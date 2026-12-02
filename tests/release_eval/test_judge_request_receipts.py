"""Actual SDK retry and cancellation accounting, without network calls."""

import asyncio
import importlib
import json

import pytest
from openai import DefaultAsyncHttpxClient

from benchmark_eval.martian_bench.score.judge_http import RecordedJudgeClient
from benchmark_eval.martian_bench.score.score_job import _configure_judge_timeout
from lego_review.llm_receipts import RequestReceiptError

# Use the HTTP implementation of the installed, locked OpenAI SDK.
http = importlib.import_module(
    DefaultAsyncHttpxClient.__mro__[1].__module__.split(".")[0])


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.asyncio
async def test_sdk_retry_and_outer_parse_retry_keep_usage(tmp_path, monkeypatch):
    _configure_judge_timeout()
    import code_review_benchmark.step3_judge_comments as step3

    monkeypatch.setenv("MARTIAN_API_KEY", "secret-test-key")
    monkeypatch.setenv("MARTIAN_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("MARTIAN_MODEL", "fixture-model")
    requests = []

    async def respond(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return http.Response(500, json={"error": {"message": "temporary"}})
        content = "bad json" if len(requests) == 2 else (
            '{"match": true, "confidence": 0.9, "reasoning": "same"}')
        return http.Response(200, json={
            "id": f"response-{len(requests)}", "object": "chat.completion",
            "created": 1, "model": "fixture-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        })

    path = tmp_path / "requests.jsonl"
    async with RecordedJudgeClient(
        path, transport=http.MockTransport(respond), trust_env=False,
    ) as client:
        judge = step3.LLMJudge(http_client=client)
        judge.client._platform = "Linux"  # Avoid host diagnostic subprocess I/O.
        result = await judge.match_comment("private golden", "private candidate")
    assert result == {"match": True, "confidence": 0.9, "reasoning": "same"}
    records = rows(path)
    started = [r for r in records if r["event"] == "started"]
    finished = [r for r in records if r["event"] == "finished"]
    assert len(started) == len(finished) == len(requests) == 3
    assert {r["attempt_id"] for r in started} == {r["attempt_id"] for r in finished}
    assert [r["status_code"] for r in finished] == [500, 200, 200]
    assert finished[0]["usage"] is None
    assert sum((r["usage"] or {}).get("total_tokens", 0) for r in finished) == 20
    assert [r["response_id"] for r in finished] == [None, "response-2", "response-3"]
    assert all(request == requests[0] for request in requests)
    assert requests[0]["temperature"] == 0.0
    assert "max_tokens" not in requests[0]
    text = path.read_text()
    assert all(value not in text for value in (
        "secret-test-key", "private golden", "private candidate", "Authorization"))


@pytest.mark.asyncio
async def test_cancelled_send_is_recorded_and_propagates(tmp_path):
    entered = asyncio.Event()

    async def respond(request):
        entered.set()
        await asyncio.Future()

    path = tmp_path / "requests.jsonl"
    async with RecordedJudgeClient(
        path, transport=http.MockTransport(respond), trust_env=False,
    ) as client:
        task = asyncio.create_task(client.post(
            "https://example.invalid", json={"model": "x"}))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finished = rows(path)[-1]
    assert finished["error_type"] == "CancelledError"
    assert finished["usage"] is None
    assert finished["response_id"] is None


@pytest.mark.asyncio
async def test_receipt_io_failure_after_response_never_retries(tmp_path, monkeypatch):
    _configure_judge_timeout()
    import code_review_benchmark.step3_judge_comments as step3

    monkeypatch.setenv("MARTIAN_API_KEY", "test-key")
    monkeypatch.setenv("MARTIAN_BASE_URL", "https://example.invalid/v1")
    calls = []

    async def respond(request):
        calls.append(1)
        client.receipts.path = tmp_path  # Real IsADirectoryError on finish.
        return http.Response(200, json={"id": "completed"})

    async with RecordedJudgeClient(
        tmp_path / "requests.jsonl", transport=http.MockTransport(respond),
        trust_env=False,
    ) as client:
        judge = step3.LLMJudge(http_client=client)
        judge.client._platform = "Linux"
        with pytest.raises(RequestReceiptError):
            await step3.process_batch([judge.match_comment("g", "c")])
    assert calls == [1]
