"""Record SDK HTTP sends, including its automatic retries, unchanged."""

from __future__ import annotations

from openai import DefaultAsyncHttpxClient

from lego_review.llm_receipts import RequestReceipts


class RecordedJudgeClient(DefaultAsyncHttpxClient):
    def __init__(self, path, **kwargs):
        super().__init__(**kwargs)
        self.receipts = RequestReceipts(path, source="benchmark_judge_http")

    async def send(self, request, **kwargs):
        attempt = self.receipts.start(request.content)
        try:
            response = await super().send(request, **kwargs)
        except BaseException as error:
            self.receipts.finish(attempt, error=error)
            raise
        # These judges use non-streaming completions. Do not consume a stream
        # if another caller explicitly requests one; missing usage stays null.
        data = None
        if response.is_stream_consumed:
            try:
                data = response.json()
            except ValueError:
                pass
        self.receipts.finish(attempt, response=data,
                             status_code=response.status_code,
                             redirects=len(response.history))
        return response
