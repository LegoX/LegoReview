"""Append-only request accounting without prompts, headers, or credentials."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
import uuid
from pathlib import Path


class RequestReceiptError(BaseException):
    """Abort accounting failures without entering SDK/network retry loops."""


class RequestReceipts:
    def __init__(self, path: Path, **identity):
        self.path = Path(path)
        self.identity = identity
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record):
        try:
            with self.path.open("a", encoding="utf-8") as target:
                fcntl.flock(target, fcntl.LOCK_EX)
                target.write(json.dumps({
                    "schema_version": "llm_request_receipt",
                    **self.identity, **record,
                }, ensure_ascii=False) + "\n")
                target.flush()
                os.fsync(target.fileno())
        except (OSError, TypeError, ValueError) as error:
            # An ordinary Exception would be retried by the OpenAI SDK, even
            # when a successful model response preceded this write failure.
            raise RequestReceiptError(f"Cannot persist request receipt: {self.path}") \
                from error

    def start(self, body: bytes, **metadata):
        attempt_id = uuid.uuid4().hex
        started = time.monotonic()
        self.append({
            "event": "started", "attempt_id": attempt_id, "at": time.time(),
            "body_sha256": hashlib.sha256(body).hexdigest(), **metadata,
        })
        return attempt_id, started

    def finish(self, attempt, *, response=None, status_code=None, error=None,
               redirects=0):
        data = response if isinstance(response, dict) else {}
        self.append({
            "event": "finished", "attempt_id": attempt[0], "at": time.time(),
            "elapsed_seconds": time.monotonic() - attempt[1],
            "status_code": status_code, "redirects": redirects,
            "response_id": data.get("id"), "response_model": data.get("model"),
            "usage": data.get("usage"),
            # Exception strings can contain credentials or private response text.
            "error_type": type(error).__name__ if error is not None else None,
        })
