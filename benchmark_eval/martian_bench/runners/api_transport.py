"""Stream from a hosted API, returning one complete Chat Completions response.

Request sampling fields are preserved unless an explicit Opus top_p omission
is enabled and recorded. An explicit upstream alias may map a
retained evaluation model name to a verified replacement service model name.
Incomplete streams fail; this adapter never retries or emits partial reviews.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .mixed_pool import Pool


class Completion:
    def __init__(self, *, allow_reused_tool_indices=False):
        self.metadata = {}
        self.choices = {}
        self.usage = None
        self.done = False
        self.allow_reused_tool_indices = allow_reused_tool_indices

    def _tool(self, choice, call):
        # LegoX Opus can restart index=0 for each sequential tool block. A new
        # explicit ID is unambiguous only after the preceding JSON is complete.
        blocks = choice["_tools"].setdefault(call["index"], [])
        if (
            blocks and blocks[-1].get("id")
            and call.get("id") not in (None, "", blocks[-1]["id"])
        ):
            previous = blocks[-1]["function"]
            try:
                complete = isinstance(json.loads(previous["arguments"]), dict)
            except (ValueError, TypeError):
                complete = False
            known_ids = {
                tool.get("id") for group in choice["_tools"].values()
                for tool in group
            }
            if not (
                self.allow_reused_tool_indices
                and complete and previous["name"]
                and (call.get("function") or {}).get("name")
                and call["id"] not in known_ids
                and call.get("type", "function") == "function"
            ):
                raise ValueError("Tool identity changed within one stream")
            blocks.append({
                "type": "function", "function": {"name": "", "arguments": ""},
            })
        if not blocks:
            blocks.append({
                "type": "function", "function": {"name": "", "arguments": ""},
            })
        return blocks[-1]

    def add(self, data):
        if data == "[DONE]":
            self.done = True
            return
        chunk = json.loads(data)
        if chunk.get("error"):
            raise ValueError("Upstream returned an error inside the stream")
        for key in ("id", "created", "model", "system_fingerprint"):
            if key in chunk:
                self.metadata[key] = chunk[key]
        if chunk.get("usage") is not None:
            self.usage = chunk["usage"]
        for part in chunk.get("choices", []):
            index = part["index"]
            choice = self.choices.setdefault(index, {
                "index": index, "finish_reason": None,
                "message": {"role": "assistant", "content": None},
                "_tools": {},
            })
            message = choice["message"]
            delta = part.get("delta") or {}
            for key in ("content", "reasoning_content", "reasoning", "refusal"):
                if delta.get(key) is not None:
                    if not isinstance(delta[key], str):
                        raise ValueError(f"Unsupported stream delta type: {key}")
                    message[key] = (message.get(key) or "") + delta[key]
            for call in delta.get("tool_calls") or []:
                tool = self._tool(choice, call)
                if call.get("id"):
                    if tool.get("id") not in (None, call["id"]):
                        raise ValueError("Tool identity changed within one stream")
                    tool["id"] = call["id"]
                for field in ("name", "arguments"):
                    piece = (call.get("function") or {}).get(field) or ""
                    tool["function"][field] += piece
            if part.get("finish_reason"):
                choice["finish_reason"] = part["finish_reason"]

    def result(self):
        if not self.done or not self.choices or any(
            not c["finish_reason"] for c in self.choices.values()
        ):
            raise ValueError("Incomplete upstream stream; refusing partial response")
        choices = []
        for index in sorted(self.choices):
            choice = dict(self.choices[index])
            tools = choice.pop("_tools")
            if tools:
                ordered = [t for i in sorted(tools) for t in tools[i]]
                if any(not t.get("id") for t in ordered):
                    raise ValueError("Incomplete tool identity")
                choice["message"]["tool_calls"] = ordered
            choices.append(choice)
        return {
            **self.metadata, "object": "chat.completion", "choices": choices,
            "usage": self.usage,
        }


def create_app(
    base, key, model, concurrency=16, *, pool_database=None, auth_failure_path=None,
    upstream_model=None, omit_top_p=False,
):
    if concurrency not in (1, 4, 16, 32):
        raise ValueError("API concurrency must be 1 (smoke), 4, 16 or 32")
    upstream_model = upstream_model or model
    if omit_top_p and (model != "claude-opus-5" or upstream_model != model):
        raise ValueError("top_p omission is only supported for claude-opus-5")
    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=600) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan)
    capacity = asyncio.Semaphore(concurrency)
    stats = {
        "active": 0, "completed": 0, "errors": 0, "longest_success_seconds": 0,
        "auth_failure": None,
        "top_p_omitted_requests": 0,
    }

    async def stop_for_authentication(
        http_status=401, error_type="upstream_authentication_error",
    ):
        if stats["auth_failure"] is not None:
            return
        # Latch before awaiting: queued requests must not reach the provider.
        failure = {
            "schema_version": 1, "type": error_type,
            "model": model, "http_status": http_status, "at": time.time(),
            "pool_stopped": False,
        }
        stats["auth_failure"] = failure
        if pool_database is not None and Path(pool_database).exists():
            try:
                await asyncio.to_thread(Pool(pool_database).stop)
                failure["pool_stopped"] = True
            except Exception as exc:
                # The controller must still see the auth failure if storage fails.
                failure["pool_stop_error"] = type(exc).__name__
        if auth_failure_path is not None:
            path = Path(auth_failure_path)
            try:
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(failure, indent=2) + "\n")
                temporary.replace(path)
            except OSError as exc:
                failure["receipt_error"] = type(exc).__name__

    def authentication_stopped():
        failure = stats["auth_failure"]
        cause = (
            "Upstream token quota exhausted" if failure["http_status"] == 403
            else "Upstream authentication failed"
        )
        return JSONResponse({"error": {
            "message": cause + "; evaluation pool stopped",
            "type": failure["type"],
        }}, failure["http_status"])

    @app.get("/health")
    async def health():
        return {
            "model": model, "upstream_stream": True,
            "upstream_model": upstream_model,
            "request_overrides": {"top_p": "omitted"} if omit_top_p else {},
            "concurrency": concurrency, **stats,
        }

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def completion(request: Request):
        body = await request.json()
        if body.get("model") != model or body.get("stream"):
            return JSONResponse(
                {"error": {"message": "Wrong model or client mode"}}, 400
            )
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        body["model"] = upstream_model
        if omit_top_p and "top_p" in body:
            del body["top_p"]
            stats["top_p_omitted_requests"] += 1
        if model == "deepseek-v4.1-flash":
            # The SDK omits empty/None reasoning. This provider requires the
            # field on assistant history even when the original CoT was empty.
            # Never fabricate text or replace a nonempty reasoning block.
            for message in body.get("messages", []):
                if (
                    message.get("role") == "assistant"
                    and message.get("reasoning_content") is None
                ):
                    message["reasoning_content"] = ""
        started = time.monotonic()
        entered = False
        try:
            async with capacity:
                if stats["auth_failure"] is not None:
                    return authentication_stopped()
                async with app.state.client.stream(
                    "POST", base.rstrip("/") + "/chat/completions", json=body,
                    headers={"Authorization": "Bearer " + key},
                ) as response:
                    entered = True
                    stats["active"] += 1
                    if response.status_code == 401:
                        stats["errors"] += 1
                        await stop_for_authentication()
                        return authentication_stopped()
                    if response.status_code >= 400:
                        stats["errors"] += 1
                        raw = (await response.aread()).decode(errors="replace")
                        if response.status_code == 403:
                            try:
                                code = json.loads(raw)["error"]["code"]
                            except (ValueError, KeyError, TypeError):
                                code = None
                            if code == "pre_consume_token_quota_failed":
                                await stop_for_authentication(
                                    403, "upstream_quota_error",
                                )
                                return authentication_stopped()
                        return JSONResponse({"error": {
                            "message": raw.replace(key, "[REDACTED]")[:2000],
                            "type": "upstream_http_error",
                        }}, response.status_code)
                    assembled = Completion(
                        allow_reused_tool_indices=model == "claude-opus-5",
                    )
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            assembled.add(line[5:].strip())
                            if assembled.done:
                                break
                    result = assembled.result()
                    stats["completed"] += 1
                    stats["longest_success_seconds"] = max(
                        stats["longest_success_seconds"], time.monotonic() - started
                    )
                    return JSONResponse(result)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            stats["errors"] += 1
            return JSONResponse({"error": {
                "message": f"Incomplete API stream: {type(exc).__name__}",
                "type": "upstream_stream_error",
            }}, 502)
        finally:
            if entered:
                stats["active"] -= 1

    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url-env", required=True)
    ap.add_argument("--api-key-env", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--upstream-model")
    ap.add_argument("--omit-top-p", action="store_true")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--concurrency", type=int, choices=(1, 4, 16, 32), default=16)
    ap.add_argument("--pool-database", type=Path)
    ap.add_argument("--auth-failure-path", type=Path)
    args = ap.parse_args()
    uvicorn.run(
        create_app(
            os.environ[args.base_url_env], os.environ[args.api_key_env], args.model,
            args.concurrency, pool_database=args.pool_database,
            auth_failure_path=args.auth_failure_path,
            upstream_model=args.upstream_model,
            omit_top_p=args.omit_top_p,
        ),
        host="127.0.0.1", port=args.port, log_level="warning",
    )


if __name__ == "__main__":
    main()
