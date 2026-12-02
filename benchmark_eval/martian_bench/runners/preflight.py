"""Protocol-aware endpoint probes for Martian scaffolds."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from ..config import api_key, host_endpoint
from .common import get


class ProbeError(RuntimeError):
    """Raised when an endpoint does not implement the expected protocol."""


@dataclass(frozen=True)
class ProbeResult:
    url: str
    auth_mode: str
    tool_call: bool
    reasoning: bool


def _with_auth(headers: dict[str, str], mode: str, credential: str | None) -> None:
    if mode == "none":
        return
    if not credential:
        raise ProbeError(f"auth_mode={mode} requires run.api_key or run.api_key_env")
    if mode == "x-api-key":
        headers["x-api-key"] = credential
    elif mode == "bearer":
        headers["Authorization"] = f"Bearer {credential}"
    else:
        raise ProbeError(f"unsupported auth mode: {mode}")


def _auth_candidates(config: Mapping[str, Any]) -> list[str]:
    requested = str(get(config, "run", "auth_mode", default="none"))
    if requested != "auto":
        return [requested]
    if api_key(config):
        if get(config, "scaffold") == "openhands":
            return ["bearer", "none"]
        return ["x-api-key", "bearer", "none"]
    return ["none"]


def _post_json(
    url: str,
    body: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(body, separators=(",", ":")).encode(),
        headers=dict(headers),
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            payload = response.read().decode(errors="replace")
    except HTTPError as exc:
        detail = exc.read(500).decode(errors="replace").replace("\n", " ")
        raise ProbeError(f"HTTP {exc.code}: {detail[:300]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ProbeError(str(exc)) from exc
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"endpoint returned non-JSON: {payload[:300]!r}") from exc
    if not isinstance(parsed, dict):
        raise ProbeError("endpoint returned a non-object JSON response")
    return parsed


def _chat_completions_url(base_url: str) -> str:
    parsed = urlsplit(base_url.rstrip("/"))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ProbeError(f"invalid OpenAI base URL: {base_url}")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        pass
    elif path.endswith("/v1"):
        path += "/chat/completions"
    else:
        path += "/v1/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _probe_openhands(config: Mapping[str, Any], mode: str) -> ProbeResult:
    run = get(config, "run", default={})
    preflight = get(config, "preflight", default={})
    # Reasoning-first models may spend more than the historical 128-token
    # probe budget before emitting an otherwise valid tool call.  Keep the
    # probe bounded, but large enough to exercise the same tool path as the
    # real OpenHands request instead of rejecting a healthy endpoint.
    probe_max_tokens = max(
        128,
        min(int(get(run, "max_output_tokens", default=2048)), 2048),
    )
    url = _chat_completions_url(host_endpoint(config))
    headers = {"Content-Type": "application/json"}
    _with_auth(headers, mode, api_key(config))
    body: dict[str, Any] = {
        "model": str(get(run, "model")),
        "stream": False,
        "temperature": get(run, "temperature", default=0),
        "max_tokens": probe_max_tokens,
        "messages": [
            {
                "role": "user",
                "content": "Call execute_bash with command='pwd'. Use the tool now.",
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "execute_bash",
                    "description": "Run a shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ],
    }
    extra_body = get(config, "backend", "request_extra_body")
    if isinstance(extra_body, Mapping):
        body.update(extra_body)
    elif get(run, "reasoning_effort"):
        body.update(
            {
                "reasoning_effort": get(run, "reasoning_effort"),
                "thinking": {"type": "enabled"},
            }
        )
    response = _post_json(
        url,
        body,
        headers,
        float(get(preflight, "probe_timeout_sec", default=30)),
    )
    choices = response.get("choices")
    message = (
        choices[0].get("message", {}) if isinstance(choices, list) and choices else {}
    )
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
    has_tool = isinstance(tool_calls, list) and bool(tool_calls)
    reasoning_value = (
        message.get("reasoning_content") or message.get("reasoning")
        if isinstance(message, dict)
        else None
    )
    has_reasoning = isinstance(reasoning_value, str) and bool(reasoning_value.strip())
    if get(preflight, "require_tool_call", default=True) and not has_tool:
        raise ProbeError("Chat Completions response did not contain tool_calls")
    if get(preflight, "require_reasoning", default=False) and not has_reasoning:
        raise ProbeError("Chat Completions response did not contain reasoning")
    return ProbeResult(url, mode, has_tool, has_reasoning)


def probe_endpoint(config: Mapping[str, Any]) -> ProbeResult:
    """Probe the scaffold's real inference endpoint and resolve auth mode."""

    errors: list[str] = []
    attempts = int(get(config, "preflight", "attempts", default=1))
    interval = float(get(config, "preflight", "retry_interval_sec", default=0))
    for mode in _auth_candidates(config):
        for attempt in range(1, attempts + 1):
            try:
                return _probe_openhands(config, mode)
            except ProbeError as exc:
                errors.append(f"{mode}[{attempt}/{attempts}]: {exc}")
                if attempt < attempts and interval > 0:
                    time.sleep(interval)
    raise ProbeError("endpoint probe failed (" + "; ".join(errors) + ")")


# --- served-weight identity ---------------------------------------------------
# Probe the upstream vLLM server for its loaded model path and revision.
# LiteLLM aliases do not identify the upstream checkpoint.


@dataclass(frozen=True)
class WeightsProbe:
    url: str
    served: tuple[tuple[str, str], ...]  # (model id, on-disk root)
    matched_id: str | None
    matched_root: str | None
    revision_ok: bool | None  # None -> no revision was asserted
    detail: str
    serving: Mapping[str, Any] | None = None  # vLLM version + engine settings

    def as_manifest(self) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "probe_url": self.url,
            "served": [{"id": i, "root": r} for i, r in self.served],
            "matched_id": self.matched_id,
            "matched_root": self.matched_root,
            "revision_verified": self.revision_ok,
            "detail": self.detail,
        }
        if self.serving is not None:
            manifest["serving"] = dict(self.serving)
        return manifest


def _models_url(base_url: str) -> str:
    parsed = urlsplit(base_url.rstrip("/"))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ProbeError(f"invalid OpenAI base URL: {base_url}")
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parsed.scheme, parsed.netloc, path + "/models", "", ""))


def _server_url(base_url: str, path: str) -> str:
    """Build a server-root URL (/version, /metrics) from an OpenAI base URL."""
    parsed = urlsplit(base_url.rstrip("/"))
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _get_text(url: str, timeout: float) -> str | None:
    request = Request(url, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.read().decode(errors="replace")
    except (HTTPError, URLError, TimeoutError, OSError):
        return None


_CACHE_CONFIG = re.compile(r"^vllm:cache_config_info\{(?P<labels>.*)\}", re.M)
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"')

# Read behavior-relevant serving settings from the live vLLM endpoint.
_SERVING_KEYS = (
    "block_size",
    "cache_dtype",
    "calculate_kv_scales",
    "cpu_offload_gb",
    "enable_prefix_caching",
    "gpu_memory_utilization",
    "num_cpu_blocks",
    "num_gpu_blocks",
    "sliding_window",
    "swap_space_bytes",
)


def probe_serving_config(base_url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    """Record how the server behind ``base_url`` is actually configured.

    Never raises: a server that does not speak vLLM's /version or /metrics is
    not a contract violation, it just leaves these fields null. The point is to
    capture what is knowable, not to add a new way for a run to refuse to start.
    """
    serving: dict[str, Any] = {}
    version = _get_text(_server_url(base_url, "/version"), timeout)
    if version:
        try:
            serving["vllm_version"] = json.loads(version).get("version")
        except json.JSONDecodeError:
            serving["vllm_version"] = version.strip()[:64]
    metrics = _get_text(_server_url(base_url, "/metrics"), timeout)
    if metrics:
        match = _CACHE_CONFIG.search(metrics)
        if match:
            labels = dict(_LABEL.findall(match.group("labels")))
            serving["cache_config"] = {
                key: labels[key] for key in _SERVING_KEYS if key in labels
            }
    return serving


_LITELLM_PROVIDER_PREFIXES = ("openai/", "hosted_vllm/", "vllm/")


def served_name(model: str | None) -> str | None:
    """Remove the provider prefix while preserving the full served model name."""
    name = model or ""
    for prefix in _LITELLM_PROVIDER_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name or None


def probe_served_weights(
    base_url: str,
    *,
    model: str | None = None,
    revision: str | None = None,
    timeout: float = 10.0,
) -> WeightsProbe:
    """Ask an OpenAI-compatible server which weights it actually has loaded."""

    url = _models_url(base_url)
    request = Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310
            payload = json.loads(response.read().decode(errors="replace"))
    except HTTPError as exc:
        raise ProbeError(f"HTTP {exc.code} from {url}") from exc
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ProbeError(f"{url}: {exc}") from exc

    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ProbeError(f"{url} returned no model list")
    served = tuple(
        (str(e.get("id", "")), str(e.get("root") or ""))
        for e in entries
        if isinstance(e, Mapping)
    )
    if served and all(i == "*" for i, _ in served):
        return WeightsProbe(
            url, served, None, None, None,
            "endpoint is a LiteLLM proxy (model_list='*'); it exposes no "
            "upstream weight identity -- point --upstream-base-url at the vLLM",
        )

    # Accept "openai/<name>" as well as the bare served name.
    wanted = served_name(model)
    matched_id = matched_root = None
    if wanted:
        for ident, root in served:
            if ident == wanted:
                matched_id, matched_root = ident, root
                break
        if matched_id is None:
            raise ProbeError(
                f"{url} does not serve {wanted!r}; it serves "
                f"{[i for i, _ in served]}"
            )
    elif len(served) == 1:
        matched_id, matched_root = served[0]

    # max_model_len comes from the model list rather than /metrics, and it is
    # the one serving setting that can silently truncate a long conversation.
    serving = probe_serving_config(base_url, timeout=timeout)
    for entry in entries:
        if isinstance(entry, Mapping) and entry.get("id") == matched_id:
            if entry.get("max_model_len") is not None:
                serving["max_model_len"] = entry["max_model_len"]
            break

    revision_ok: bool | None = None
    detail = "ok"
    if revision:
        if not matched_root:
            revision_ok = False
            detail = f"server reported no on-disk root, cannot verify {revision[:12]}"
        else:
            revision_ok = revision in matched_root
            detail = (
                f"revision {revision[:12]} confirmed in served root"
                if revision_ok
                else (
                    f"ASSERTED revision {revision[:12]} is NOT in the served "
                    f"root {matched_root!r} -- the server is holding different "
                    "weights than this run claims"
                )
            )
    return WeightsProbe(
        url, served, matched_id, matched_root, revision_ok, detail, serving or None
    )


__all__ = [
    "ProbeError",
    "ProbeResult",
    "WeightsProbe",
    "probe_endpoint",
    "probe_served_weights",
    "probe_serving_config",
]
