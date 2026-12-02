"""OpenHands SDK → LiteLLM → OpenAI Chat Completions runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..config import api_key, container_endpoint
from .common import add_env, add_kwarg, build_common_args, get


def build_openhands_args(
    config: Mapping[str, Any],
    *,
    jobs_dir: Path,
    harbor_bin: str = "harbor",
) -> list[str]:
    """Build the Harbor argv for ``CustomOpenHandsSDK``."""

    args = build_common_args(config, jobs_dir=jobs_dir, harbor_bin=harbor_bin)
    # Insert scaffold-specific arguments before --yes for readable dry-runs.
    args.pop()
    run = get(config, "run", default={})
    agent = get(config, "agent", default={})
    runtime_root = str(get(config, "runtime", "root"))

    add_kwarg(args, "version", get(agent, "version"))
    add_kwarg(args, "temperature", get(run, "temperature"))
    add_kwarg(args, "reasoning_effort", get(run, "reasoning_effort"))
    add_kwarg(args, "max_iterations", get(run, "max_iterations"))
    add_kwarg(
        args,
        "send_reasoning_content_models",
        get(agent, "send_reasoning_content_models"),
    )
    add_kwarg(args, "include_default_tools", get(agent, "include_default_tools"))
    add_kwarg(args, "load_skills", get(agent, "load_skills"))

    # The OpenHands SDK requires LLM_API_KEY to be non-empty even when the
    # local LiteLLM endpoint is unauthenticated.  "unused" is only an SDK
    # placeholder; preflight sends no Authorization header in auth_mode=none.
    credential = (
        api_key(config) if get(run, "auth_mode", default="none") == "bearer" else None
    )
    add_env(args, "LLM_API_KEY", credential or "unused")
    add_env(args, "LLM_BASE_URL", container_endpoint(config))
    if get(run, "temperature") is not None:
        # The release runtime reads temperature from its environment.
        add_env(args, "LLM_TEMPERATURE", get(run, "temperature"))
    add_env(args, "CUSTOM_AGENT_RUNTIME_ROOT", runtime_root)
    add_env(args, "CUSTOM_AGENT_PYTHON", f"{runtime_root.rstrip('/')}/bin/python")

    send_reasoning = get(agent, "send_reasoning_content_models")
    if send_reasoning:
        # Preserve reasoning content when replaying earlier assistant turns.
        add_env(
            args,
            "SEND_REASONING_CONTENT_MODELS",
            json.dumps(list(send_reasoning), separators=(",", ":")),
        )
    include_default_tools = get(agent, "include_default_tools")
    if include_default_tools:
        add_env(
            args,
            "INCLUDE_DEFAULT_TOOLS",
            json.dumps(include_default_tools, separators=(",", ":")),
        )

    configured_extra = get(config, "backend", "request_extra_body")
    extra_body = dict(configured_extra) if isinstance(configured_extra, Mapping) else {}
    if get(run, "reasoning_effort"):
        # The release runtime forwards request options through LITELLM_EXTRA_BODY.
        extra_body.setdefault("reasoning_effort", get(run, "reasoning_effort"))
    if get(run, "max_output_tokens") is not None:
        extra_body.setdefault("max_tokens", get(run, "max_output_tokens"))
    if extra_body:
        add_env(
            args,
            "LITELLM_EXTRA_BODY",
            json.dumps(extra_body, separators=(",", ":")),
        )
    if not get(run, "reasoning_effort"):
        # CustomOpenHandsSDK defaults reasoning_effort to "max" when --ak is
        # omitted. Harbor applies --ae last, so an empty value clears that
        # default and keeps the 9/2 Qwen contract: enable_thinking only.
        add_env(args, "LLM_REASONING_EFFORT", "")
    args.append("--yes")
    return args


__all__ = ["build_openhands_args"]
