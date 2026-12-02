"""Shared Harbor command construction for both evaluation scaffolds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

# The SDK's context/iteration errors can reach Harbor only as a non-zero
# process exit. That category needs diagnosis before any extra sampling.
# Retain Harbor's five default exclusions when supplying --retry-exclude:
# the CLI replaces the default set, rather than adding to it.
BUDGET_TERMINAL_RETRY_EXCLUSIONS = (
    "AgentTimeoutError",
    "VerifierTimeoutError",
    "RewardFileNotFoundError",
    "RewardFileEmptyError",
    "VerifierOutputParseError",
    "NonZeroAgentExitCodeError",
)


def get(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = config
    for key in keys:
        if not isinstance(value, Mapping):
            return default
        value = value.get(key)
        if value is None:
            return default
    return value


def encode_kwarg(value: Any) -> str:
    if isinstance(value, (dict, list, bool)) or value is None:
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def add_kwarg(args: list[str], name: str, value: Any) -> None:
    if value is not None:
        args.extend(("--ak", f"{name}={encode_kwarg(value)}"))


def add_env(args: list[str], name: str, value: Any) -> None:
    if value is not None:
        args.extend(("--ae", f"{name}={value}"))


def runtime_mount(config: Mapping[str, Any]) -> str:
    image = str(get(config, "runtime", "image"))
    target = str(get(config, "runtime", "root"))
    subpath = get(config, "runtime", "subpath")
    if not subpath:
        subpath = target.lstrip("/")
    mount = [
        {
            "type": "image",
            "source": image,
            "target": target,
            "read_only": True,
            "image": {"subpath": str(subpath).lstrip("/")},
        }
    ]
    return json.dumps(mount, separators=(",", ":"))


def build_common_args(
    config: Mapping[str, Any],
    *,
    jobs_dir: Path,
    harbor_bin: str,
) -> list[str]:
    run = get(config, "run", default={})
    args = [
        harbor_bin,
        "job",
        "start",
        "--path",
        str(get(config, "paths", "task_dir")),
        "--job-name",
        str(get(run, "job_name")),
        "--jobs-dir",
        str(jobs_dir),
        "--agent-import-path",
        str(get(config, "agent", "import_path")),
        "--model",
        str(get(run, "model")),
        "--mounts-json",
        runtime_mount(config),
        "--n-concurrent",
        str(get(run, "concurrency")),
        "--max-retries",
        str(get(run, "max_retries", default=0)),
    ]
    timeout_options = {
        "agent_timeout_multiplier": "--agent-timeout-multiplier",
        "agent_setup_timeout_multiplier": "--agent-setup-timeout-multiplier",
        "environment_build_timeout_multiplier": (
            "--environment-build-timeout-multiplier"
        ),
    }
    for config_name, option in timeout_options.items():
        value = get(run, config_name)
        if value is not None:
            args.extend((option, str(value)))

    for name in get(run, "retry_exclude_exceptions", default=[]):
        args.extend(("--retry-exclude", name))

    extra = get(run, "extra_harbor_args", default=[])
    if extra:
        if not isinstance(extra, list) or not all(
            isinstance(item, str) for item in extra
        ):
            raise ValueError("run.extra_harbor_args must be a list of argument strings")
        args.extend(extra)
    args.append("--yes")
    return args


def redacted_command(args: list[str]) -> list[str]:
    """Return a command safe for logs and manifests."""

    redacted: list[str] = []
    for arg in args:
        if arg.startswith(
            ("LLM_API_KEY=", "ANTHROPIC_API_KEY=", "ANTHROPIC_AUTH_TOKEN=")
        ):
            name = arg.split("=", 1)[0]
            redacted.append(f"{name}=<redacted>")
        elif any(
            marker in arg.upper()
            for marker in ("API_KEY=", "AUTH_TOKEN=", "PASSWORD=", "SECRET=")
        ):
            redacted.append("<redacted>")
        else:
            redacted.append(arg)
    return redacted


__all__ = [
    "add_env",
    "add_kwarg",
    "build_common_args",
    "encode_kwarg",
    "get",
    "redacted_command",
    "runtime_mount",
]
