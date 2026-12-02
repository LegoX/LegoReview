"""Shared OpenHands configuration validation and reproducibility manifests."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent / "config"

FRONTIER_OPENHANDS_IMPORT = (
    "benchmark_eval.martian_bench.runners.frontier_openhands:FrontierOpenHandsSDK"
)
FRONTIER_HTTP_TIMEOUT_SECONDS = 900

CANONICAL_LOCAL_VLLM_CONFIG_SHA256 = (
    "d8f093a8b753339f1a3bf144d0baf220861af14eca8c1221811a98641ba544cc"
)
# Review tasks use the rollout prompt and runtime.
CANONICAL_REVIEW_PROMPT_PATH = "templates/openhands_codereview/instruction.md"
CANONICAL_REVIEW_PROMPT_SHA256 = (
    "92402e17068a2a1ff2d38e3f66ee749961ecc008668554717ba244eff0ea6920"
)

TASK_DIR_PREFIX_SCHEMA = {"tasks_review": "review-json"}

CANONICAL_ROLLOUT_RUNTIME_IMAGE = "jierun/c-oh-sdk-1.33.0:v0.1"
TASK_DIR_PREFIX_IMAGE = {
    "tasks_review": CANONICAL_ROLLOUT_RUNTIME_IMAGE,
}
# Keep the mount path short enough for Docker image-mount directory names.
CANONICAL_ROLLOUT_RUNTIME_ROOT = "/opt/oh-sdk"


def task_dir_prefix(config: Mapping[str, Any]) -> str | None:
    """'tasks_review' from paths.task_dir, or None."""
    name = Path(str(_get(config, "paths", "task_dir") or "")).name
    for prefix in TASK_DIR_PREFIX_SCHEMA:
        if name.startswith(prefix):
            return prefix
    return None

# What a vLLM OpenAI server will actually accept for reasoning_effort. This is
# a server constraint, not a policy choice, and it moved between versions:
#
#   0.18.0   Literal["none","low","medium","high"]
#   0.27.1   Literal["none","minimal","low","medium","high","xhigh","max"]
#
# so the answer depends on which server the run is pointed at. A config may
# declare `deployment.vllm.version`; with none declared we assume the pinned
# 0.18 stack, which is the conservative direction -- a rejected config costs a
# one-line edit, an accepted one that the server 400s costs a whole job that
# still reports a clean 0.00%.
VLLM_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high"})
VLLM_REASONING_EFFORTS_0_27 = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def vllm_reasoning_efforts(version: str | None) -> frozenset[str]:
    """Efforts the named vLLM accepts; the 0.18 set when unknown."""
    if not version:
        return VLLM_REASONING_EFFORTS
    try:
        parts = tuple(int(p) for p in str(version).split(".")[:2])
    except ValueError:
        return VLLM_REASONING_EFFORTS
    return VLLM_REASONING_EFFORTS_0_27 if parts >= (0, 27) else VLLM_REASONING_EFFORTS


# Supported OpenHands default tools; release profiles include ThinkTool.
ALLOWED_DEFAULT_TOOLS: tuple[tuple[str, ...], ...] = (
    ("FinishTool", "ThinkTool"),
)
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}")
_SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|auth[_-]?token|access[_-]?token|secret|password|credential)",
    re.I,
)


class ConfigError(ValueError):
    """Raised when a Martian configuration violates the runner contract."""


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            default = match.group(3)
            current = os.environ.get(name)
            if current is not None:
                return current
            if default is not None:
                return default
            return match.group(0)

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return raw


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and recursively apply its ``extends`` entries."""

    requested = Path(path).expanduser()
    if not requested.is_absolute():
        requested = (Path.cwd() / requested).resolve()
    stack: list[Path] = []

    def load_one(config_path: Path) -> dict[str, Any]:
        config_path = config_path.resolve()
        if config_path in stack:
            cycle = " -> ".join(str(item) for item in (*stack, config_path))
            raise ConfigError(f"config extends cycle: {cycle}")
        stack.append(config_path)
        raw = _read_yaml(config_path)
        parent_ref = raw.pop("extends", None)
        result: dict[str, Any] = {}
        if parent_ref is not None:
            parents = parent_ref if isinstance(parent_ref, list) else [parent_ref]
            for parent in parents:
                if not isinstance(parent, str):
                    raise ConfigError(f"extends must contain file names: {config_path}")
                parent_path = Path(parent).expanduser()
                if not parent_path.is_absolute():
                    parent_path = config_path.parent / parent_path
                result = _deep_merge(result, load_one(parent_path))
        result = _deep_merge(result, raw)
        stack.pop()
        return result

    config = _expand_env(load_one(requested))
    config["_config_path"] = str(requested)
    config["_project_root"] = str(PROJECT_ROOT)
    paths = config.setdefault("paths", {})
    for name in ("task_dir", "dataset", "prompt"):
        value = paths.get(name)
        if value:
            candidate = Path(str(value)).expanduser()
            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate
            paths[name] = str(candidate.resolve())
    litellm = config.get("backend", {}).get("litellm", {})
    if isinstance(litellm, dict) and litellm.get("config"):
        backend_config = Path(str(litellm["config"])).expanduser()
        if not backend_config.is_absolute():
            backend_config = PROJECT_ROOT / backend_config
        litellm["config"] = str(backend_config.resolve())
    return config


def _get(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = config
    for key in keys:
        if not isinstance(current, Mapping):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def validate_config(
    config: Mapping[str, Any], *, check_paths: bool = False
) -> list[str]:
    """Return human-readable contract violations without side effects."""

    errors: list[str] = []
    scaffold = _get(config, "scaffold")
    if scaffold != "openhands":
        errors.append("scaffold must be 'openhands'")

    judge = _get(config, "judge")
    if not isinstance(judge, Mapping):
        errors.append("judge must be a mapping")
    else:
        runs = judge.get("runs")
        if runs != 1 or isinstance(runs, bool):
            errors.append(
                "judge.runs must be exactly 1; canonical Martian scoring uses "
                "one semantic-judge pass"
            )
        pairwise_audit = judge.get("pairwise_audit")
        if not isinstance(pairwise_audit, bool):
            errors.append("judge.pairwise_audit must be boolean")

    backend_type = _get(config, "backend", "type")
    request_extra_body = _get(config, "backend", "request_extra_body")
    if request_extra_body is not None and not isinstance(request_extra_body, Mapping):
        errors.append("backend.request_extra_body must be a mapping")
    if isinstance(request_extra_body, Mapping):
        chat_template_kwargs = request_extra_body.get("chat_template_kwargs")
        if chat_template_kwargs is not None and not isinstance(
            chat_template_kwargs, Mapping
        ):
            errors.append(
                "backend.request_extra_body.chat_template_kwargs must be a mapping"
            )
        elif isinstance(chat_template_kwargs, Mapping):
            enable_thinking = chat_template_kwargs.get("enable_thinking")
            if enable_thinking is not None and not isinstance(enable_thinking, bool):
                errors.append("chat_template_kwargs.enable_thinking must be boolean")
        if (
            scaffold == "openhands"
            and not _get(config, "run", "reasoning_effort")
            and "reasoning_effort" in request_extra_body
        ):
            errors.append(
                "OpenHands request_extra_body must not set reasoning_effort "
                "when run.reasoning_effort is omitted"
            )
    litellm_enabled = bool(_get(config, "backend", "litellm", "enabled", default=False))
    if scaffold == "openhands":
        if backend_type != "litellm":
            errors.append("OpenHands backend.type must be 'litellm'")
        if _get(config, "backend", "protocol") != "openai_chat_completions":
            errors.append("OpenHands protocol must be 'openai_chat_completions'")
        if not litellm_enabled:
            errors.append("OpenHands requires backend.litellm.enabled=true")
        agent_import = _get(config, "agent", "import_path")
        frontier_timeout = _get(config, "agent", "http_timeout_seconds")
        frontier_adapter = (
            _get(config, "deployment", "type") == "external_api"
            and agent_import == FRONTIER_OPENHANDS_IMPORT
            and frontier_timeout == FRONTIER_HTTP_TIMEOUT_SECONDS
        )
        if agent_import != (
            "harbor.agents.custom.openhands_sdk:CustomOpenHandsSDK"
        ) and not frontier_adapter:
            errors.append("OpenHands must use CustomOpenHandsSDK")
        if frontier_timeout is not None and not frontier_adapter:
            errors.append("HTTP timeout adapter is restricted to frontier API")
        iterations = _get(config, "run", "max_iterations")
        if (
            not isinstance(iterations, int)
            or isinstance(iterations, bool)
            or iterations <= 0
        ):
            errors.append("OpenHands run.max_iterations must be a positive integer")
        default_tools = _get(config, "agent", "include_default_tools")
        if default_tools not in (list(tools) for tools in ALLOWED_DEFAULT_TOOLS):
            errors.append(
                "OpenHands agent.include_default_tools must be one of "
                f"{[list(t) for t in ALLOWED_DEFAULT_TOOLS]}; got {default_tools!r}"
            )
        prefix = task_dir_prefix(config)
        required_output = _get(config, "agent", "required_output")
        if required_output is not None:
            # The rollout image has no guard and ignores REQUIRED_OUTPUT_*;
            # declaring one would record a contract the run never had.
            errors.append(
                "a tasks_review run has no output guard: set agent.required_output "
                "to null (the rollout image ignores it)"
            )
        expected_image = TASK_DIR_PREFIX_IMAGE.get(
            prefix or "", CANONICAL_ROLLOUT_RUNTIME_IMAGE
        )
        if not _get(config, "runtime", "allow_noncanonical_image") and (
            _get(config, "runtime", "image") != expected_image
        ):
            errors.append(
                f"OpenHands runtime.image must be {expected_image} "
                f"for a {prefix or 'review'} task set "
                "(set runtime.allow_noncanonical_image=true to override)"
            )
        if prefix == "tasks_review" and (
            _get(config, "runtime", "root") != CANONICAL_ROLLOUT_RUNTIME_ROOT
        ):
            errors.append(
                "a tasks_review run mounts the runtime at "
                f"{CANONICAL_ROLLOUT_RUNTIME_ROOT} (the rollout layout; longer "
                "targets overflow the image-mount directory name on Docker 29), "
                f"got {_get(config, 'runtime', 'root')!r}"
            )
        max_output = _get(config, "run", "max_output_tokens")
        if (
            not isinstance(max_output, int)
            or isinstance(max_output, bool)
            or max_output <= 0
        ):
            errors.append("OpenHands max_output_tokens must be a positive integer")
    auth_mode = _get(config, "run", "auth_mode", default="none")
    if auth_mode not in {"none", "auto", "x-api-key", "bearer"}:
        errors.append("run.auth_mode must be none, auto, x-api-key, or bearer")
    elif auth_mode in {"x-api-key", "bearer"} and not api_key(config):
        errors.append(f"run.auth_mode={auth_mode} requires an API key")

    # Concurrency is pinned because it is not a free parameter: this is an MoE
    # model under continuous batching, where the batch composition changes the
    # numerics. Three byte-identical requests at temperature 0 returned
    # 600/537/590 completion tokens. So a cell run at a different concurrency is
    # a different measurement, and silently allowing one would let it be pooled
    # with the rest.
    #
    # `run.nonstandard_reason` is the one way out, and it is a config key rather
    # than a CLI flag on purpose: it lands in the run manifest, which lands in
    # the score file, so a job run off-contract can never later be mistaken for
    # a standard cell. Use it for infrastructure work -- an adapter smoke that
    # has to share a server with a live eval -- never for a reported number.
    nonstandard = _get(config, "run", "nonstandard_reason")
    concurrency = _get(config, "run", "concurrency")
    shared_pool = _get(config, "run", "shared_pool")
    full_node_dp = (
        _get(config, "deployment", "type") != "external_api"
        and isinstance(shared_pool, dict)
        and shared_pool.get("routing") == "dp4-instance-sticky"
        and _get(config, "deployment", "gpu_ids") == list(range(8))
        and _get(config, "deployment", "vllm", "tensor_parallel_size") == 2
        and _get(config, "deployment", "vllm", "data_parallel_size") == 4
    )
    if shared_pool is not None:
        from .runners.mixed_pool import SMOKE_REASON, SMOKE_SCHEMA, SMOKE_SCOPE

        smoke = (
            shared_pool.get("smoke_population")
            if isinstance(shared_pool, dict) else None
        )
        smoke_valid = (
            isinstance(smoke, dict) and smoke.get("schema_version") == SMOKE_SCHEMA
            and smoke.get("scope") == SMOKE_SCOPE
            and smoke.get("repeat_ids") == [1]
            and 1 <= len(smoke.get("instance_ids", [])) <= 2
            and smoke.get("concurrency") == 1 and nonstandard == SMOKE_REASON
            and _get(config, "deployment", "type") == "external_api"
        )
        if smoke is not None and not smoke_valid:
            errors.append("Invalid explicit smoke population in shared_pool")
        allowed_capacity = (
            (1,) if smoke_valid else
            (4, 16, 32) if _get(config, "deployment", "type") == "external_api"
            else ((32,) if full_node_dp else (16,))
        )
        per_upstream = (
            shared_pool.get("per_upstream_concurrency")
            if isinstance(shared_pool, dict) else None
        )
        lanes = (
            shared_pool.get("upstreams", [])
            if isinstance(shared_pool, dict) else []
        )
        valid_pool = (
            isinstance(shared_pool, dict)
            and shared_pool.get("mode") == "mixed-slow-first"
            and shared_pool.get("routing") == (
                "dp4-instance-sticky" if full_node_dp else "single-upstream"
            )
            and isinstance(shared_pool.get("public_endpoint"), str)
            and shared_pool.get("public_endpoint")
            and per_upstream in allowed_capacity
            and isinstance(lanes, list)
            and len(lanes) in ((1, 2) if full_node_dp else (1,))
            and all(
                isinstance(lane, dict) and lane.get("capacity") == per_upstream
                and isinstance(lane.get("upstream_base_url"), str)
                and lane.get("upstream_base_url")
                for lane in lanes
            )
        )
        if valid_pool:
            valid_pool = (
                len({lane["upstream_base_url"] for lane in lanes}) == len(lanes)
                and concurrency == per_upstream * len(lanes)
                and not isinstance(concurrency, bool)
            )
        if not valid_pool:
            errors.append("shared_pool requires one upstream (local DP4: one or "
                          "two), fixed per-upstream slots, and matching concurrency")
    elif isinstance(nonstandard, str) and nonstandard.strip():
        if (
            not isinstance(concurrency, int)
            or isinstance(concurrency, bool)
            or concurrency <= 0
        ):
            errors.append("run.concurrency must be a positive integer")
    elif _get(config, "deployment", "type") == "external_api":
        if concurrency not in (4, 16, 32) or isinstance(concurrency, bool):
            errors.append("external_api concurrency must be 4, 16 or 32")
    elif concurrency != 16 or isinstance(concurrency, bool):
        errors.append(
            "run.concurrency must be exactly 16 (set run.nonstandard_reason to "
            "declare an off-contract run; it is recorded in the manifest)"
        )
    elif nonstandard is not None:
        errors.append("run.nonstandard_reason must be a non-empty string when set")
    temperature = _get(config, "run", "temperature")
    if temperature is not None:
        try:
            if not 0 <= float(temperature) <= 2:
                errors.append("run.temperature must be between 0 and 2")
        except (TypeError, ValueError):
            errors.append("run.temperature must be numeric")

    for field in ("job_name", "model", "base_url"):
        value = _get(config, "run", field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"run.{field} must be a non-empty string")
    retries = _get(config, "run", "max_retries", default=0)
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        errors.append("run.max_retries must be a non-negative integer")
    for field in (
        "agent_timeout_multiplier",
        "agent_setup_timeout_multiplier",
        "environment_build_timeout_multiplier",
    ):
        value = _get(config, "run", field)
        if value is not None:
            try:
                if float(value) <= 0:
                    errors.append(f"run.{field} must be positive")
            except (TypeError, ValueError):
                errors.append(f"run.{field} must be numeric")

    external_api = _get(config, "deployment", "type") == "external_api"
    if scaffold == "openhands":
        effort = _get(config, "run", "reasoning_effort")
        # Match reasoning_effort to the configured API or vLLM version.
        allowed = (
            {"none", "low", "medium", "high", "xhigh", "max"}
            if external_api else
            vllm_reasoning_efforts(_get(config, "deployment", "vllm", "version"))
        )
        if effort is not None and effort not in allowed:
            declared = _get(config, "deployment", "vllm", "version") or (
                "unset (assuming 0.18)"
            )
            errors.append(
                f"OpenHands reasoning_effort must be one of {sorted(allowed)} for "
                f"vLLM {declared} -- the server rejects anything else with a 400 "
                "on the first request"
            )
    if scaffold == "openhands" and auth_mode == "x-api-key":
        errors.append("OpenHands/LiteLLM supports none or bearer auth, not x-api-key")

    gpu_ids = _get(config, "deployment", "gpu_ids", default=[])
    if not external_api and (
        not isinstance(gpu_ids, list)
        or any(not isinstance(gpu, int) or isinstance(gpu, bool) for gpu in gpu_ids)
        or gpu_ids != (list(range(8)) if full_node_dp else [0, 1, 2, 3])
    ):
        errors.append("deployment.gpu_ids must be exactly [0, 1, 2, 3]")

    vllm = _get(config, "deployment", "vllm", default={})
    if external_api:
        if gpu_ids or vllm:
            errors.append("external_api must not claim local GPU or vLLM settings")
        model_id = _get(config, "deployment", "model_id")
        if model_id != str(_get(config, "run", "model")).removeprefix("openai/"):
            errors.append("external_api model_id must match run.model")
        if _get(config, "deployment", "weight_revision") is not None:
            errors.append("external_api must not claim a verified weight revision")
    elif not isinstance(vllm, Mapping):
        errors.append("deployment.vllm must be a mapping")
    else:
        tensor_parallel_size = vllm.get("tensor_parallel_size")
        if (
            tensor_parallel_size != (
                2 if full_node_dp or vllm.get("data_parallel_size") == 2 else 4
            )
            or isinstance(tensor_parallel_size, bool)
        ):
            errors.append("deployment.vllm.tensor_parallel_size must be exactly 4")
        forbidden = {
            "enable-prefix-caching",
            "enable_prefix_caching",
            "enable-chunked-prefill",
            "enable_chunked_prefill",
            "gdn-prefill-backend",
            "gdn_prefill_backend",
            "max-num-seqs",
            "max_num_seqs",
        }
        present = sorted(forbidden.intersection(vllm))
        if present:
            errors.append(
                "deployment.vllm must not set prefill/max_num_seqs options: "
                + ", ".join(present)
            )
        reasoning_parser = vllm.get("reasoning_parser")
        if reasoning_parser not in {None, "none", "qwen3"}:
            errors.append(
                "deployment.vllm.reasoning_parser must be 'none' (standard) or "
                "'qwen3' (reasoning-in-history arm) for this Qwen3.5 evaluation"
            )
        elif reasoning_parser == "qwen3":
            # With a reasoning parser the server returns reasoning separately;
            # it only reaches the next turn if the SDK sends it back.
            if not _get(config, "agent", "send_reasoning_content_models"):
                errors.append(
                    "deployment.vllm.reasoning_parser=qwen3 needs "
                    "agent.send_reasoning_content_models, or the reasoning is "
                    "dropped from the history entirely"
                )
            if task_dir_prefix(config) != "tasks_review":
                errors.append(
                    "deployment.vllm.reasoning_parser=qwen3 is only defined for "
                    "review tasks"
                )

    if check_paths:
        for key in ("task_dir", "dataset", "prompt"):
            path = _get(config, "paths", key)
            if not path or not Path(path).exists():
                errors.append(f"paths.{key} does not exist: {path}")
        if scaffold == "openhands":
            backend_config = _get(config, "backend", "litellm", "config")
            if not backend_config or not Path(str(backend_config)).is_file():
                errors.append(
                    f"backend.litellm.config does not exist: {backend_config}"
                )
            elif Path(str(backend_config)).name == "local_vllm.yaml":
                digest = hash_path(backend_config)
                if digest != CANONICAL_LOCAL_VLLM_CONFIG_SHA256:
                    errors.append(
                        "backend.litellm.config sha256 must match the 9/2 "
                        f"local_vllm.yaml pin {CANONICAL_LOCAL_VLLM_CONFIG_SHA256}"
                    )
            prompt = _get(config, "paths", "prompt")
            if prompt and str(prompt).replace("\\", "/").endswith(
                CANONICAL_REVIEW_PROMPT_PATH
            ):
                digest = hash_path(prompt)
                if digest != CANONICAL_REVIEW_PROMPT_SHA256:
                    errors.append(
                        "paths.prompt sha256 must match the "
                        f"{CANONICAL_REVIEW_PROMPT_PATH} pin "
                        f"{CANONICAL_REVIEW_PROMPT_SHA256} (the rollout template)"
                    )

    attempts = _get(config, "preflight", "attempts", default=1)
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts <= 0:
        errors.append("preflight.attempts must be a positive integer")

    return errors


def require_valid(config: Mapping[str, Any], *, check_paths: bool = False) -> None:
    errors = validate_config(config, check_paths=check_paths)
    if errors:
        raise ConfigError("invalid Martian config:\n- " + "\n- ".join(errors))


def host_endpoint(config: Mapping[str, Any]) -> str:
    return str(_get(config, "run", "base_url", default="")).rstrip("/")


def container_endpoint(config: Mapping[str, Any]) -> str:
    """Rewrite host loopback to Harbor's host gateway address."""

    from urllib.parse import urlsplit, urlunsplit

    raw = host_endpoint(config)
    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower()
    if host not in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}:
        return raw
    netloc = "host.docker.internal"
    if parsed.port is not None:
        netloc += f":{parsed.port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def api_key(config: Mapping[str, Any]) -> str | None:
    """Resolve a key without putting it into the config or manifest."""

    env_name = _get(config, "run", "api_key_env")
    if isinstance(env_name, str) and env_name:
        value = os.environ.get(env_name)
        if value:
            return value
    value = _get(config, "run", "api_key")
    return str(value) if value else None


def _hash_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_path(path: str | Path) -> str | None:
    """Hash a file or deterministic directory tree (names and contents)."""

    target = Path(path)
    if target.is_file():
        return _hash_file(target)
    if not target.is_dir():
        return None
    digest = hashlib.sha256()
    for child in sorted(p for p in target.rglob("*") if p.is_file()):
        relative = child.relative_to(target).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update((_hash_file(child) or "").encode())
    return digest.hexdigest()


def _redact(value: Any, key: str | None = None) -> Any:
    if key and _SENSITIVE_KEY.search(key):
        return "<redacted>"
    if isinstance(value, Mapping):
        return {str(k): _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        result: list[Any] = []
        for item in value:
            if isinstance(item, str) and _SENSITIVE_KEY.search(item):
                prefix, separator, _ = item.partition("=")
                if separator and _SENSITIVE_KEY.search(prefix):
                    # Keep the environment-variable/option name so a manifest
                    # remains auditable without retaining its credential.
                    result.append(f"{prefix}=<redacted>")
                else:
                    result.append("<redacted>")
            else:
                result.append(_redact(item))
        return result
    return value


def build_manifest(
    config: Mapping[str, Any],
    *,
    command: list[str],
    jobs_dir: str | Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build the auditable run manifest; secrets are redacted."""

    scaffold = str(_get(config, "scaffold"))
    prompt = _get(config, "paths", "prompt")
    dataset = _get(config, "paths", "dataset")
    tasks = _get(config, "paths", "task_dir")
    run = _get(config, "run", default={})
    backend = _get(config, "backend", default={})
    agent = _get(config, "agent", default={})
    runtime = _get(config, "runtime", default={})
    deployment = _get(config, "deployment", default={})
    backend_config = _get(backend, "litellm", "config")
    manifest: dict[str, Any] = {
        "manifest_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "scaffold": scaffold,
        "agent_import_path": _get(agent, "import_path"),
        "model": _get(run, "model"),
        "model_revision": _get(run, "model_revision", default=_get(run, "model")),
        # What the upstream server actually had loaded, when it was probed.
        # `model_revision` above is only what this run *claimed*; this field is
        # the only one that can contradict it.
        "served_weights": _get(run, "served_weights"),
        "endpoint": host_endpoint(config),
        "container_endpoint": container_endpoint(config),
        "protocol": _get(backend, "protocol", default=_get(backend, "type")),
        "auth_mode": _get(run, "auth_mode", default="none"),
        "requested_auth_mode": _get(
            run, "requested_auth_mode", default=_get(run, "auth_mode", default="none")
        ),
        "litellm_enabled": bool(_get(backend, "litellm", "enabled", default=False)),
        "backend": _redact(backend),
        "backend_config_sha256": hash_path(backend_config) if backend_config else None,
        "prompt_path": str(prompt) if prompt else None,
        "prompt_sha256": hash_path(prompt) if prompt else None,
        "task_dataset": str(dataset) if dataset else None,
        # Keep the legacy dataset hash while separately pinning the generated
        # Harbor tasks.  A dataset-only hash cannot detect Dockerfile or prompt
        # changes in an already-built task directory.
        "task_sha256": hash_path(dataset) if dataset else hash_path(tasks),
        "task_dataset_sha256": hash_path(dataset) if dataset else None,
        "task_dir_sha256": hash_path(tasks) if tasks else None,
        "task_dir": str(tasks) if tasks else None,
        "runtime_image": _get(runtime, "image"),
        "runtime_root": _get(runtime, "root"),
        "agent_version": _get(agent, "version"),
        "include_default_tools": _get(agent, "include_default_tools"),
        "required_output": _get(agent, "required_output"),
        "temperature": _get(run, "temperature"),
        "reasoning_effort": _get(run, "reasoning_effort"),
        "reasoning_parser": _get(deployment, "vllm", "reasoning_parser"),
        "request_extra_body": _redact(_get(backend, "request_extra_body")),
        "max_iterations": _get(run, "max_iterations"),
        "max_output_tokens": _get(run, "max_output_tokens"),
        "concurrency": _get(run, "concurrency"),
        "shared_pool": _redact(_get(run, "shared_pool")),
        # Non-null means this job was deliberately run off the pinned contract
        # and must never be pooled with standard cells. See validate_config.
        "nonstandard_reason": _get(run, "nonstandard_reason"),
        "max_retries": _get(run, "max_retries"),
        "retry_policy": _get(run, "retry_policy"),
        "retry_exclude_exceptions": _get(run, "retry_exclude_exceptions"),
        "timeouts": {
            key: _get(run, key)
            for key in (
                "agent_timeout_multiplier",
                "agent_setup_timeout_multiplier",
                "environment_build_timeout_multiplier",
            )
            if _get(run, key) is not None
        },
        "deployment": _redact(deployment),
        "judge": _redact(_get(config, "judge", default={})),
        "job_name": _get(run, "job_name"),
        "jobs_dir": str(Path(jobs_dir).expanduser()),
        "command": _redact(command),
    }
    if _get(agent, "http_timeout_seconds") is not None:
        manifest["timeouts"]["llm_http_timeout_seconds"] = _get(
            agent, "http_timeout_seconds"
        )
    return manifest


def write_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return destination


__all__ = [
    "ALLOWED_DEFAULT_TOOLS",
    "CONFIG_DIR",
    "PROJECT_ROOT",
    "ConfigError",
    "api_key",
    "build_manifest",
    "container_endpoint",
    "hash_path",
    "host_endpoint",
    "load_config",
    "require_valid",
    "validate_config",
    "write_manifest",
]
