"""Run benchmark tasks with the release OpenHands runtime."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..config import (
    CONFIG_DIR,
    PROJECT_ROOT,
    ConfigError,
    build_manifest,
    load_config,
    require_valid,
    write_manifest,
)
from ..scripts.verify_openhands_job import verify_openhands_job
from .common import BUDGET_TERMINAL_RETRY_EXCLUSIONS, redacted_command
from .openhands import build_openhands_args
from .preflight import ProbeError, probe_endpoint, probe_served_weights


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run benchmark tasks through OpenHands",
    )
    parser.add_argument("--config", type=Path, help="YAML profile")
    parser.add_argument(
        "--scaffold", choices=("openhands",), help="select profile"
    )
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--job-name")
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key", help=argparse.SUPPRESS)
    parser.add_argument("--api-key-env")
    parser.add_argument("--auth-mode", choices=("none", "auto", "x-api-key", "bearer"))
    parser.add_argument("--n-concurrent", type=int)
    parser.add_argument(
        "--nonstandard-reason",
        help=(
            "declare this job off-contract and say why. Required to run at a "
            "concurrency other than 16. Recorded in the run manifest and "
            "therefore in the score file, so the job can never be mistaken for "
            "a standard cell."
        ),
    )
    parser.add_argument("--max-retries", type=int)
    parser.add_argument(
        "--no-retry-budget-failures", action="store_true",
        help="Keep budget failures terminal; diagnose generic agent exits before "
        "manually recovering confirmed infrastructure failures.",
    )
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--agent-timeout-multiplier", type=float)
    parser.add_argument("--agent-setup-timeout-multiplier", type=float)
    parser.add_argument("--environment-build-timeout-multiplier", type=float)
    parser.add_argument("--runtime-image")
    parser.add_argument("--runtime-root")
    parser.add_argument("--openhands-version")
    parser.add_argument("--send-reasoning-content-models")
    parser.add_argument(
        "--include-default-tools",
        help="comma-separated SDK default tools, e.g. 'FinishTool,ThinkTool'. "
        "The train-aligned set is FinishTool,ThinkTool -- the rollouts that "
        "produced the SFT data declared both",
    )
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument(
        "--harbor-root", type=Path, default=PROJECT_ROOT / ".external/harbor"
    )
    parser.add_argument("--harbor-bin", default="harbor")
    parser.add_argument(
        "--harbor-arg",
        action="append",
        default=[],
        help="one additional non-agent Harbor argument (repeatable)",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--probe-timeout-sec", type=float)
    parser.add_argument("--probe-attempts", type=int)
    parser.add_argument(
        "--upstream-base-url",
        help="URL of the actual inference server (e.g. the vLLM behind the "
        "LiteLLM proxy). Probed for its loaded weights so --model-revision is "
        "recorded as verified rather than merely asserted.",
    )
    parser.add_argument(
        "--allow-weight-mismatch",
        action="store_true",
        help="Continue even if the upstream serves weights other than "
        "--model-revision. Off by default: a mismatch means the run would "
        "measure a different checkpoint than it records.",
    )
    parser.add_argument("--require-reasoning", action="store_true")
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-existing-job", action="store_true")
    parser.add_argument("--print-config", action="store_true")
    return parser


def _set(config: dict[str, Any], section: str, key: str, value: Any) -> None:
    if value is not None:
        config.setdefault(section, {})[key] = value


def _apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    _set(
        config,
        "paths",
        "task_dir",
        str(args.task_dir.resolve()) if args.task_dir else None,
    )
    for cli_name, key in (
        ("job_name", "job_name"),
        ("model", "model"),
        ("model_revision", "model_revision"),
        ("base_url", "base_url"),
        ("api_key", "api_key"),
        ("api_key_env", "api_key_env"),
        ("auth_mode", "auth_mode"),
        ("n_concurrent", "concurrency"),
        ("nonstandard_reason", "nonstandard_reason"),
        ("max_retries", "max_retries"),
        ("max_iterations", "max_iterations"),
        ("max_output_tokens", "max_output_tokens"),
        ("temperature", "temperature"),
        ("reasoning_effort", "reasoning_effort"),
        ("agent_timeout_multiplier", "agent_timeout_multiplier"),
        ("agent_setup_timeout_multiplier", "agent_setup_timeout_multiplier"),
        (
            "environment_build_timeout_multiplier",
            "environment_build_timeout_multiplier",
        ),
    ):
        _set(config, "run", key, getattr(args, cli_name))
    _set(config, "runtime", "image", args.runtime_image)
    _set(config, "runtime", "root", args.runtime_root)
    _set(config, "agent", "version", args.openhands_version)
    _set(
        config,
        "agent",
        "send_reasoning_content_models",
        args.send_reasoning_content_models,
    )
    if args.include_default_tools is not None:
        config.setdefault("agent", {})["include_default_tools"] = [
            name.strip()
            for name in args.include_default_tools.split(",") if name.strip()
        ]
    _set(config, "preflight", "probe_timeout_sec", args.probe_timeout_sec)
    _set(config, "preflight", "attempts", args.probe_attempts)
    if args.require_reasoning:
        config.setdefault("preflight", {})["require_reasoning"] = True

    extra = list(args.harbor_arg)
    if args.no_retry_budget_failures:
        if config.get("scaffold") != "openhands":
            raise ConfigError("--no-retry-budget-failures requires OpenHands")
        if any(item.split("=", 1)[0] in {
            "--retry-exclude", "--retry-include", "--max-retries",
        } for item in extra):
            raise ConfigError("Extra Harbor args may not override the retry policy")
        config.setdefault("run", {}).update(
            retry_policy="budget-terminal",
            retry_exclude_exceptions=list(BUDGET_TERMINAL_RETRY_EXCLUSIONS),
        )
    reserved = {
        "--ak",
        "--agent-kwarg",
        "--ae",
        "--agent-env",
        "--agent-import-path",
        "--model",
        "--mounts-json",
        "--path",
        "--job-name",
        "--jobs-dir",
    }
    if any(item in reserved for item in extra):
        raise ConfigError(
            "extra Harbor args may not override task, model, agent, env, or runtime"
        )
    if extra:
        config.setdefault("run", {})["extra_harbor_args"] = extra


def _select_config(args: argparse.Namespace) -> Path:
    if args.config:
        return args.config
    if args.scaffold == "openhands":
        return CONFIG_DIR / "openhands.yaml"
    return CONFIG_DIR / "default.yaml"


def _default_jobs_dir(config: dict[str, Any], cli_value: Path | None) -> Path:
    if cli_value:
        return cli_value.expanduser().resolve()
    configured = config.get("paths", {}).get("jobs_dir")
    if configured:
        return Path(configured).expanduser().resolve()
    env_value = os.environ.get("MARTIAN_JOBS_DIR") or os.environ.get("JOBS_DIR")
    return Path(
        env_value or PROJECT_ROOT / "benchmark_eval/martian_bench/results/harbor_jobs"
    ).expanduser().resolve()


def _validate_runtime_paths(
    config: dict[str, Any],
    *,
    jobs_dir: Path,
    harbor_root: Path,
    allow_existing: bool,
) -> None:
    require_valid(config, check_paths=True)
    if not (harbor_root / "src/harbor").is_dir():
        raise ConfigError(f"Harbor source not found under {harbor_root}")
    job_path = jobs_dir / str(config["run"]["job_name"])
    if job_path.exists() and not allow_existing:
        raise ConfigError(
            f"job directory already exists: {job_path} (use a new name or "
            "--allow-existing-job explicitly)"
        )


def _resolved_no_probe_auth(config: dict[str, Any]) -> str:
    requested = str(config["run"].get("auth_mode", "none"))
    if requested != "auto":
        return requested
    env_name = config["run"].get("api_key_env")
    has_key = bool(config["run"].get("api_key")) or bool(
        env_name and os.environ.get(str(env_name))
    )
    if not has_key:
        return "none"
    return "bearer" if config.get("scaffold") == "openhands" else "x-api-key"


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(_select_config(args))
        if args.scaffold and config.get("scaffold") != args.scaffold:
            raise ConfigError(
                f"--scaffold {args.scaffold} conflicts with config scaffold "
                f"{config.get('scaffold')}"
            )
        _apply_overrides(config, args)
        jobs_dir = _default_jobs_dir(config, args.jobs_dir)
        harbor_root = args.harbor_root.expanduser().resolve()
        _validate_runtime_paths(
            config,
            jobs_dir=jobs_dir,
            harbor_root=harbor_root,
            allow_existing=args.allow_existing_job,
        )

        requested_auth = config["run"].get("auth_mode", "none")
        if (
            not args.dry_run
            and not args.no_probe
            and config.get("preflight", {}).get("probe", True)
        ):
            result = probe_endpoint(config)
            config["run"]["auth_mode"] = result.auth_mode
            print(
                f"[preflight] ok protocol={config['backend']['protocol']} "
                f"auth={result.auth_mode} tool_call={int(result.tool_call)} "
                f"url={result.url}",
                file=sys.stderr,
            )
        else:
            config["run"]["auth_mode"] = _resolved_no_probe_auth(config)
            reason = "dry-run" if args.dry_run else "disabled"
            print(f"[preflight] endpoint probe skipped ({reason})", file=sys.stderr)
        config["run"]["requested_auth_mode"] = requested_auth

        # Turn the asserted --model-revision into a verified one by asking the
        # upstream server what it actually has loaded. Skipped silently when no
        # upstream is given, so existing call sites keep working.
        if args.upstream_base_url and not args.dry_run:
            weights = probe_served_weights(
                args.upstream_base_url,
                model=config["run"].get("model"),
                revision=config["run"].get("model_revision"),
            )
            config["run"]["served_weights"] = weights.as_manifest()
            print(
                f"[preflight] weights id={weights.matched_id} "
                f"root={weights.matched_root} verified={weights.revision_ok}",
                file=sys.stderr,
            )
            if weights.revision_ok is False and not args.allow_weight_mismatch:
                raise ProbeError(
                    weights.detail + " (pass --allow-weight-mismatch to override)"
                )

        jobs_dir.mkdir(parents=True, exist_ok=True)
        command = build_openhands_args(
            config, jobs_dir=jobs_dir, harbor_bin=args.harbor_bin
        )
        safe_command = redacted_command(command)
        manifest = build_manifest(
            config,
            command=safe_command,
            jobs_dir=jobs_dir,
            dry_run=args.dry_run,
        )
        default_manifest = (
            jobs_dir / "manifests" / (f"{config['run']['job_name']}.run.json")
        )
        manifest_path = write_manifest(manifest, args.manifest or default_manifest)

        print(
            f"[run] scaffold={config['scaffold']} job={config['run']['job_name']} "
            f"model={config['run']['model']} "
            f"concurrency={config['run']['concurrency']}",
            file=sys.stderr,
        )
        print(f"[run] tasks={config['paths']['task_dir']}", file=sys.stderr)
        print(f"[run] jobs={jobs_dir} manifest={manifest_path}", file=sys.stderr)
        print(f"[run] command={shlex.join(safe_command)}", file=sys.stderr)
        if args.print_config:
            printable = json.loads(json.dumps(config))
            if printable.get("run", {}).get("api_key"):
                printable["run"]["api_key"] = "<redacted>"
            print(json.dumps(printable, ensure_ascii=False, indent=2))
        if args.dry_run:
            return 0

        executable = command[0]
        if not Path(executable).is_file() and shutil.which(executable) is None:
            raise ConfigError(f"Harbor executable not found: {executable}")
        child_env = os.environ.copy()
        harbor_src = str(harbor_root / "src")
        child_env["PYTHONPATH"] = harbor_src + (
            os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else ""
        )
        completed = subprocess.run(command, cwd=harbor_root, env=child_env, check=False)
        job_dir = jobs_dir / str(config["run"]["job_name"])
        job_manifest = job_dir / "run_manifest.json"
        if job_manifest.parent.is_dir():
            write_manifest(manifest, job_manifest)
        if config["scaffold"] == "openhands" and job_dir.is_dir():
            report = verify_openhands_job(job_dir)
            print(
                f"[verify] trials={report['n_trials']} "
                f"guard={report['n_guard_alive']} "
                f"ok={int(report['ok'])}",
                file=sys.stderr,
            )
            for error in report["errors"]:
                print(f"[verify] {error}", file=sys.stderr)
            if not report["ok"] and completed.returncode == 0:
                return 2
        return completed.returncode
    except (ConfigError, ProbeError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
