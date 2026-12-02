"""Hash-bound continuation after confirmed infra failure or authorized pause."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .mixed_pool import digest


def _file_digest(path):
    """Hash large trajectory evidence without loading it all into memory."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _bound_json(evidence):
    path = Path(evidence["path"])
    if _file_digest(path) != evidence["sha256"]:
        raise ValueError("Authentication incident evidence changed")
    return json.loads(path.read_text())


def _api_timeout_authorization(plan, args, state):
    authorization = _bound_json(plan["authorization"])
    if (
        authorization.get("kind") != "user_authorized_frontier_api_timeout_retry"
        or args.prefix not in authorization.get("allowed_prefixes", [])
        or args.prefix in authorization.get("paused_prefixes", [])
        or authorization.get("benchmarks") != args.benchmarks
        or authorization.get("preserve_valid_reviews") is not True
        or state.get("upstream_type") != "external_api"
        or state.get("status") != "complete"
        or state.get("model") != args.model
        or state.get("concurrency") != args.concurrency
        or state.get("user_pause")
        or plan.get("api_sampling_override", {})
        != authorization.get("api_sampling_override", {})
    ):
        raise ValueError("API timeout retry requires completed frontier authorization")
    return authorization


def _api_timeout_retry(entry, trial, result, model, authorization):
    """Explicit frontier-only infra retry; existing outputs remain immutable."""
    required = {
        "config.json", "result.json", "agent/openhands_sdk.txt",
        "agent/litellm-trajectory.jsonl",
    }
    bound = entry["sha256"]
    audit = _bound_json(entry["review_audit"])
    if (
        not required <= bound.keys()
        or audit.get("schema_version") != 1
        or audit.get("trial") != str(trial.resolve())
        or audit.get("recoverable_review_candidates") != 0
        or audit.get("disposition") != "retry_confirmed_api_infra"
        or any(audit.get("sources_sha256", {}).get(k) != v
               for k, v in bound.items())
    ):
        raise ValueError("API timeout retry requires source-bound review audit")
    for name in ("verifier/review.json", "verifier/review.raw.json"):
        path = trial / name
        if path.exists() and path.read_text().strip() not in ("", "{}", "null"):
            raise ValueError("Existing review must be preserved before API retry")
    with (trial / "agent/openhands_sdk.txt").open("rb") as handle:
        handle.seek(max(0, handle.seek(0, 2) - 65536))
        tail = handle.read().decode(errors="replace")
    if any(marker in " ".join(tail.split()) for marker in (
        "iterations limit (500)", "Stuck pattern detected.",
        "ContextWindowExceededError", "LLMContextWindowExceedError",
    )):
        raise ValueError("Cannot retry a model or token-budget terminal outcome")
    info = (result or {}).get("exception_info") or {}
    kind = info.get("exception_type")
    if kind == "NonZeroAgentExitCodeError":
        terminal = [line for line in tail.splitlines() if line.startswith(
            "openhands.sdk.conversation.exceptions.ConversationRunError:"
        )]
        if (
            not terminal
            or not any(
                marker in terminal[-1] for marker in (
                    "litellm.Timeout:", "litellm.BadGatewayError:",
                    "litellm.APIConnectionError:",
                )
            )
            or "Command failed (exit 1):" not in info.get("exception_message", "")
        ):
            raise ValueError("Nonzero exit lacks terminal API transport evidence")
    elif kind == "AgentTimeoutError":
        if not authorization.get("allow_agent_timeout_with_api_failure_evidence"):
            raise ValueError("Agent timeout API exception was not authorized")
        timing = result["agent_execution"]
        start = datetime.fromisoformat(timing["started_at"])
        end = datetime.fromisoformat(timing["finished_at"])
        failures = 0
        with (trial / "agent/litellm-trajectory.jsonl").open() as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("success") is not False:
                    continue
                timestamp = datetime.fromisoformat(record["timestamp"])
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
                error = record.get("failure") or {}
                request_model = (record.get("request_body") or {}).get("model")
                if (
                    request_model in (model, "openai/" + model)
                    and start <= timestamp <= end
                    and error.get("status_code") in (408, 429, 500, 502, 503, 504)
                ):
                    failures += 1
        if not failures:
            raise ValueError("Agent timeout lacks API failures inside its budget")
    else:
        raise ValueError("Cannot retry a completed or other terminal outcome")


def _user_pause(plan, args, state):
    authorization = _bound_json(plan["authorization"])
    api_pause = authorization.get("kind") == "user_authorized_api_pause_resume"
    if api_pause:
        from .mixed import api_connection

        route = authorization.get("api_route") or {}
        old_upstreams = state.get("upstreams") or []
        concurrency_change = authorization.get("concurrency_change")
        authorized_capacity = (
            concurrency_change is None
            and state.get("concurrency") == args.concurrency
        ) or (
            concurrency_change == {
                "from": state.get("concurrency"), "to": args.concurrency,
            }
            and args.concurrency in (4, 16, 32)
        )
        if (
            state.get("upstream_type") != "external_api"
            or not getattr(args, "api_base_url_env", None)
            or not authorized_capacity
            or len(old_upstreams) != 1
            or route.get("old_base_url") != old_upstreams[0]["upstream_base_url"]
            or route.get("new_base_url") != api_connection(args)[0]
            or route.get("logical_model") != args.model
            or route.get("upstream_model") != (
                getattr(args, "api_upstream_model", None) or args.model
            )
        ):
            raise ValueError("API pause resume route differs from authorization")
    if (
        (not api_pause and authorization.get("kind")
         != "user_authorized_resume_original_template")
        or args.prefix not in authorization.get("allowed_prefixes", [])
        or authorization.get("benchmarks") != args.benchmarks
        or (not api_pause and authorization.get("generation_template_policy")
            != "qwen35-checkpoint-default")
        or authorization.get("preserve_terminal_results") is not True
        or authorization.get("restart_only_user_interrupted") is not True
        or state.get("status") != "failed_requires_inspection"
        or state.get("model") != args.model
    ):
        raise ValueError("Continuation requires the matching user pause authorization")
    if plan.get("resume_startup_failure"):
        previous = _bound_json(plan["previous_resume_plan"])
        recovery = state.get("recovery") or {}
        if (
            recovery.get("plan_sha256") != plan["previous_resume_plan"]["sha256"]
            or previous.get("authorization") != plan["authorization"]
            or previous.get("prefix") != args.prefix
            or previous.get("model") != args.model
            or "Harbor worker failed:" not in state.get("error", "")
        ):
            raise ValueError("Resume startup failure is not bound to the prior plan")
        logs = plan.get("worker_failure_logs", [])
        if not logs:
            raise ValueError("Resume startup failure lacks worker evidence")
        for evidence in logs:
            path = Path(evidence["path"])
            if _file_digest(path) != evidence["sha256"]:
                raise ValueError("Resume worker evidence changed")
            text = path.read_text()
            if (
                "_init_remaining_trial_configs" not in text
                or not text.rstrip().endswith(
                    "ValueError: list.remove(x): x not in list"
                )
            ):
                raise ValueError(
                    "Worker did not fail at the known pre-trial path check"
                )
        before = {(e["job"], e["task"]): e for e in previous["executions"]}
        for entry in plan["executions"]:
            original = before.get((entry["job"], entry["task"]))
            if original is None or entry["action"] not in {"retain", "pending"}:
                raise ValueError("Startup recovery cannot restart inference")
            if original["action"] == "retain":
                if entry != original:
                    raise ValueError("Startup recovery changed a retained result")
            elif entry["action"] != "pending":
                raise ValueError("Startup recovery expected an unstarted identity")
        return set()
    if "controller termination requested" not in state.get("error", ""):
        raise ValueError("Continuation requires a recorded controller pause")
    stopped = _bound_json(plan["incident"])
    matches = [r for r in stopped.get("stopped", []) if (
        r.get("prefix") == args.prefix and r.get("pid") == state["controller_pid"]
        and r.get("signal") == "SIGTERM"
    )]
    if len(matches) != 1:
        raise ValueError("User pause controller identity differs")
    evidence = plan["database_before_pause"]
    path = Path(evidence["path"])
    if _file_digest(path) != evidence["sha256"]:
        raise ValueError("Pre-pause database changed")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        return set(db.execute(
            "SELECT job,task FROM executions WHERE state='running'"
        ))


def _paused_restart(entry, trial, result, interrupted, model):
    kind = (
        (result.get("exception_info") or {}).get("exception_type") if result else None
    )
    if kind not in (None, "CancelledError") or result and kind is None:
        raise ValueError("Cannot resume a terminal model outcome")
    # Reuse the source-bound no-review check. A user pause is not an infra error.
    _auth_retry(entry, trial, result, interrupted, model)
    sdk = trial / "agent/openhands_sdk.txt"
    if sdk.exists():
        with sdk.open("rb") as handle:
            handle.seek(max(0, sdk.stat().st_size - 65536))
            tail = " ".join(handle.read().decode(errors="replace").split())
        if any(marker in tail for marker in (
            "iterations limit (500)", "Stuck pattern detected.",
            "Agent completed.", "ContextWindowExceededError",
            "LLMContextWindowExceedError", "AgentTimeoutError",
        )):
            raise ValueError("Cannot resume a terminal SDK outcome")


def _auth_incident(plan, args, state):
    incident = _bound_json(plan["incident"])
    if (
        incident.get("schema_version") != 1
        or incident.get("kind") != "api_authentication_failure"
        or state.get("upstream_type") != "external_api"
        or state.get("status") != "failed_requires_inspection"
        or state.get("model") != args.model
        or state.get("concurrency") != args.concurrency
    ):
        raise ValueError("Recovery requires the matching authentication incident")
    probe = _bound_json(incident["probe"])
    if not any(p.get("http_status") == 401 for p in probe.get("probes", [])):
        raise ValueError("Authentication incident lacks a verified HTTP 401")
    stopped = _bound_json(incident["stop_receipt"])
    matches = [x for x in stopped["controllers"] if (
        x["prefix"] == args.prefix and x["pid"] == state["controller_pid"]
        and x["pool_admission"] == "stopped"
    )]
    models = [x for x in incident["models"] if x["prefix"] == args.prefix]
    if len(matches) != 1 or len(models) != 1:
        raise ValueError("Authentication incident controller identity differs")
    before = _bound_json(models[0]["status_before"])
    if any(before.get(k) != state.get(k) for k in (
        "prefix", "model", "controller_pid", "concurrency", "upstream_type",
    )):
        raise ValueError("Authentication incident predecessor identity differs")
    evidence = models[0]["database_before"]
    path = Path(evidence["path"])
    if _file_digest(path) != evidence["sha256"]:
        raise ValueError("Authentication incident database evidence changed")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        return set(db.execute(
            "SELECT job,task FROM executions WHERE state='running'"
        ))


def _last_trajectory_record(path):
    # Refuse unknown/truncated evidence rather than treating it as an infra error.
    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        span = min(size, 65536)
        while span:
            handle.seek(size - span)
            lines = handle.read().splitlines()
            if len(lines) > 1 or span == size:
                return json.loads(lines[-1])
            if span >= 64 * 1024 * 1024:
                break
            span = min(size, span * 2)
    raise ValueError("Missing or oversized final authentication evidence")


def terminal_sdk_auth_failure(tail, model):
    """The SDK can receive a 401 after the proxy's last persisted JSONL record."""
    prefix = (
        "openhands.sdk.conversation.exceptions.ConversationRunError: "
        "Conversation run failed for id="
    )
    lines = [line for line in tail.splitlines() if line.startswith(prefix)]
    if not lines:
        return False
    line = lines[-1]
    if (
        "litellm.AuthenticationError:" not in line
        or not re.search(
            r"Received Model Group=" + re.escape(model) + r"(?:\s|$)", line,
        )
    ):
        return False
    start = line.find('{"error":')
    if start < 0:
        return False
    try:
        payload, _ = json.JSONDecoder().raw_decode(line[start:])
    except json.JSONDecodeError:
        return False
    error = payload.get("error") or {}
    return (
        error.get("type") == "new_api_error"
        and error.get("message", "").startswith("Invalid token (request id:")
    )


def _auth_retry(entry, trial, result, interrupted, model):
    bound = entry["sha256"]
    kind = (
        (result.get("exception_info") or {}).get("exception_type") if result else None
    )
    required = {"config.json"}
    optional = {
        "result.json", "agent/openhands_sdk.txt", "agent/litellm-trajectory.jsonl",
    }
    absent = {name for name in optional if not (trial / name).exists()}
    required.update(optional - absent)
    if kind == "NonZeroAgentExitCodeError" and absent:
        raise ValueError("Authentication retry lacks terminal SDK/trajectory evidence")
    if not required <= bound.keys():
        raise ValueError("Authentication retry lacks hash-bound trial evidence")
    audit = _bound_json(entry["review_audit"])
    if (
        audit.get("schema_version") != 1
        or audit.get("trial") != str(trial.resolve())
        or audit.get("review_write_candidates") != 0
        or set(audit.get("absent_sources", [])) != absent
        or any(audit.get("sources_sha256", {}).get(k) != bound[k] for k in required)
    ):
        raise ValueError("Authentication retry requires the bound no-review audit")
    for name in ("verifier/review.json", "verifier/review.raw.json"):
        path = trial / name
        if path.exists() and path.read_text().strip() not in ("", "{}", "null"):
            raise ValueError("Existing review must be inspected before any retry")
    sdk = trial / "agent/openhands_sdk.txt"
    tail = ""
    if sdk.exists():
        with sdk.open("rb") as handle:
            handle.seek(max(0, sdk.stat().st_size - 65536))
            tail = handle.read().decode(errors="replace")
    if kind == "NonZeroAgentExitCodeError":
        try:
            last = _last_trajectory_record(trial / "agent/litellm-trajectory.jsonl")
        except ValueError:
            last = {}
        failure = last.get("failure") or {}
        auth_position = tail.rfind(
            "\nopenhands.sdk.llm.exceptions.types.LLMAuthenticationError:"
        )
        terminal_lines = [line for line in tail.splitlines() if line.startswith(
            "openhands.sdk.conversation.exceptions.ConversationRunError:"
        )]
        if (
            not (
                last.get("success") is False
                and failure.get("status_code") == 401
                and (last.get("response_body") or {}).get("model") == model
                or terminal_sdk_auth_failure(tail, model)
            )
            or auth_position < 0
            or not terminal_lines
            or "litellm.AuthenticationError:" not in terminal_lines[-1]
            or not any(message in tail[auth_position:] for message in (
                "Invalid token",
                "Upstream authentication failed; evaluation pool stopped",
            ))
            or "\nAgent Action " in tail[auth_position:]
            or "Command failed (exit 1):" not in result["exception_info"].get(
                "exception_message", ""
            )
        ):
            raise ValueError("Cannot retry nonzero exit without terminal auth evidence")
    elif (result is None or kind == "CancelledError") and (
        entry["job"], entry["task"]
    ) in interrupted:
        if re.search(
            r"(?m)^[\w.]*?(?:ContextWindowExceededError|LLMContextWindowExceedError|"
            r"AgentTimeoutError|MaxIterationsError):|Maximum number of iterations",
            tail,
        ):
            raise ValueError("Cannot retry a budget-terminal interrupted trial")
    else:
        raise ValueError("Cannot retry a completed or budget-terminal trial")


def _worker_failure_incident(plan, args, state):
    """Bind an explicit recovery to a stopped worker's filesystem failure."""
    incident = _bound_json(plan["incident"])
    if (
        incident.get("kind") not in {
            "harbor_worker_filesystem_failure", "harbor_worker_empty_job_result",
        }
        or incident.get("prefix") != args.prefix
        or incident.get("controller_pid") != state["controller_pid"]
        or state.get("status") != "failed_requires_inspection"
        or state.get("model") != args.model
        or state.get("concurrency") != args.concurrency
        or not state.get("error", "").startswith("RuntimeError: Harbor worker failed:")
    ):
        raise ValueError("Worker recovery requires the matching stopped incident")
    evidence = incident["worker_log"]
    log = Path(evidence["path"])
    if _file_digest(log) != evidence["sha256"]:
        raise ValueError("Worker failure log changed")
    text = log.read_text()
    markers = (
        ("JobResult.model_validate_json", "Invalid JSON: EOF",
         "input_value=''", "input_type=str")
        if incident["kind"] == "harbor_worker_empty_job_result" else
        ("ExceptionGroup: unhandled errors in a TaskGroup",
         "PermissionError: [Errno 1] Operation not permitted:",
         "self._trial_paths.mkdir()", args.prefix)
    )
    if args.prefix not in log.name or not all(m in text for m in markers):
        raise ValueError("Worker incident lacks the audited filesystem exception")
    if incident["kind"] == "harbor_worker_empty_job_result":
        empty = incident["empty_job_result_archive"]
        artifact = Path(empty["path"])
        if _file_digest(artifact) != empty["sha256"] or artifact.stat().st_size:
            raise ValueError("Truncated job metadata must preserve its empty source")


def _environment_start_retry(entry, trial, result):
    """A Docker name conflict before agent setup is an infrastructure failure."""
    info = (result or {}).get("exception_info") or {}
    if (
        info.get("exception_type") != "RuntimeError"
        or "Conflict. The container name" not in info.get("exception_message", "")
        or (result or {}).get("agent_execution")
        or (trial / "agent/openhands_sdk.txt").exists()
        or (trial / "agent/litellm-trajectory.jsonl").exists()
    ):
        raise ValueError("Environment retry requires a pre-agent Docker conflict")
    for name in ("verifier/review.json", "verifier/review.raw.json"):
        if (trial / name).exists() and (trial / name).read_text().strip() not in (
            "", "{}", "null",
        ):
            raise ValueError("Environment retry cannot discard a review")
    if not {"config.json", "result.json"} <= entry["sha256"].keys():
        raise ValueError("Environment retry lacks bound native evidence")


def validate_plan(path, args, rows):
    """Read-only validation; terminal model failures cannot be resampled."""
    from .mixed import api_sampling_override, pid_alive

    plan = json.loads(path.read_text())
    if plan.get("api_sampling_override", {}) != api_sampling_override(args):
        raise ValueError("Recovery sampling override differs from bound plan")
    disk_full = plan.get("reason") == "controller_disk_full"
    auth_failure = plan.get("reason") == "controller_api_auth_failure"
    user_pause = plan.get("reason") == "controller_user_pause"
    api_timeout = plan.get("reason") == "completed_frontier_api_timeout"
    worker_failure = plan.get("reason") == "controller_worker_filesystem_failure"
    environment_failure = plan.get("reason") == "completed_environment_start_failure"
    if (
        plan.get("schema_version") != 1
        or plan.get("prefix") != args.prefix
        or plan.get("model") != args.model
        or plan.get("benchmarks") != args.benchmarks
        or plan.get("reason") not in {
            "controller_upstream_probe_stop", "controller_disk_full",
            "controller_api_auth_failure",
            "controller_user_pause",
            "completed_frontier_api_timeout",
            "controller_worker_filesystem_failure",
            "completed_environment_start_failure",
        }
    ):
        raise ValueError("Recovery plan identity or reason differs")
    base = args.jobs_dir / ".mixed" / args.prefix
    state_path = base / "status.json"
    if digest(state_path) != plan["status_sha256"]:
        raise ValueError("Stopped controller status changed")
    state = json.loads(state_path.read_text())
    interrupted = set()
    authorization = None
    if worker_failure:
        _worker_failure_incident(plan, args, state)
    elif environment_failure:
        if (state.get("status") != "complete" or state.get("model") != args.model
                or state.get("concurrency") != args.concurrency):
            raise ValueError("Environment retry requires a completed matching pool")
    elif api_timeout:
        authorization = _api_timeout_authorization(plan, args, state)
    elif user_pause:
        interrupted = _user_pause(plan, args, state)
    elif auth_failure:
        interrupted = _auth_incident(plan, args, state)
    elif disk_full:
        evidence = plan["incident"]
        incident_path = Path(evidence["path"])
        if digest(incident_path) != evidence["sha256"]:
            raise ValueError("Disk-full incident evidence changed")
        incident = json.loads(incident_path.read_text())
        if not any(
            x["path"] == str(args.jobs_dir) and x["available_bytes"] == 0
            for x in incident["filesystems"]
        ) or not any(
            x["prefix"] == args.prefix and x["model"] == args.model
            and x["controller_pid"] == state["controller_pid"]
            for x in incident["models"]
        ) or state["model"] != args.model:
            raise ValueError("Recovery requires the matching disk-full incident")
    elif (
        state["status"] != "failed_requires_inspection"
        or "Upstream unreachable for three identity probes" not in state["error"]
        or state["model"] != args.model
    ):
        raise ValueError("Recovery requires the inspected upstream-probe incident")
    pids = [state["controller_pid"], state["proxy_pid"], *state["workers"].values()]
    if state.get("api_transport"):
        pids.append(state["api_transport"]["pid"])
    if any(pid_alive(pid) for pid in pids):
        raise ValueError("Previous controller/proxy/workers are still alive")
    if digest(base / "state.sqlite3") != plan["database_sha256"]:
        raise ValueError("Stopped pool database changed")
    with sqlite3.connect(base / "state.sqlite3") as db:
        if (
            db.execute("SELECT status FROM control").fetchone()[0] != "stopped"
            and not disk_full
        ):
            raise ValueError("Previous pool is not stopped")
        prior = {
            (job, task): status for job, task, status in db.execute(
                "SELECT job,task,state FROM executions"
            )
        }
        if plan.get("resume_startup_failure") and "running" in prior.values():
            raise ValueError("Startup recovery cannot adopt running inference")
        if (api_timeout or environment_failure) and set(prior.values()) != {"done"}:
            raise ValueError("Frontier timeout audit must follow complete inference")
    storage_root = args.jobs_dir.resolve()
    for relative, expected in plan["metadata_sha256"].items():
        p = args.jobs_dir / relative
        if not p.resolve().is_relative_to(storage_root):
            raise ValueError("Recovery metadata escapes jobs directory")
        if digest(p) != expected:
            raise ValueError(f"Recovery metadata changed: {relative}")
    expected = {
        (args.prefix + r["logical_job_suffix"], r["instance_id"]) for r in rows
    }
    excluded_jobs = set(plan.get("excluded_jobs", []))
    excluded = {key for key in prior if key[0] in excluded_jobs}
    if excluded_jobs and not user_pause:
        raise ValueError("Only explicit user continuation may narrow a pool")
    if set(prior) != expected | excluded or expected & excluded:
        raise ValueError("Continuation scope does not cover the prior pool")
    observed = set()
    existing = set()
    for entry in plan["executions"]:
        key = (entry["job"], entry["task"])
        if key not in expected or key in observed:
            raise ValueError("Duplicate or unknown recovery identity")
        observed.add(key)
        action = entry["action"]
        if action == "pending":
            if entry.get("trial") or prior.get(key) != "pending":
                raise ValueError("Pending identity has an existing trial")
            continue
        if action == "retry_uninitialized":
            trial = args.jobs_dir / entry["job"] / entry["trial"]
            if (
                not worker_failure or prior[key] != "running"
                or trial.parent != args.jobs_dir / entry["job"]
                or not trial.is_dir()
                or any((trial / n).exists() for n in (
                    "config.json", "result.json", "agent/openhands_sdk.txt",
                    "agent/litellm-trajectory.jsonl", "verifier/review.json",
                ))
            ):
                raise ValueError("Uninitialized retry requires no model artifacts")
            incident = _bound_json(plan["incident"])
            log = Path(incident["worker_log"]["path"]).read_text()
            if str(trial / "agent") not in log:
                raise ValueError("Uninitialized directory is not the crashed trial")
            continue
        if action not in {"retain", "retry_infra", "resume_interrupted"}:
            raise ValueError("Unknown recovery action")
        if (action == "resume_interrupted") != (user_pause and action != "retain"):
            raise ValueError("User continuation cannot be labeled as an infra retry")
        trial = args.jobs_dir / entry["job"] / entry["trial"]
        if trial.parent != args.jobs_dir / entry["job"]:
            raise ValueError("Trial path escapes its job")
        existing.add(trial)
        for name, sha in entry["sha256"].items():
            if not (trial / name).resolve().is_relative_to(trial.resolve()):
                raise ValueError("Recovery artifact escapes its trial")
            if _file_digest(trial / name) != sha:
                raise ValueError(f"Recovery artifact changed: {trial / name}")
        config = json.loads((trial / "config.json").read_text())
        if (
            Path(config["task"]["path"]).name != entry["task"]
            or config["agent"]["model_name"] != "openai/" + args.model
        ):
            raise ValueError("Recovery trial task/model mismatch")
        result_path = trial / "result.json"
        try:
            result = (
                json.loads(result_path.read_text()) if result_path.exists() else None
            )
        except json.JSONDecodeError:
            empty_interrupted = (
                worker_failure and action == "retry_infra"
                and prior[key] == "running" and result_path.stat().st_size == 0
            )
            if (
                not (disk_full or empty_interrupted)
                or "result.json" not in entry["sha256"]
            ):
                raise ValueError("Corrupt result lacks disk-full evidence") from None
            result = None
        if action == "retain":
            if not result or not result.get("finished_at"):
                raise ValueError("Retained trial lacks terminal result")
            if result["task_name"] != entry["task"]:
                raise ValueError("Retained result task mismatch")
            if "result.json" not in entry["sha256"]:
                raise ValueError("Retained result is not hash-bound")
        else:
            if disk_full and prior[key] != "running":
                raise ValueError(
                    "Disk recovery may only retry interrupted running slots"
                )
            if worker_failure:
                kind = (result or {}).get("exception_info") or {}
                if result and kind.get("exception_type") == "CancelledError":
                    when = datetime.fromisoformat(result["finished_at"]).timestamp()
                    failure_at = state.get("checked_at")
                    if failure_at is None:
                        failure_at = _bound_json(plan["incident"])["failure_at"]
                    if when < failure_at - 120:
                        raise ValueError("Cancellation predates this worker incident")
                elif result is not None or prior[key] != "running":
                    raise ValueError("Worker retry cannot resample a terminal outcome")
                _paused_restart(entry, trial, result, {key}, args.model)
            elif environment_failure:
                _environment_start_retry(entry, trial, result)
            elif api_timeout:
                _api_timeout_retry(entry, trial, result, args.model, authorization)
            elif user_pause:
                _paused_restart(entry, trial, result, interrupted, args.model)
            elif auth_failure:
                _auth_retry(entry, trial, result, interrupted, args.model)
            elif result and (result.get("exception_info") or {}).get(
                "exception_type"
            ) != "CancelledError":
                raise ValueError("Cannot retry a completed or budget-terminal trial")
    if observed != expected:
        raise ValueError("Recovery plan does not cover the full selected pool")
    actual = {
        p.parent for job in {key[0] for key in expected}
        for p in (args.jobs_dir / job).glob("*/config.json")
    }
    if actual != existing:
        raise ValueError("Recovery plan leaves unclassified existing trials")
    return plan


def apply_plan(plan, args, work, pool):
    """Archive prior evidence, retire only approved infra attempts, reopen slots."""
    archive = work / "before"
    archive.mkdir()
    base = args.jobs_dir / ".mixed" / args.prefix
    shutil.copy2(base / "status.json", archive / "status.json")
    shutil.copy2(pool.path, archive / "state.sqlite3")
    for relative in plan["metadata_sha256"]:
        dest = archive / "metadata" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.jobs_dir / relative, dest)
    for entry in plan["executions"]:
        if entry["action"] in {
            "retry_infra", "resume_interrupted", "retry_uninitialized",
        }:
            source = args.jobs_dir / entry["job"] / entry["trial"]
            dest = archive / "interrupted" / entry["job"] / entry["trial"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            source.rename(dest)
    with pool.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for entry in plan["executions"]:
            if entry["action"] == "retain":
                path = args.jobs_dir / entry["job"] / entry["trial"] / "result.json"
                db.execute(
                    "UPDATE executions SET state='done',finished=COALESCE(finished,?),"
                    "result_sha256=? WHERE job=? AND task=?",
                    (time.time(), digest(path), entry["job"], entry["task"]),
                )
            elif entry["action"] in {
                "retry_infra", "resume_interrupted", "retry_uninitialized",
            }:
                db.execute(
                    "UPDATE executions SET state='pending',started=NULL,finished=NULL,"
                    "result_sha256=NULL WHERE job=? AND task=?",
                    (entry["job"], entry["task"]),
                )
        for job in plan.get("excluded_jobs", []):
            # The complete old database is archived above; native results stay put.
            db.execute("DELETE FROM executions WHERE job=?", (job,))
        db.execute(
            "UPDATE control SET status='running',capacity=?", (args.concurrency,)
        )


def remaining_trial_configs(job):
    """Exclude completed trials using the current job's native configuration."""

    def at_current_storage(original):
        candidate = original.model_copy(deep=True)
        if candidate.trials_dir.resolve() != job.job_dir.resolve():
            raise ValueError("Retained trial storage differs from the current job")
        candidate.trials_dir = job.job_dir
        return candidate

    remaining = job._trial_configs.copy()
    existing = job._existing_trial_configs
    for config in existing:
        remaining.remove(at_current_storage(config))
    return remaining


def replace_job_metadata(job, native, manifest, args, write_manifest, *, check=False):
    """Update concurrency while preserving the native evaluation configuration."""
    from harbor.models.job.config import JobConfig

    path = args.jobs_dir / job / "config.json"
    old = JobConfig.model_validate_json(path.read_text())
    updated = JobConfig.model_validate_json(native.model_dump_json())
    old.n_concurrent_trials = updated.n_concurrent_trials
    if (old.jobs_dir / job).resolve() == (updated.jobs_dir / job).resolve():
        old.jobs_dir = updated.jobs_dir
    if old != updated:
        raise ValueError(f"Resume would change native config beyond concurrency: {job}")
    if check:
        return
    path.write_text(updated.model_dump_json(indent=2) + "\n")
    write_manifest(manifest, args.jobs_dir / "manifests" / (job + ".run.json"))
    (args.jobs_dir / job / "run_manifest.json").write_bytes(
        (args.jobs_dir / "manifests" / (job + ".run.json")).read_bytes()
    )
