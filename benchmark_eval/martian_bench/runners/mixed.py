"""Selected benchmark repeats share a slow-first pool and one LiteLLM endpoint."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .mixed_pool import (
    SMOKE_REASON,
    Pool,
    digest,
    load_pool,
    select_benchmarks,
    smoke_population,
)

ROOT = Path(__file__).resolve().parents[3]
HARBOR = Path(os.environ.get("HARBOR_ROOT", ROOT / ".external/harbor"))
STATE = Path(
    os.environ.get(
        "LEGO_REVIEW_STATE", ROOT / "benchmark_eval/martian_bench/results/eval_runs"
    )
)
PROFILE = ROOT / "benchmark_eval/martian_bench/config/release_local.yaml"
API_PROFILE = ROOT / "benchmark_eval/martian_bench/config/release_api.yaml"
DEFAULT_POOL = STATE / "release_pool"
PY = sys.executable
sys.path.insert(0, str(HARBOR / "src"))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def standard_lock(*, external=False):
    name = "release_api.lock.json" if external else "release_standard.lock.json"
    path = ROOT / "benchmark_eval/martian_bench/config" / name
    lock = json.loads(path.read_text())
    for name, expected in lock["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Pinned standard changed: {name}")
    return lock


def native_config(command):
    """Translate the existing runner's exact Harbor argv; reject unknown flags."""
    from harbor.cli.utils import parse_env_vars, parse_kwargs
    from harbor.models.job.config import DatasetConfig, JobConfig, RetryConfig
    from harbor.models.trial.config import AgentConfig

    ap = argparse.ArgumentParser()
    for name in [
        "path",
        "job-name",
        "jobs-dir",
        "agent-import-path",
        "model",
        "mounts-json",
    ]:
        ap.add_argument("--" + name, required=True)
    for name in ["n-concurrent", "max-retries"]:
        ap.add_argument("--" + name, type=int, required=True)
    for name in [
        "agent-timeout-multiplier",
        "agent-setup-timeout-multiplier",
        "environment-build-timeout-multiplier",
    ]:
        ap.add_argument("--" + name, type=float)
    for name in ["ak", "ae", "retry-exclude"]:
        ap.add_argument("--" + name, action="append", default=[])
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--no-delete", action="store_true")
    assert command[1:3] == ["job", "start"]
    a = ap.parse_args(command[3:])
    c = JobConfig(
        job_name=a.job_name,
        jobs_dir=Path(a.jobs_dir),
        n_concurrent_trials=a.n_concurrent,
        quiet=True,
    )
    c.datasets = [DatasetConfig(path=Path(a.path))]
    c.agents = [
        AgentConfig(
            import_path=a.agent_import_path,
            model_name=a.model,
            kwargs=parse_kwargs(a.ak),
            env=parse_env_vars(a.ae),
        )
    ]
    c.retry = RetryConfig(
        max_retries=a.max_retries, exclude_exceptions=set(a.retry_exclude)
    )
    c.environment.mounts_json = json.loads(a.mounts_json)
    c.environment.delete = not a.no_delete
    for name in [
        "agent_timeout_multiplier",
        "agent_setup_timeout_multiplier",
        "environment_build_timeout_multiplier",
    ]:
        setattr(c, name, getattr(a, name))
    return c


def pid_alive(pid):
    try:
        value = Path(f"/proc/{pid}/stat").read_text()
        return value[value.rfind(")") + 2 :].split()[0] != "Z"
    except FileNotFoundError:
        return False


def endpoint_json(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def check_api_auth_failure(state, failure):
    """Keep authentication outages distinct from ordinary terminal model failures."""
    if failure is None:
        return
    if (
        failure.get("schema_version") != 1
        or (failure.get("type"), failure.get("http_status")) not in {
            ("upstream_authentication_error", 401), ("upstream_quota_error", 403),
        }
        or failure.get("model") != state["model"]
    ):
        raise ValueError("API authentication failure receipt differs from this run")
    state["api_auth_failure"] = failure
    cause = (
        "quota exhausted" if failure["http_status"] == 403 else "authentication failed"
    )
    raise RuntimeError(
        f"API upstream {cause} (HTTP {failure['http_status']}); pool stopped"
    )


def api_model_identity(base, api_key, model):
    """Verify an API alias without claiming access to provider weight revisions."""
    from openai import OpenAI, OpenAIError

    try:
        with OpenAI(
            base_url=base, api_key=api_key, timeout=30, max_retries=0
        ) as client:
            models = client.models.list().data
    except OpenAIError as exc:
        raise OSError(
            f"API model inventory failed: {type(exc).__name__} "
            f"status={getattr(exc, 'status_code', None)}"
        ) from None
    if not any(entry.id == model for entry in models):
        raise ValueError(f"Requested model absent from API inventory: {model}")
    return {
        "probe_url": base.rstrip("/") + "/models",
        "matched_id": model,
        "matched_root": None,
        "model_id_verified": True,
        "revision_verified": False,
        "identity_scope": "provider_model_alias_only",
        "detail": "Provider does not expose an immutable checkpoint or serving config",
    }


def api_connection(args):
    """Credentials stay in process environments, never in manifests or argv."""
    base = os.environ[args.api_base_url_env].rstrip("/")
    key = os.environ[args.api_key_env]
    parsed = urlsplit(base)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username or parsed.password or parsed.query or parsed.fragment
        or not key
    ):
        raise ValueError("API requires a plain HTTP(S) base URL and nonempty key")
    return base, key


def api_sampling_override(args):
    """Explicit, recorded provider exception; all other sampling stays fixed."""
    if not getattr(args, "api_omit_top_p", False):
        return {}
    if (
        not getattr(args, "api_base_url_env", None)
        or args.model != "claude-opus-5"
        or getattr(args, "api_upstream_model", None) not in (None, args.model)
    ):
        raise ValueError("top_p omission requires the claude-opus-5 API")
    return {
        "policy": "opus5-omit-deprecated-top-p",
        "omitted_fields": ["top_p"], "harness_top_p": 0.95,
        "scope": "new_attempts_only",
    }


def start_api_transport(args, work):
    port = args.api_stream_port or args.proxy_port + 1
    listing = subprocess.check_output(["ss", "-ltnpH", f"sport = :{port}"], text=True)
    if listing.strip():
        raise RuntimeError(f"API transport port {port} is occupied")
    command = [
        PY, "-m", "benchmark_eval.martian_bench.runners.api_transport",
        "--base-url-env", args.api_base_url_env,
        "--api-key-env", args.api_key_env,
        "--model", args.model, "--port", str(port),
        "--concurrency", str(args.concurrency),
        "--pool-database",
        str(args.jobs_dir / ".mixed" / args.prefix / "state.sqlite3"),
        "--auth-failure-path", str(work / "api_auth_failure.json"),
    ]
    upstream_model = getattr(args, "api_upstream_model", None) or args.model
    command += ["--upstream-model", upstream_model]
    override = api_sampling_override(args)
    if override:
        command.append("--omit-top-p")
    with (work / "api_transport.log").open("x") as log:
        proc = subprocess.Popen(
            command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True, close_fds=True,
        )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                health = endpoint_json(f"http://127.0.0.1:{port}/health")
                assert health["model"] == args.model and health["upstream_stream"]
                assert health["upstream_model"] == upstream_model
                assert health.get("request_overrides", {}) == (
                    {"top_p": "omitted"} if override else {}
                )
                return proc, f"http://127.0.0.1:{port}/v1"
            except OSError:
                time.sleep(.5)
        raise RuntimeError("API stream transport failed to start")
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        raise


def start_proxy(
    port, upstreams, model, work, *, api_key="unused", external=False,
    transport_base_url=None, local_dp_database=None, trajectory_jobs_root=None,
):
    """The proxy owns upstream selection; every Harbor job sees this one URL."""
    listing = subprocess.check_output(["ss", "-ltnpH", f"sport = :{port}"], text=True)
    if external and listing.strip():
        raise RuntimeError(
            f"API proxy port {port} is occupied; refusing to stop its owner"
        )
    for pid in set(map(int, re.findall(r"pid=(\d+)", listing))):
        try:
            raw = Path(f"/proc/{pid}/environ").read_bytes()
        except FileNotFoundError:
            continue
        env = dict(x.split(b"=", 1) for x in raw.split(b"\0") if b"=" in x)
        if b"OH_UPSTREAM_MODEL" not in env:
            raise RuntimeError(f"Unknown process owns proxy {port}")
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 15
        while pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        if pid_alive(pid):
            raise RuntimeError("Old proxy failed to exit")
    env = dict(
        os.environ,
        OH_UPSTREAM_MODEL="openai/" + model,
        OH_UPSTREAM_BASE_URL=transport_base_url or upstreams[0]["upstream_base_url"],
        OH_UPSTREAM_API_KEY=api_key,
        LITELLM_LOG_FOLDER=str(work / "proxy_logs"),
    )
    if os.environ.get("LITELLM_BIN_DIR"):
        env["PATH"] = os.environ["LITELLM_BIN_DIR"] + os.pathsep + env["PATH"]
    env.pop("LITELLM_TRAJECTORY_JOBS_ROOT", None)
    if trajectory_jobs_root is not None:
        env["LITELLM_TRAJECTORY_JOBS_ROOT"] = str(
            Path(trajectory_jobs_root).resolve()
        )
    env.pop("LEGO_REVIEW_LOCAL_DP_DATABASE", None)
    env.pop("LEGO_REVIEW_LOCAL_DP_UPSTREAMS", None)
    if local_dp_database:
        env["LEGO_REVIEW_LOCAL_DP_DATABASE"] = str(local_dp_database)
        if len(upstreams) == 2:
            env["LEGO_REVIEW_LOCAL_DP_UPSTREAMS"] = json.dumps(
                [u["upstream_base_url"] for u in upstreams]
            )
    script = ROOT / "benchmark_eval/martian_bench/backends/openhands/litellm/serve.sh"
    with (work / "proxy.log").open("x") as log:
        proc = subprocess.Popen(
            [
                "bash",
                str(script),
                "local-vllm",
                str(port),
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            close_fds=True,
        )
    deadline = time.monotonic() + 180
    while True:
        if proc.poll() is not None:
            raise RuntimeError("Proxy exited during startup; see proxy.log")
        try:
            endpoint_json(f"http://127.0.0.1:{port}/v1/models")
            return proc
        except OSError:
            if time.monotonic() > deadline:
                raise RuntimeError("Proxy readiness timeout") from None
            time.sleep(2)


def evaluation_config(args, job, tasks, lane):
    from ..config import load_config
    from .run import _apply_overrides, _parser

    config = load_config(
        API_PROFILE if getattr(args, "api_base_url_env", None) else PROFILE
    )
    argv = [
        "--model",
        "openai/" + args.model,
        "--model-revision",
        (
            "api-model-id:" + args.model
            if getattr(args, "api_base_url_env", None)
            else "/".join(Path(args.checkpoint).parts[-2:])
        ),
        "--job-name",
        job,
        "--task-dir",
        str(tasks),
        "--base-url",
        lane["base_url"],
        "--auth-mode",
        "none",
        "--no-retry-budget-failures",
        "--include-default-tools",
        "FinishTool,ThinkTool",
        "--harbor-arg=--no-delete",
    ]
    _apply_overrides(config, _parser().parse_args(argv))
    config["paths"]["dataset"] = str(tasks / "build_manifest.json")
    # Bind reasoning replay to the actual served model alias.
    config["agent"]["send_reasoning_content_models"] = [args.model]
    if getattr(args, "smoke", False):
        config["run"]["nonstandard_reason"] = SMOKE_REASON
    if getattr(args, "api_base_url_env", None):
        reasoning_text = getattr(args, "api_reasoning_text", "required")
        if reasoning_text not in {"required", "optional"}:
            raise ValueError("Unknown API reasoning text policy")
        config["deployment"] = {
            "type": "external_api",
            "model_id": args.model,
            "weight_revision": None,
            "serving_parameters": "provider_managed_unverified",
            "request_transport": "stream_then_aggregate",
            "reasoning_text_policy": reasoning_text,
        }
        if getattr(args, "api_upstream_model", None):
            config["deployment"]["upstream_model_id"] = args.api_upstream_model
        override = api_sampling_override(args)
        if override:
            config["deployment"]["request_sampling_override"] = override
        # Preserve reasoning in the client history for every API model too.
        config["agent"]["send_reasoning_content_models"] = [args.model]
        extra = (
            json.loads(args.api_extra_body.read_text())
            if args.api_extra_body else {}
        )
        if not isinstance(extra, dict) or set(extra) - {
            "reasoning_effort", "thinking", "chat_template_kwargs"
        }:
            raise ValueError("API extra body may only configure reasoning fields")
        if extra.get("reasoning_effort", "max") != "max":
            raise ValueError("API evaluation keeps reasoning_effort=max")
        extra["reasoning_effort"] = config["run"]["reasoning_effort"]
        config["backend"]["request_extra_body"] = extra
        config["preflight"].update(
            require_reasoning=reasoning_text == "required", probe_timeout_sec=60,
        )
    else:
        from .template_contract import load_template_manifest

        config["deployment"]["chat_template"] = load_template_manifest(
            args.template_manifest, args.checkpoint, args.model
        )
        if getattr(args, "local_dp_size", None) == 4:
            config["deployment"]["gpu_ids"] = list(range(8))
            config["deployment"]["vllm"].update(
                tensor_parallel_size=2, data_parallel_size=4,
            )
    return config


def install_job_manifest(job_dir, model):
    """Bind the native job's contract check to its original launch manifest."""
    job_dir = Path(job_dir)
    source = job_dir.parent / "manifests" / (job_dir.name + ".run.json")
    raw = source.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("job_name") != job_dir.name or manifest.get("model") != model:
        raise ValueError("Launch manifest does not match native job identity")
    destination = job_dir / "run_manifest.json"
    if destination.exists():
        if destination.read_bytes() != raw:
            raise ValueError("Native job already has a different launch manifest")
        return
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(raw)
    temporary.replace(destination)


async def worker(args):
    from harbor.job import Job
    from harbor.models.job.config import JobConfig
    from harbor.trial.queue import TrialQueue

    from ..scripts.verify_openhands_job import verify_openhands_job

    pool = Pool(args.database)
    config = JobConfig.model_validate_json(args.job_config.read_text())
    # Local proxy is deliberately unauthenticated; saved Harbor env is redacted.
    assert len(config.agents) == 1
    job_name = config.job_name
    with pool.connect() as db:
        priorities = {
            r["task"]: r["priority"]
            for r in db.execute(
                "SELECT task,priority FROM executions WHERE job=? AND state='pending'",
                (job_name,),
            )
        }

    class AdmittedQueue(TrialQueue):
        async def _run_trial(self, trial_config):
            task = trial_config.task.path.name
            while not pool.claim(job_name, task):
                await asyncio.sleep(0.5)
            try:
                result = await super()._run_trial(trial_config)
            except BaseException:
                result_path = (
                    trial_config.trials_dir / trial_config.trial_name / "result.json"
                )
                if result_path.exists():
                    pool.finish(job_name, task, result_path)
                raise
            pool.finish(
                job_name,
                task,
                trial_config.trials_dir / trial_config.trial_name / "result.json",
            )
            return result

    from ..config_contract import FRONTIER_OPENHANDS_IMPORT

    if config.agents[0].import_path == FRONTIER_OPENHANDS_IMPORT:
        from .mixed_recovery import remaining_trial_configs

        class FrontierJob(Job):
            def _init_remaining_trial_configs(self):
                self._remaining_trial_configs = remaining_trial_configs(self)

        job = await FrontierJob.create(config)
    else:
        job = await Job.create(config)
    # Compare archived native config before hydrating the local proxy credential.
    # This preserves Harbor's exact-config resume gate (stored keys are redacted).
    for trial in job._remaining_trial_configs:
        trial.agent.env["LLM_API_KEY"] = "unused"
    install_job_manifest(job.job_dir, config.agents[0].model_name)
    assert {c.task.path.name for c in job._remaining_trial_configs} == set(priorities)
    job._remaining_trial_configs.sort(key=lambda c: priorities[c.task.path.name])
    job._trial_queue = AdmittedQueue(
        n_concurrent=config.n_concurrent_trials,
        retry_config=config.retry,
        hooks=job._trial_queue._hooks,
    )
    await job.run()
    report = verify_openhands_job(job.job_dir)
    if not report["ok"]:
        raise RuntimeError(f"OpenHands verification failed: {report['errors']}")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--database", type=Path)
    ap.add_argument("--job-config", type=Path)
    ap.add_argument("--checkpoint")
    ap.add_argument("--model")
    ap.add_argument("--prefix")
    ap.add_argument("--box")
    ap.add_argument("--host")
    ap.add_argument("--second-box", help="Optional second full DP4 node")
    ap.add_argument("--second-host", help="Host of the second full DP4 node")
    ap.add_argument("--upstream-port", action="append", type=int, default=[])
    ap.add_argument(
        "--api-base-url-env", help="API mode: environment variable holding base URL"
    )
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument(
        "--api-upstream-model",
        help="Explicit served alias; preserve --model in retained trial configs",
    )
    ap.add_argument("--api-stream-port", type=int, help="Default: proxy port + 1")
    ap.add_argument(
        "--api-omit-top-p", action="store_true",
        help="Explicit Opus-only provider exception; record omitted top_p",
    )
    ap.add_argument(
        "--api-extra-body", type=Path, help="JSON with fixed API reasoning fields"
    )
    ap.add_argument(
        "--api-reasoning-text", choices=("required", "optional"),
        default="required",
        help="API preflight text policy; optional keeps effort and tools unchanged",
    )
    ap.add_argument("--proxy-port", type=int)
    ap.add_argument("--template-manifest", type=Path)
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--smoke", action="store_true",
                    help="API only: verified 1-2-task smoke pool, one repeat/slot")
    ap.add_argument(
        "--benchmarks", nargs="+", choices=("bm100", "martian"),
        default=None,
        help="Default: local ckpt bm100 (225); frontier API both (375)",
    )
    ap.add_argument("--concurrency", type=int, choices=(1, 4, 16, 32),
                    help="1 is reserved for explicit --smoke")
    ap.add_argument("--local-dp-size", type=int, choices=(4,),
                    help="Explicit full node: TP2 x DP4, 32 sticky instance slots")
    ap.add_argument("--resume-plan", type=Path,
                    help="Explicit audited infra recovery; never automatic resampling")
    ap.add_argument("--jobs-dir", type=Path,
                    default=ROOT / "benchmark_eval/martian_bench/results/harbor_jobs")
    ap.add_argument("--stall-seconds", type=int, default=10800)
    ap.add_argument("--check", action="store_true")
    return ap


def selected_benchmarks(args):
    from ..config import load_config

    return args.benchmarks or (
        load_config(API_PROFILE)["frontier"]["benchmarks"]
        if args.api_base_url_env else ["bm100"]
    )


def run_population(args):
    """A smoke is opt-in at both preparation and execution; defaults stay full."""
    if args.smoke:
        if (not args.api_base_url_env or args.benchmarks != ["bm100"]
                or args.concurrency not in (None, 1) or args.resume_plan
                or args.api_omit_top_p or args.api_reasoning_text != "required"):
            raise ValueError("Smoke requires API bm100, one slot, standard reasoning/"
                             "sampling, and a new run (no resume plan)")
        args.smoke_population = smoke_population(args.pool)
        args.concurrency = 1
        return load_pool(args.pool, allow_smoke=True)
    if args.concurrency == 1:
        raise ValueError("One-slot concurrency requires explicit --smoke")
    rows, pool_sha = load_pool(args.pool)
    return select_benchmarks(rows, args.benchmarks), pool_sha


def controller(args):
    from ..config import build_manifest, require_valid, write_manifest
    from ..scripts import score_parallel
    score_parallel.JOBS = args.jobs_dir
    check_one_result_per_task = score_parallel.check_one_result_per_task
    from ..scripts.verify_openhands_job import verify_openhands_job
    from .common import redacted_command
    from .openhands import build_openhands_args
    from .preflight import probe_endpoint, probe_served_weights

    external = bool(args.api_base_url_env)
    sampling_override = api_sampling_override(args)
    args.benchmarks = selected_benchmarks(args)
    rows, pool_sha = run_population(args)
    if args.concurrency is None:
        from ..config import load_config

        args.concurrency = load_config(API_PROFILE if external else PROFILE)[
            "run"
        ]["concurrency"]
    full_node = getattr(args, "local_dp_size", None) == 4
    second_box = getattr(args, "second_box", None)
    second_host = getattr(args, "second_host", None)
    if bool(second_box) != bool(second_host):
        raise ValueError("Second node requires both box and host")
    if second_box and (
        not full_node or external or second_box == args.box
        or second_host == args.host
    ):
        raise ValueError("Second upstream requires a distinct local DP4 node")
    if full_node and external:
        raise ValueError("Local DP routing is not available for API models")
    if full_node and args.concurrency != 32:
        raise ValueError("Local DP4 evaluation requires 32 concurrent instances")
    if not external and not full_node and args.concurrency != 16:
        raise ValueError("Local vLLM evaluation keeps 16 concurrent instances")
    assert args.model and re.fullmatch(r"[\w.-]+", args.prefix)
    if external:
        assert not (args.checkpoint or args.box or args.host or args.upstream_port)
    else:
        if args.api_upstream_model:
            raise ValueError("Upstream alias requires API mode")
        if args.api_reasoning_text != "required":
            raise ValueError("Reasoning text policy override requires API mode")
        assert args.checkpoint and args.box and args.host
        assert len(args.upstream_port) == 1
        if full_node and args.upstream_port != [8000]:
            raise ValueError("Full-node deployment reserves both halves at port8000")
    assert len(set(args.upstream_port)) == len(args.upstream_port)
    assert args.proxy_port and args.stall_seconds > 0
    pinned = standard_lock(external=external)
    total = len(rows)
    upstreams = []
    upstream_key = "unused"
    if external:
        base, upstream_key = api_connection(args)
        upstreams.append({
            "upstream_base_url": base,
            "capacity": args.concurrency,
            "served_weights": api_model_identity(
                base, upstream_key, args.api_upstream_model or args.model,
            ),
            "logical_model": args.model,
            "upstream_model": args.api_upstream_model or args.model,
        })
    nodes = [(args.box, args.host, port) for port in args.upstream_port]
    if second_box:
        nodes.append((second_box, second_host, 8000))
    for box, host, port in nodes:
        base = f"http://{host}:{port}/v1"
        weights = probe_served_weights(
            base,
            model="openai/" + args.model,
            revision="/".join(Path(args.checkpoint).parts[-2:]),
        )
        assert weights.revision_ok and weights.matched_root == args.checkpoint
        from .template_contract import load_template_manifest, probe_template

        if not args.template_manifest:
            raise ValueError("Local inference requires --template-manifest")
        template_record = load_template_manifest(
            args.template_manifest, args.checkpoint, args.model
        )
        template_probe = probe_template(base, args.model)
        models = endpoint_json(base + "/models")["data"]
        assert any(
            x["id"] == args.model
            and x.get("root") == args.checkpoint
            and x.get("max_model_len") == 524288
            for x in models
        )
        assert (
            endpoint_json(f"http://{host}:{port}/version")["version"] == "0.27.1"
        )
        if full_node:
            with urllib.request.urlopen(
                f"http://{host}:{port}/metrics", timeout=10,
            ) as response:
                metrics = response.read().decode()
            ranks = set(re.findall(
                r'^vllm:cache_config_info\{[^\n]*engine="(\d+)"',
                metrics, re.MULTILINE,
            ))
            assert ranks == {"0", "1", "2", "3"}, "Expected four live DP engines"
        upstreams.append(
            {
                "upstream_base_url": base,
                "box": box,
                "host": host,
                "port": port,
                "capacity": args.concurrency,
                "served_weights": weights.as_manifest(),
                "chat_template": template_record,
                "chat_template_probe": template_probe,
            }
        )
    cohorts = {
        args.prefix + r["logical_job_suffix"]: Path(r["task_path"]).parent for r in rows
    }
    base_work = args.jobs_dir / ".mixed" / args.prefix
    recovery = None
    if args.resume_plan:
        work = base_work / "recoveries" / args.resume_plan.stem
    else:
        for job in cohorts:
            assert not (args.jobs_dir / job).exists(), job
            assert not (args.jobs_dir / "manifests" / (job + ".run.json")).exists(), job
        work = base_work
    assert not work.exists(), "Existing pool requires inspection; no blind resume"
    # Hold all locks throughout preflight and execution. No adoption or migration.
    locks = []
    for path in (
        [STATE / f".queue_job_{args.prefix}.lock",
         STATE / f".proxy_{args.proxy_port}.lock"]
        + [STATE / f".queue_{box}_{p}" for box, host, port in nodes
           for p in ([8000, 8001] if full_node else [port])]
        + [STATE / f".run_{host}_{p}.lock" for box, host, port in nodes
           for p in ([8000, 8001] if full_node else [port])]
        + ([STATE / f".proxy_{args.api_stream_port or args.proxy_port + 1}.lock"]
           if external else [])
    ):
        handle = path.open("a")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(handle)
    capacity = args.concurrency * len(upstreams)
    routing = "dp4-instance-sticky" if full_node else "single-upstream"
    # Check the actual shared-pool shape before applying a recovery or starting
    # transport processes, as well as in the read-only preflight.
    for job, tasks in cohorts.items():
        config = evaluation_config(
            args, job, tasks,
            {"base_url": f"http://127.0.0.1:{args.proxy_port}/v1"},
        )
        config["run"].update(concurrency=capacity, shared_pool={
            "mode": "mixed-slow-first", "routing": routing,
            "public_endpoint": f"http://127.0.0.1:{args.proxy_port}/v1",
            "per_upstream_concurrency": args.concurrency, "upstreams": upstreams,
            **({"smoke_population": args.smoke_population} if args.smoke else {}),
        })
        require_valid(config, check_paths=True)
    if args.resume_plan:
        from .mixed_recovery import replace_job_metadata, validate_plan

        recovery = validate_plan(args.resume_plan, args, rows)
        for job, tasks in cohorts.items():
            config = evaluation_config(
                args, job, tasks,
                {"base_url": f"http://127.0.0.1:{args.proxy_port}/v1"},
            )
            config["run"]["concurrency"] = capacity
            native = native_config(build_openhands_args(
                config, jobs_dir=args.jobs_dir,
                harbor_bin=os.environ.get("HARBOR_BIN", "harbor"),
            ))
            replace_job_metadata(job, native, None, args, write_manifest, check=True)
    if args.check:
        print(
            f"PREFLIGHT OK: {len(cohorts)} cohorts, {total} identities, "
            f"{capacity} concurrent instances, "
            f"one proxy, {len(upstreams)} upstream(s); no job started",
            flush=True,
        )
        return
    work.mkdir(parents=True)
    atomic_json(work / "standard.lock.json", pinned)
    state = {
        "status": "preparing",
        "prefix": args.prefix,
        "checkpoint": args.checkpoint,
        "upstream_type": "external_api" if external else "local_vllm",
        "model": args.model,
        "pool_manifest_sha256": pool_sha,
        "benchmarks": args.benchmarks,
        "cohorts": list(cohorts),
        "expected_instances": total,
        "upstreams": upstreams,
        "concurrency": capacity,
        **({"smoke_population": args.smoke_population} if args.smoke else {}),
        "controller_pid": os.getpid(),
        "proxy_port": args.proxy_port,
        "routing": routing,
        "active_work_dir": str(work),
        "source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("mixed_pool.py"),
            ] + ([Path(__file__).with_name("api_transport.py")] if external else [])
            + ([Path(__file__).with_name("mixed_recovery.py")] if recovery else [])
        },
    }
    status_path = work / "status.json"
    if sampling_override:
        state["request_sampling_override"] = sampling_override
    atomic_json(status_path, state)
    recovery_applied = False

    def save_state():
        atomic_json(status_path, state)
        if recovery_applied:
            atomic_json(base_work / "status.json", state)

    processes = []
    proxy = None
    transport = None
    pool = Pool(base_work / "state.sqlite3")
    endpoint = {"base_url": f"http://127.0.0.1:{args.proxy_port}/v1"}
    try:
        transport_url = None
        if external:
            transport, transport_url = start_api_transport(args, work)
            state["api_transport"] = {
                "pid": transport.pid, "base_url": transport_url,
                "mode": "stream_then_aggregate",
            }
        proxy = start_proxy(
            args.proxy_port, upstreams, args.model, work,
            api_key="unused" if external else upstream_key, external=external,
            transport_base_url=transport_url,
            local_dp_database=pool.path if full_node else None,
            trajectory_jobs_root=args.jobs_dir,
        )
        for i in range(len(upstreams)):
            config = evaluation_config(
                args, args.prefix + "-preflight", next(iter(cohorts.values())), endpoint
            )
            if full_node and len(upstreams) == 2:
                config["backend"].setdefault("request_extra_body", {}).setdefault(
                    "metadata", {}
                )["lego_review_preflight_node"] = i
            probe_endpoint(config)
        for tasks in set(cohorts.values()):
            subprocess.run(
                [
                    PY,
                    "-m",
                    "benchmark_eval.martian_bench.scripts.prebuild_images",
                    "--tasks",
                    str(tasks),
                    "--check",
                ],
                check=True,
                cwd=ROOT,
            )
        if recovery:
            from .mixed_recovery import apply_plan

            apply_plan(recovery, args, work, pool)
            recovery_applied = True
            state["recovery"] = {
                "plan_path": str(args.resume_plan),
                "plan_sha256": digest(args.resume_plan),
                "retained": sum(e["action"] == "retain"
                                for e in recovery["executions"]),
                "infra_retries": sum(e["action"] == "retry_infra"
                                     for e in recovery["executions"]),
                "user_interrupted_restarts": sum(
                    e["action"] == "resume_interrupted"
                    for e in recovery["executions"]
                ),
                "prior_metadata": str(work / "before/metadata"),
                "prior_concurrency": recovery["prior_concurrency"],
            }
        else:
            pool.create(rows, args.prefix, capacity,
                        dp_size=4 * len(upstreams) if full_node else None,
                        smoke=args.smoke)
        shared = {
            "mode": "mixed-slow-first",
            "per_upstream_concurrency": args.concurrency,
            "upstreams": upstreams,
            "pool_manifest_sha256": pool_sha,
            "benchmarks": args.benchmarks,
            "cohorts": list(cohorts),
            "expected_instances": total,
            "public_endpoint": endpoint["base_url"],
            "routing": routing,
            "upstream_capacity_unit": "inflight-model-requests",
            "database": str(pool.path),
            **({"smoke_population": args.smoke_population} if args.smoke else {}),
        }
        if external:
            shared["api_transport"] = state["api_transport"]
        if recovery:
            shared["recovery"] = state["recovery"]
        for job_name, tasks in cohorts.items():
            standard_lock(external=external)
            config = evaluation_config(args, job_name, tasks, endpoint)
            config["run"].update(
                concurrency=capacity,
                shared_pool=shared,
                served_weights=upstreams[0]["served_weights"],
            )
            require_valid(config, check_paths=True)
            command = build_openhands_args(
                config,
                jobs_dir=args.jobs_dir,
                harbor_bin=os.environ.get("HARBOR_BIN", "harbor"),
            )
            native = native_config(command)
            path = work / (job_name + ".config.json")
            path.write_text(native.model_dump_json(indent=2) + "\n")
            launch = [
                PY,
                "-m",
                "benchmark_eval.martian_bench.runners.mixed",
                "--worker",
                "--database",
                str(pool.path),
                "--job-config",
                str(path),
            ]
            manifest = build_manifest(config, command=launch, jobs_dir=args.jobs_dir)
            manifest["harbor_equivalent_command"] = redacted_command(command)
            if recovery:
                replace_job_metadata(job_name, native, manifest, args, write_manifest)
            else:
                write_manifest(
                    manifest, args.jobs_dir / "manifests" / (job_name + ".run.json")
                )
            (args.jobs_dir / "litellm_logs" / job_name).mkdir(
                parents=True, exist_ok=bool(recovery)
            )
            log_path = (
                work / ("harbor_" + job_name + ".log") if recovery
                else STATE / "logs" / ("harbor_" + job_name + ".log")
            )
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("x") as log:
                env = dict(
                    os.environ,
                    PYTHONPATH=str(ROOT) + ":" + str(HARBOR / "src"),
                    LITELLM_LOG_FOLDER=str(args.jobs_dir / "litellm_logs" / job_name),
                )
                proc = subprocess.Popen(
                    launch,
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    close_fds=True,
                )
            processes.append((job_name, proc))
        state.update(
            status="running",
            workers={n: p.pid for n, p in processes},
            proxy_pid=proxy.pid,
        )
        save_state()
        last_count, last_progress, last_probe, probe_failures = (
            -1,
            time.monotonic(),
            0,
            0,
        )
        while True:
            snapshot = pool.snapshot()
            if external and (work / "api_auth_failure.json").exists():
                check_api_auth_failure(
                    state, json.loads((work / "api_auth_failure.json").read_text())
                )
            done = snapshot["counts"].get("done", 0)
            if done != last_count:
                last_count, last_progress = done, time.monotonic()
                print(
                    f"PROGRESS {done}/{total}; "
                    f"instances {snapshot['counts'].get('running', 0)}/{capacity}",
                    flush=True,
                )
            if time.monotonic() - last_progress >= args.stall_seconds:
                raise RuntimeError("Three-hour no-result-progress watchdog expired")
            for name, proc in processes:
                if proc.poll() not in (None, 0):
                    raise RuntimeError(
                        f"Harbor worker failed: {name} rc={proc.returncode}"
                    )
            if proxy.poll() is not None:
                raise RuntimeError("Shared proxy exited")
            if transport is not None and transport.poll() is not None:
                raise RuntimeError("API streaming transport exited")
            if time.monotonic() - last_probe > 60:
                try:
                    for upstream in upstreams:
                        if external:
                            health = endpoint_json(
                                state["api_transport"]["base_url"].removesuffix("/v1")
                                + "/health"
                            )
                            assert health["model"] == args.model
                            assert health["upstream_model"] == (
                                args.api_upstream_model or args.model
                            )
                            assert health["concurrency"] == args.concurrency
                            state["api_transport_health"] = health
                            check_api_auth_failure(state, health.get("auth_failure"))
                            continue
                        data = endpoint_json(upstream["upstream_base_url"] + "/models")[
                            "data"
                        ]
                        assert any(
                            x["id"] == args.model
                            and x.get("root") == args.checkpoint
                            and x.get("max_model_len") == 524288
                            for x in data
                        )
                    probe_failures = 0
                except OSError:
                    probe_failures += 1
                    if probe_failures >= 3:
                        raise RuntimeError(
                            "Upstream unreachable for three identity probes"
                        ) from None
                last_probe = time.monotonic()
            state.update(
                checked_at=time.time(),
                counts=snapshot["counts"],
                identity_probe_failures=probe_failures,
            )
            save_state()
            if all(p.poll() == 0 for _, p in processes):
                if done != total:
                    raise RuntimeError(
                        f"Workers exited with incomplete pool: {done}/{total}"
                    )
                break
            time.sleep(2)
        for job_name in cohorts:
            check_one_result_per_task(job_name)
            assert verify_openhands_job(args.jobs_dir / job_name)["ok"]
        atomic_json(work / "execution_receipt.json", pool.snapshot())
        if recovery:
            atomic_json(base_work / "execution_receipt.json", pool.snapshot())
        state.update(status="complete", checked_at=time.time())
        save_state()
        print(
            f"All {len(cohorts)} cohorts complete ({total} instances); "
            "no inference work remains", flush=True,
        )
    except BaseException as exc:
        state.update(
            status="failed_requires_inspection", error=f"{type(exc).__name__}: {exc}"
        )
        # Storage failures must not prevent termination of owned processes.
        try:
            if pool.path.exists() and (not recovery or recovery_applied):
                pool.stop()
            save_state()
        except Exception as cleanup_error:
            print(f"Failed to persist stopped state: {cleanup_error}", flush=True)
        for _, proc in processes:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 45
        for _, proc in processes:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        raise
    finally:
        if proxy and proxy.poll() is None:
            os.killpg(proxy.pid, signal.SIGTERM)
        if transport and transport.poll() is None:
            os.killpg(transport.pid, signal.SIGTERM)
        for handle in locks:
            handle.close()


def main():
    args = parser().parse_args()

    def terminate(*_):
        raise KeyboardInterrupt("controller termination requested")

    signal.signal(signal.SIGTERM, terminate)
    if args.worker:
        asyncio.run(worker(args))
    else:
        controller(args)


if __name__ == "__main__":
    main()
