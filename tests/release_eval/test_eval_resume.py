from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from benchmark_eval.martian_bench.runners.mixed_pool import Pool
from benchmark_eval.martian_bench.runners.mixed_recovery import (
    _api_timeout_retry,
    apply_plan,
    remaining_trial_configs,
)


class Trial(BaseModel):
    task: str
    trials_dir: Path


def test_resume_skips_completed_trial_with_equivalent_storage_path(
    tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    directory = Path('job')
    directory.mkdir()
    completed = Trial(task='completed', trials_dir=directory)
    pending = Trial(task='pending', trials_dir=directory)
    recorded = completed.model_copy(update={'trials_dir': directory.resolve()})
    job = SimpleNamespace(
        job_dir=directory, _trial_configs=[completed, pending],
        _existing_trial_configs=[recorded],
    )
    assert remaining_trial_configs(job) == [pending]
    assert recorded.trials_dir.is_absolute()
    assert job._trial_configs == [completed, pending]


def test_recovery_keeps_completed_output_and_requeues_interrupted_trial(tmp_path):
    jobs = tmp_path / 'jobs'
    base = jobs / '.mixed/run'
    base.mkdir(parents=True)
    (base / 'status.json').write_text('{}')
    pool = Pool(base / 'state.sqlite3')
    pool.create([
        {'logical_job_suffix': '-s1', 'instance_id': name, 'queue_position': i}
        for i, name in enumerate(['done', 'interrupted'], 1)
    ], 'run', 4)
    done = jobs / 'run-s1/done-trial'
    stopped = jobs / 'run-s1/stopped-trial'
    done.mkdir(parents=True)
    stopped.mkdir()
    original = b'{"task_name":"done","finished_at":"2026-11-25T00:00:00Z"}'
    (done / 'result.json').write_bytes(original)
    (stopped / 'agent.log').write_text('interrupted')
    assert pool.claim('run-s1', 'done')
    pool.finish('run-s1', 'done', done / 'result.json')
    assert pool.claim('run-s1', 'interrupted')
    pool.stop()
    work = tmp_path / 'recovery'
    work.mkdir()
    apply_plan({
        'metadata_sha256': {},
        'executions': [
            {'job': 'run-s1', 'task': 'done', 'trial': done.name, 'action': 'retain'},
            {'job': 'run-s1', 'task': 'interrupted', 'trial': stopped.name,
             'action': 'resume_interrupted'},
        ],
    }, SimpleNamespace(jobs_dir=jobs, prefix='run', concurrency=4), work, pool)
    assert (done / 'result.json').read_bytes() == original
    assert not stopped.exists()
    assert (work / 'before/interrupted/run-s1/stopped-trial/agent.log').read_text() == (
        'interrupted'
    )
    assert pool.snapshot()['counts'] == {'done': 1, 'pending': 1}
    assert pool.claim('run-s1', 'interrupted')


def test_api_transport_failure_can_retry_but_model_budget_stays_terminal(
    tmp_path, monkeypatch,
):
    from benchmark_eval.martian_bench.runners import mixed_recovery

    trial = tmp_path / 'trial'
    (trial / 'agent').mkdir(parents=True)
    log = trial / 'agent/openhands_sdk.txt'
    bound = {name: 'bound' for name in [
        'config.json', 'result.json', 'agent/openhands_sdk.txt',
        'agent/litellm-trajectory.jsonl',
    ]}
    audit = {
        'schema_version': 1, 'trial': str(trial.resolve()),
        'recoverable_review_candidates': 0, 'disposition': 'retry_confirmed_api_infra',
        'sources_sha256': bound,
    }
    monkeypatch.setattr(mixed_recovery, '_bound_json', lambda _: audit)
    log.write_text(
        'openhands.sdk.conversation.exceptions.ConversationRunError: litellm.Timeout:'
    )
    result = {'exception_info': {
        'exception_type': 'NonZeroAgentExitCodeError',
        'exception_message': 'Command failed (exit 1): agent',
    }}
    entry = {'sha256': bound, 'review_audit': {}}
    _api_timeout_retry(entry, trial, result, 'reviewer', {})
    log.write_text(log.read_text() + '\niterations limit (500)')
    with pytest.raises(ValueError, match='terminal outcome'):
        _api_timeout_retry(entry, trial, result, 'reviewer', {})
