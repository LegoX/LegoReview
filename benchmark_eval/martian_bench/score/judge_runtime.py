"""Bound judge requests across jobs and persist individual pair responses."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path


def valid_response(value):
    confidence = value.get("confidence") if isinstance(value, dict) else None
    return (
        isinstance(value, dict)
        and value.get("error") is None
        and isinstance(value.get("match"), bool)
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and 0 <= confidence <= 1
    )


class LimitedJudge:
    """A slow PR occupies at most two of the twenty shared request slots."""

    def __init__(self, delegate, directory: Path, *, capacity=20, per_shard=2):
        if not 0 < per_shard <= capacity:
            raise ValueError("Invalid judge request limits")
        self.delegate = delegate
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.capacity = capacity
        self.local = asyncio.Semaphore(per_shard)

    @asynccontextmanager
    async def slot(self):
        async with self.local:
            handle = None
            try:
                while handle is None:
                    # Offset each process so simultaneously queued shards do not
                    # all contend on the first slot. Kernel locks die with owners.
                    for offset in range(self.capacity):
                        index = (os.getpid() + offset) % self.capacity
                        candidate = (self.directory / f"{index}.lock").open("a")
                        try:
                            fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            candidate.close()
                        else:
                            handle = candidate
                            break
                    if handle is None:
                        await asyncio.sleep(0.25)
                yield
            finally:
                if handle is not None:
                    fcntl.flock(handle, fcntl.LOCK_UN)
                    handle.close()

    async def match_comment(self, golden_comment, candidate):
        async with self.slot():
            return await self.delegate.match_comment(golden_comment, candidate)


class PairJournal:
    """Append-only, input-bound progress; successful decisions are immutable."""

    def __init__(self, path: Path, identity: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.identity = identity
        self.responses = {}
        self.completed = 0
        self.errors = 0
        header = {"schema_version": 1, "kind": "judge_pair_journal", **identity}
        if path.exists():
            with path.open() as source:
                if json.loads(next(source)) != header:
                    raise ValueError("Judge progress identity changed")
                for line in source:
                    self._remember(json.loads(line))
        else:
            with path.open("x") as target:
                target.write(json.dumps(header, ensure_ascii=False) + "\n")
                target.flush()
                os.fsync(target.fileno())

    def _remember(self, record):
        key = (record["url"], record["input_sha256"], record["golden_index"],
               record["candidate_index"])
        response = record["response"]
        self.completed += 1
        self.errors += not valid_response(response)
        if valid_response(response):
            previous = self.responses.get(key)
            if previous is not None and previous != response:
                raise ValueError("Conflicting canonical pair responses")
            self.responses[key] = response

    def prior(self, url, fingerprint, goldens, candidates, existing):
        """Merge compatible native audits with progress from an unfinished PR."""
        merged = {(x["golden_index"], x["candidate_index"]): x for x in existing}
        if len(merged) != len(existing):
            raise ValueError("Duplicate pairs in native audit")
        for gi, golden in enumerate(goldens):
            for ci, candidate in enumerate(candidates):
                response = self.responses.get((url, fingerprint, gi, ci))
                if response is None:
                    continue
                comparison = {
                    "sequence": gi * len(candidates) + ci,
                    "golden_index": gi, "candidate_index": ci,
                    "golden_comment": golden.get("comment"),
                    "golden_severity": golden.get("severity"),
                    "candidate": candidate, "response": response,
                }
                old = merged.get((gi, ci))
                if old and valid_response(old.get("response")) and old != comparison:
                    raise ValueError("Native audit differs from saved pair decision")
                merged[(gi, ci)] = comparison
        return list(merged.values())

    def checkpoint(self, url, fingerprint, comparison):
        record = {
            "at": time.time(), "url": url, "input_sha256": fingerprint,
            "golden_index": comparison["golden_index"],
            "candidate_index": comparison["candidate_index"],
            "response": comparison["response"],
        }
        # Persist pair decisions and identifiers, without credentials or requests.
        with self.path.open("a") as target:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
            target.flush()
            os.fsync(target.fileno())
        self._remember(record)
        print(
            f"judge pair saved: total={self.completed} errors={self.errors} "
            f"pr={url} pair={record['golden_index']},{record['candidate_index']}",
            flush=True,
        )
