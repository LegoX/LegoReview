"""Durable, slow-first instance admission shared by isolated Harbor jobs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter
from pathlib import Path

SMOKE_SCHEMA = "lego-review-live-smoke"
SMOKE_SCOPE = "onboarding_smoke_not_benchmark"
SMOKE_REASON = "Live API onboarding smoke: explicit subset, one repeat, one active task"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pool(directory: Path, *, allow_smoke: bool = False) -> tuple[list[dict], str]:
    manifest = json.loads((directory / "manifest.json").read_text())
    smoke = manifest.get("schema_version") == SMOKE_SCHEMA
    if smoke and not allow_smoke:
        raise ValueError("Smoke pool requires explicit --smoke; not a full benchmark")
    if "pool.jsonl" not in manifest["sha256"]:
        raise ValueError("Pool rows must be hash-bound")
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Frozen pool changed: {name}")
    rows = [
        json.loads(line) for line in (directory / "pool.jsonl").read_text().splitlines()
    ]
    identities = {(r["logical_job_suffix"], r["instance_id"]) for r in rows}
    # A released LegoReview-Bench pool does not require downloading Martian.
    # Older combined pools retain their original 375-identity contract.
    benchmarks = manifest.get("benchmarks", ["martian", "bm100"])
    if benchmarks not in (["bm100"], ["martian"], ["martian", "bm100"]):
        raise ValueError("Unknown frozen benchmark scope")
    expected = {}
    if "martian" in benchmarks:
        expected.update({f"-s{i}": 50 for i in (1, 2, 3)})
    if "bm100" in benchmarks:
        expected.update({f"-bm100-s{i}": 75 for i in (1, 2, 3)})
    if smoke:
        ids = manifest.get("instance_ids", [])
        if (
            benchmarks != ["bm100"] or manifest.get("scope") != SMOKE_SCOPE
            or not 1 <= len(ids) <= 2 or len(set(ids)) != len(ids)
            or manifest.get("source_population_size") != 75
            or manifest.get("repeat_ids") != [1] or manifest.get("repeats") != 1
            or manifest.get("concurrency") != 1
            or manifest.get("tasks") != len(ids)
            or manifest.get("identities") != len(ids)
            or identities != {("-bm100-s1", instance) for instance in ids}
        ):
            raise ValueError("Invalid explicit smoke population")
        for key in ("golden", "build_manifest"):
            if digest(Path(manifest[f"{key}_path"])) != manifest[f"{key}_sha256"]:
                raise ValueError(f"Smoke {key} changed")
        goldens = json.loads(Path(manifest["golden_path"]).read_text())
        if ({entry["instance_id"] for entry in goldens.values()} != set(ids)
                or len(goldens) != len(ids)
                or not any(entry["golden_comments"] for entry in goldens.values())):
            raise ValueError("Smoke golden differs from bound population")
        task_root = Path(manifest["build_manifest_path"]).parent
        if {p.name for p in task_root.iterdir() if p.is_dir()} != set(ids):
            raise ValueError("Smoke task directory differs from bound population")
        if any(Path(row["task_path"]).parent != task_root for row in rows):
            raise ValueError("Smoke rows use another task directory")
        expected = {"-bm100-s1": len(ids)}
    total = sum(expected.values())
    if len(rows) != total or len(identities) != total:
        raise ValueError(f"Pool must contain {total} unique repeat/task identities")
    if Counter(r["logical_job_suffix"] for r in rows) != expected:
        raise ValueError("Pool cohort counts differ")
    if [r["queue_position"] for r in rows] != list(range(1, total + 1)):
        raise ValueError("Pool positions are not a complete ordered sequence")
    checked = set()
    for row in rows:
        if row["predecessor_jobs"] or not row["eligible_from_start"]:
            raise ValueError("Every cohort must be eligible from the start")
        path = Path(row["task_path"])
        if path.name != row["instance_id"]:
            raise ValueError("Task identity/path mismatch")
        if path not in checked:
            if smoke and {str(p.relative_to(path)) for p in path.rglob("*")
                          if p.is_file()} != set(row["task_files_sha256"]):
                raise ValueError("Smoke task file inventory changed")
            for name, expected_hash in row["task_files_sha256"].items():
                if digest(path / name) != expected_hash:
                    raise ValueError(f"Task changed: {path / name}")
            checked.add(path)
    return rows, digest(directory / "manifest.json")


def smoke_population(directory: Path) -> dict:
    """Return a verified, explicitly bounded population for launch and scoring."""
    load_pool(directory, allow_smoke=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != SMOKE_SCHEMA:
        raise ValueError("--smoke requires a prepared smoke pool")
    return {**manifest, "pool_manifest_sha256": digest(directory / "manifest.json")}


def select_benchmarks(rows: list[dict], benchmarks: list[str]) -> list[dict]:
    """Filter a verified frozen pool without changing its slow-first order."""
    sizes = {"martian": 50, "bm100": 75}
    if (
        not benchmarks or len(set(benchmarks)) != len(benchmarks)
        or set(benchmarks) - sizes.keys()
    ):
        raise ValueError("Select bm100, martian, or both, without duplicates")
    expected = {
        (f"-s{i}" if bench == "martian" else f"-bm100-s{i}"): sizes[bench]
        for bench in benchmarks for i in (1, 2, 3)
    }
    selected = [r for r in rows if r["logical_job_suffix"] in expected]
    identities = {(r["logical_job_suffix"], r["instance_id"]) for r in selected}
    if (
        Counter(r["logical_job_suffix"] for r in selected) != expected
        or len(identities) != sum(expected.values())
    ):
        raise ValueError("Selected benchmark identities are incomplete or duplicated")
    return selected


class Pool:
    """One global instance limit; this class knows nothing about model routing."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def create(self, rows, prefix, capacity, *, dp_size=None, smoke=False):
        if smoke and (capacity != 1 or dp_size is not None or not 1 <= len(rows) <= 2
                      or any(r["logical_job_suffix"] != "-bm100-s1" for r in rows)):
            raise ValueError("Smoke admission requires 1-2 tasks, one repeat, one slot")
        if capacity not in ((1,) if smoke else (4, 16, 32, 64)):
            raise ValueError("Expected 4, 16, 32 or 64 global instance slots")
        if (dp_size is not None and (dp_size, capacity) not in {(4, 32), (8, 64)}
                or capacity == 64 and dp_size != 8):
            raise ValueError("Local routing requires 8 slots per DP replica")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("xb"):
            pass  # Existing runs require inspection, never implicit resampling.
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE control (status TEXT, capacity INTEGER);
                CREATE TABLE executions (
                    job TEXT, task TEXT, priority INTEGER UNIQUE, state TEXT,
                    started REAL, finished REAL, result_sha256 TEXT,
                    PRIMARY KEY(job,task));
            """)
            db.execute("INSERT INTO control VALUES('running',?)", (capacity,))
            if dp_size:
                db.executescript("""
                    CREATE TABLE dp_leases (
                        job TEXT, task TEXT, rank INTEGER,
                        PRIMARY KEY(job, task));
                """)
            db.executemany(
                "INSERT INTO executions(job,task,priority,state) "
                "VALUES(?,?,?,'pending')",
                [
                    (
                        prefix + r["logical_job_suffix"],
                        r["instance_id"],
                        r["queue_position"],
                    )
                    for r in rows
                ],
            )

    def claim(self, job, task):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            control = db.execute("SELECT * FROM control").fetchone()
            if control["status"] != "running":
                raise RuntimeError("Mixed pool stopped; inspect preserved artifacts")
            row = db.execute(
                "SELECT * FROM executions WHERE job=? AND task=?", (job, task)
            ).fetchone()
            if row is None or row["state"] != "pending":
                raise ValueError(f"Duplicate/unknown execution: {job}/{task}")
            head = db.execute(
                "SELECT priority FROM executions WHERE state='pending' "
                "ORDER BY priority LIMIT 1"
            ).fetchone()
            if head[0] != row["priority"]:
                return False
            occupied = db.execute(
                "SELECT count(*) FROM executions WHERE state='running'"
            ).fetchone()[0]
            if occupied >= control["capacity"]:
                return False
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='dp_leases'"
            ).fetchone():
                counts = dict(db.execute(
                    "SELECT d.rank,count(*) FROM dp_leases d "
                    "JOIN executions e USING(job,task) "
                    "WHERE e.state='running' GROUP BY d.rank"
                ))
                rank = min(range(control["capacity"] // 8),
                           key=lambda r: (counts.get(r, 0), r))
                if counts.get(rank, 0) >= 8:
                    raise ValueError("DP replica capacity exceeded")
                db.execute(
                    "INSERT INTO dp_leases VALUES(?,?,?) "
                    "ON CONFLICT(job,task) DO UPDATE SET rank=excluded.rank",
                    (job, task, rank),
                )
            db.execute(
                "UPDATE executions SET state='running',started=? "
                "WHERE job=? AND task=?",
                (time.time(), job, task),
            )
            return True

    def finish(self, job, task, result_path):
        result_path = Path(result_path)
        result = json.loads(result_path.read_text())
        if result["task_name"] != task or not result.get("finished_at"):
            raise ValueError("Incomplete or mismatched terminal trial result")
        with self.connect() as db:
            changed = db.execute(
                "UPDATE executions SET state='done',finished=?,result_sha256=? "
                "WHERE job=? AND task=? AND state='running'",
                (time.time(), digest(result_path), job, task),
            ).rowcount
            if changed != 1:
                raise ValueError("Unexpected lease completion")

    def stop(self):
        with self.connect() as db:
            db.execute("UPDATE control SET status='stopped'")

    def snapshot(self):
        with self.connect() as db:
            rows = [
                dict(r)
                for r in db.execute("SELECT * FROM executions ORDER BY priority")
            ]
            control = dict(db.execute("SELECT * FROM control").fetchone())
        counts = dict(Counter(r["state"] for r in rows))
        if counts.get("running", 0) > control["capacity"]:
            raise ValueError("Global instance capacity exceeded")
        return {"counts": counts, "capacity": control["capacity"], "executions": rows}
