#!/usr/bin/env python3
"""从固定版本的 instance Parquet 生成 Harbor OpenHands task 目录。

用 --input-parquet 传入 data/defect 或 data/clean 分片，
用 --output-root 指定产物目录。

产物:
  outputs/teacher-tasks/shard{N}/<task_id>/
  outputs/teacher-tasks/shard{N}.jsonl
  outputs/teacher-tasks/manifest.json

模板读 `templates/openhands_codereview/`（浅克隆 Dockerfile）。完整步骤见
`docs/trajectories.md`。

    python scripts/pipeline/prepare_rollout_hf_tasks.py \
      --input-parquet data/lego-review-tasks/data/defect/*.parquet \
      --output-root outputs/teacher-tasks --shards 1 --limit 1 --workers 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "pipeline"))

from harbor_task_template import (  # noqa: E402
    HarborTaskPaths,
    clean_pr_text,
    make_short_task_id,
    render,
)

OUT_ROOT: Path
TEMPLATE = ROOT / "templates/openhands_codereview"
TIMEOUT_SEC = 3600.0


_T: dict | None = None
TASK_OUTPUTS = (
    "instruction.md", "task.toml", "metadata.json", "environment/pr.diff",
    "environment/Dockerfile", "environment/entrypoint.sh",
    "environment/docker-compose.yaml", "tests/test.sh",
)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _py(x):
    if x is None or isinstance(x, (str, bool, int, float)):
        return x
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if hasattr(x, "item"):
        try:
            return _py(x.item())
        except Exception:
            pass
    return x


def _init_worker() -> None:
    global _T
    td = TEMPLATE
    _T = {
        "instruction": (td / "instruction.md").read_text(encoding="utf-8"),
        "config": (td / "task.toml").read_text(encoding="utf-8"),
        "dockerfile": (td / "environment" / "Dockerfile").read_text(encoding="utf-8"),
        "test_sh": (td / "tests" / "test.sh").read_text(encoding="utf-8"),
        "entrypoint": td / "environment" / "entrypoint.sh",
        "compose": td / "environment" / "docker-compose.yaml",
        "hashes": {
            name: file_sha(td / name) for name in (
                "instruction.md", "task.toml", "environment/Dockerfile",
                "tests/test.sh", "environment/entrypoint.sh",
                "environment/docker-compose.yaml",
            )
        },
    }


def _write_one(payload: tuple[str, dict, bool]) -> tuple[str, str, str, str, str]:
    """Returns (instance_id, task_id, route, status, error).

    status: ok | skip | fail
    """
    out_dir, rec, force = payload
    iid = rec["instance_id"]
    tid = rec["task_id"]
    route = rec["task_type"]
    task_dir = Path(out_dir) / tid
    try:
        t = _T
        assert t is not None
        binding = {
            "schema_version": "rollout_task",
            "source": rec["source"],
            "template_sha256": t["hashes"],
            "timeout_sec": TIMEOUT_SEC,
        }
        if task_dir.exists() and not force:
            receipt = task_dir / "task_manifest.json"
            old = json.loads(receipt.read_text()) if receipt.is_file() else {}
            outputs = old.get("outputs", {})
            if (old.get("binding") == binding and set(outputs) == set(TASK_OUTPUTS)
                    and all((task_dir / name).is_file()
                            and file_sha(task_dir / name) == digest
                            for name, digest in outputs.items())):
                return iid, tid, route, "skip", ""
            raise ValueError(
                "Existing task is unbound or differs from input/template; "
                "use a new output root, or --force only on inactive tasks"
            )

        if task_dir.exists():
            shutil.rmtree(task_dir)

        paths = HarborTaskPaths(task_dir)

        instruction = render(
            t["instruction"],
            repo=rec["repo"],
            pr_title=clean_pr_text(rec["title"], 300),
            pr_description=clean_pr_text(rec["pr_description"], 4000),
        )
        paths.instruction_path.write_text(instruction, encoding="utf-8")
        paths.config_path.write_text(
            render(t["config"], difficulty="medium", max_timeout=str(int(TIMEOUT_SEC))),
            encoding="utf-8",
        )
        paths.dockerfile_path.write_text(
            render(
                t["dockerfile"],
                repo=rec["repo"],
                checkout_commit=rec["apply_base_commit"],
                proxy_port="4001",
            ),
            encoding="utf-8",
        )
        shutil.copy2(t["entrypoint"], paths.environment_dir / "entrypoint.sh")
        (paths.environment_dir / "entrypoint.sh").chmod(0o755)
        shutil.copy2(t["compose"], paths.environment_dir / "docker-compose.yaml")
        (paths.environment_dir / "pr.diff").write_bytes(rec["patch"])
        paths.test_sh_path.write_text(t["test_sh"], encoding="utf-8")
        paths.test_sh_path.chmod(0o755)

        meta = {
            "instance_id": iid,
            "task_id": tid,
            "repo": rec["repo"],
            "number": rec["number"],
            "title": rec["title"],
            "base_commit": rec["base_commit"],
            "apply_base_commit": rec["apply_base_commit"],
            "head_commit": rec["head_commit"],
            "review_commit": rec["head_commit"],
            "pr_base_sha": rec["pr_base_sha"],
            "url": rec["url"],
            "task_type": route,
            "rollout_shard": rec["rollout_shard"],
            "n_supported": rec["n_supported"],
            "n_major": rec["n_major"],
            "certifier_count": rec["certifier_count"],
            "gate_route": rec["gate_route"],
            "defects": rec["defects"],
            "changed_files": 0,
            "additions": 0,
            "deletions": 0,
            "loc": 0,
            "review_thread_count": 0,
        }
        (task_dir / "metadata.json").write_text(
            json.dumps(_py(meta), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # Written last: a completed receipt is required for safe resume.
        (task_dir / "task_manifest.json").write_text(json.dumps({
            "binding": binding,
            "outputs": {name: file_sha(task_dir / name) for name in TASK_OUTPUTS},
        }, indent=2) + "\n")
        return iid, tid, route, "ok", ""
    except Exception as e:
        return iid, tid, route, "fail", f"{type(e).__name__}: {e}"


def load_shard(n: int, paths: list[Path],
               limit: int | None = None) -> list[dict]:
    import pyarrow.parquet as pq

    rows: list[dict] = []
    seen_task: dict[str, str] = {}
    def records():
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing instance parquet: {path}")
            digest = file_sha(path)
            offset = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    source = {"path": str(path.resolve()), "sha256": digest,
                              "row": offset}
                    yield row, source
                    offset += 1

    for row, source in records():
        repo = row["repo"]
        number = int(row["pr_number"])
        iid = row["instance_id"]
        route = row.get("task_type") or row.get("route")
        if route not in {"defect", "clean", "unlabeled"}:
            raise ValueError(f"{iid}: missing/invalid task_type or route")
        if (row.get("task_type") and row.get("route")
                and row["task_type"] != row["route"]):
            raise ValueError(f"{iid}: task_type disagrees with route")
        task_id = make_short_task_id(repo, number)
        prev = seen_task.get(task_id)
        if prev is not None:
            raise ValueError(
                f"shard{n} duplicate/colliding task: {task_id} {prev} vs {iid}"
            )
        seen_task[task_id] = iid
        patch = row.get("patch")
        base = row.get("base_commit")
        if not patch or not base or not row.get("review_commit"):
            raise ValueError(f"{iid}: patch, merge base and review_commit are required")
        patch_b = patch.encode("utf-8") if isinstance(patch, str) else bytes(patch)
        if not patch_b.strip():
            raise ValueError(f"{iid}: empty patch")
        defects = row.get("defects")
        if isinstance(defects, str):
            defects = json.loads(defects)
        if route == "unlabeled":
            if defects or any(row.get(k) is not None for k in (
                "severity", "n_defects", "n_supported", "n_major",
                "certifier_count",
            )):
                raise ValueError(f"{iid}: unlabeled task carries reference labels")
            defects = None
        else:
            defects = defects or []
        source["row_sha256"] = hashlib.sha256(json.dumps(
            _py({**row, "patch": patch_b.decode("utf-8")}),
            ensure_ascii=False, sort_keys=True,
        ).encode()).hexdigest()
        rows.append(
            {
                "instance_id": iid,
                "task_id": task_id,
                "repo": repo,
                "number": number,
                "title": row.get("title") or "",
                "pr_description": row.get("body") or "",
                "base_commit": base,
                "apply_base_commit": base,
                "head_commit": row["review_commit"],
                "pr_base_sha": row.get("pr_base_sha"),
                "url": row.get("pr_url") or f"https://github.com/{repo}/pull/{number}",
                "task_type": route,
                "rollout_shard": n,
                "n_supported": row.get("n_supported"),
                "n_major": row.get("n_major"),
                "certifier_count": row.get("certifier_count"),
                "gate_route": row.get("gate_route"),
                "defects": defects,
                "patch": patch_b,
                "source": source,
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No instances in the supplied parquet files")
    sources = {r["source"]["path"]: r["source"]["sha256"] for r in rows}
    for name, digest in sources.items():
        if file_sha(Path(name)) != digest:
            raise ValueError(f"Source changed while loading instances: {name}")
    return rows


def generate_shard(n: int, *, force: bool, workers: int,
                   paths: list[Path], limit: int | None = None) -> dict:
    out_dir = OUT_ROOT / f"shard{n}"
    rows = load_shard(n, paths, limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {r["task_id"] for r in rows}
    extra = {p.name for p in out_dir.iterdir() if p.is_dir()} - wanted
    if extra:
        raise ValueError(
            "Output shard contains tasks outside this input; use a new root"
        )
    payloads = [(str(out_dir), r, force) for r in rows]
    ok = skip = fail = 0
    listing = []
    failures = []
    with Pool(processes=workers, initializer=_init_worker) as pool:
        for i, (iid, tid, route, status, err) in enumerate(
            pool.imap_unordered(_write_one, payloads, chunksize=32), 1
        ):
            if status == "fail":
                fail += 1
                failures.append({"instance_id": iid, "task_id": tid, "error": err})
                print(f"FAIL shard{n} {iid}: {err}", file=sys.stderr)
            else:
                if status == "skip":
                    skip += 1
                else:
                    ok += 1
                listing.append(
                    {
                        "instance_id": iid,
                        "task_name": tid,
                        "task_dir": str(out_dir / tid),
                        "task_type": route,
                    }
                )
            if i % 500 == 0 or i == len(payloads):
                print(
                    f"  shard{n} {i}/{len(payloads)} ok={ok} skip={skip} fail={fail}",
                    file=sys.stderr,
                )
    listing.sort(key=lambda x: x["instance_id"])
    list_path = OUT_ROOT / f"shard{n}.jsonl"
    with list_path.open("w", encoding="utf-8") as f:
        for rec in listing:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if failures:
        fail_path = OUT_ROOT / f"shard{n}.failures.json"
        fail_path.write_text(json.dumps(failures, indent=2, ensure_ascii=False) + "\n")
    n_dirs = sum(
        1 for p in out_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    return {
        "shard": n,
        "n_source": len(rows),
        "n_ok": ok,
        "n_skip": skip,
        "n_fail": fail,
        "n_dirs": n_dirs,
        "task_root": str(out_dir),
        "list": str(list_path),
        "list_sha256": file_sha(list_path),
        "sources": {r["source"]["path"]: r["source"]["sha256"] for r in rows},
        "harbor_path": str(out_dir),
    }


def main() -> None:
    global OUT_ROOT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shards", type=int, default=1,
                    help="Output shard number")
    ap.add_argument("--input-parquet", type=Path, nargs="+", required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--limit", type=int,
                    help="Deterministic source prefix for a smoke build")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT_ROOT = args.output_root.resolve()
    shards = [args.shards]
    if args.shards < 1 or args.workers < 1 or (
        args.limit is not None and args.limit < 1
    ):
        ap.error("--shards, --workers and --limit must be positive")
    if not (TEMPLATE / "environment" / "Dockerfile").is_file():
        raise SystemExit(f"缺模板 {TEMPLATE}")
    dockerfile = (TEMPLATE / "environment" / "Dockerfile").read_text(encoding="utf-8")
    if "fetch --depth 1" not in dockerfile:
        raise SystemExit("模板不是浅克隆 Dockerfile")
    existing: dict[int, dict] = {}
    man_path = OUT_ROOT / "manifest.json"
    if man_path.is_file():
        try:
            for old in json.loads(man_path.read_text())["parts"]:
                shard = int(old["shard"])
                if shard in existing:
                    raise ValueError(f"duplicate shard {shard}")
                existing[shard] = old
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise SystemExit(
                f"Invalid existing manifest; use a new output root: {man_path}: {exc}"
            ) from exc
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    parts = []
    for n in shards:
        print(f"=== shard{n} ===", file=sys.stderr)
        parts.append(generate_shard(n, force=args.force, workers=args.workers,
                                    paths=args.input_parquet, limit=args.limit))
        print(json.dumps(parts[-1], ensure_ascii=False), file=sys.stderr)
    for rec in parts:
        existing[int(rec["shard"])] = rec
    merged = [existing[k] for k in sorted(existing)]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": "rollout_tasks",
        "input_parquet": [str(p.resolve()) for p in args.input_parquet],
        "template": str(TEMPLATE),
        "timeout_sec": TIMEOUT_SEC,
        "parts": merged,
    }
    (OUT_ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if any(p["n_fail"] for p in parts):
        raise SystemExit("Task build failed; inspect shard failures before rollout")


if __name__ == "__main__":
    main()
