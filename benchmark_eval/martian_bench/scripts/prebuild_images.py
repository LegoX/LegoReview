#!/usr/bin/env python3
"""Build the prebuilt images a task set declares, once, at a bounded concurrency.

Prebuilt-image tasks carry `docker_image = "<tag>"` in task.toml's
[environment] section (review Martian and bm100 tasks; the classifier line has
always run this way). Harbor then starts containers from that tag through
docker-compose-prebuilt.yaml and never builds. This script is what makes the
tag exist.

Prebuild each declared image once, before the measured run, with bounded
concurrency.

Builds go through `docker compose build`, i.e. the same BuildKit path Harbor
uses. The classic builder (`docker build` without buildx) does not reproduce
these Dockerfiles: `git apply --index` reports "does not match index" there
and succeeds under BuildKit.

The tag hashes the environment directory (tasks.build_tasks.prebuilt_image_tag),
so an existing tag is by construction the image of the current task and is
skipped; a task whose Dockerfile changed gets a new tag and a new build.

usage:
    python -m benchmark_eval.martian_bench.scripts.prebuild_images \
        --tasks <task-dir> [--workers 4] [--timeout 1800] [--report out.json]
    python -m benchmark_eval.martian_bench.scripts.prebuild_images \
        --tasks <task-dir> --check      # only verify every tag exists
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


def declared_images(task_dir: Path) -> dict[str, str]:
    """{task name: docker_image} for every task that declares one."""
    out: dict[str, str] = {}
    for toml_path in sorted(task_dir.glob("*/task.toml")):
        with toml_path.open("rb") as handle:
            data = tomllib.load(handle)
        image = (data.get("environment") or {}).get("docker_image")
        if image:
            out[toml_path.parent.name] = str(image)
    return out


def image_exists(tag: str) -> bool:
    return (
        subprocess.run(
            ["docker", "image", "inspect", tag],
            capture_output=True,
        ).returncode
        == 0
    )


def compose_yaml(tag: str, context: Path) -> str:
    # Mirrors harbor/environments/docker/docker-compose-build.yaml so the image
    # Harbor would have built is the image we build.
    return (
        "services:\n"
        "  main:\n"
        f"    image: {tag}\n"
        "    build:\n"
        f"      context: {context}\n"
        "      ulimits:\n"
        "        nofile:\n"
        "          soft: 1048576\n"
        "          hard: 1048576\n"
    )


LOCK_DIR = Path(
    os.environ.get("LEGO_REVIEW_PREBUILD_LOCKS", "/tmp/lego-review-prebuild-locks")
)


@contextlib.contextmanager
def tag_lock(tag: str):
    """Serialize builds of one image tag across processes."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    path = LOCK_DIR / (tag.replace("/", "_").replace(":", "_") + ".lock")
    with path.open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build_one(name: str, tag: str, env_dir: Path, timeout: int) -> dict:
    started = time.time()
    if image_exists(tag):
        return {"task": name, "image": tag, "status": "exists", "seconds": 0.0}
    with tag_lock(tag):
        return _build_locked(name, tag, env_dir, timeout, started)


def _build_locked(
    name: str, tag: str, env_dir: Path, timeout: int, started: float
) -> dict:
    # Another process may have built it while we waited for the lock.
    if image_exists(tag):
        return {"task": name, "image": tag, "status": "exists",
                "seconds": round(time.time() - started, 1)}
    with tempfile.TemporaryDirectory(prefix="lego-review-prebuild-") as tmp:
        compose_path = Path(tmp) / "docker-compose.yaml"
        compose_path.write_text(compose_yaml(tag, env_dir.resolve()))
        project = "lego-review-prebuild-" + tag.rsplit(":", 1)[-1]
        cmd = [
            "docker", "compose", "--project-name", project,
            "-f", str(compose_path), "build",
        ]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return {
                "task": name, "image": tag, "status": "timeout",
                "seconds": round(time.time() - started, 1),
            }
    result = {
        "task": name,
        "image": tag,
        "status": "built" if proc.returncode == 0 else "failed",
        "seconds": round(time.time() - started, 1),
    }
    if proc.returncode != 0 and image_exists(tag):
        # Raced with another builder that got there first; the tag is the same
        # content hash, so the existing image IS this task's image.
        result["status"] = "exists"
    elif proc.returncode != 0:
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-8:]
        result["error"] = "\n".join(line.strip() for line in tail)[:1200]
    elif not image_exists(tag):
        result["status"] = "failed"
        result["error"] = "compose build returned 0 but the tag does not exist"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4,
                        help="concurrent builds; each task builds at most once")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="verify every declared tag exists; build nothing")
    args = parser.parse_args(argv)

    images = declared_images(args.tasks)
    if not images:
        print(f"no task under {args.tasks} declares docker_image", file=sys.stderr)
        return 2
    print(f"{len(images)} prebuilt-image tasks under {args.tasks}", file=sys.stderr)

    if args.check:
        missing = [n for n, tag in images.items() if not image_exists(tag)]
        for name in missing:
            print(f"missing {name}: {images[name]}", file=sys.stderr)
        print(f"{len(images) - len(missing)}/{len(images)} images present",
              file=sys.stderr)
        return 1 if missing else 0

    # Deduplicate by tag: two task dirs with identical environments share one
    # build, and one build never runs twice concurrently.
    by_tag: dict[str, tuple[str, Path]] = {}
    for name, tag in images.items():
        by_tag.setdefault(tag, (name, args.tasks / name / "environment"))

    results: list[dict] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(build_one, name, tag, env_dir, args.timeout): tag
            for tag, (name, env_dir) in by_tag.items()
        }
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - one bad build must not lose the report
                tag = futures[future]
                result = {
                    "task": by_tag[tag][0], "image": tag, "status": "error",
                    "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"[:1200],
                }
            results.append(result)
            done = len(results)
            print(
                f"  {done:>3}/{len(by_tag)} {result['status']:<7} "
                f"{result['seconds']:>7.1f}s {result['task']}",
                file=sys.stderr,
            )
            if result.get("error"):
                print("      " + result["error"].replace("\n", "\n      "),
                      file=sys.stderr)

    summary = {
        "tasks": len(images),
        "distinct_images": len(by_tag),
        "built": sum(r["status"] == "built" for r in results),
        "exists": sum(r["status"] == "exists" for r in results),
        "failed": sum(r["status"] not in {"built", "exists"} for r in results),
        "seconds": round(time.time() - started, 1),
        "workers": args.workers,
    }
    print(json.dumps(summary), file=sys.stderr)
    if args.report:
        args.report.write_text(
            json.dumps({"summary": summary, "builds": sorted(
                results, key=lambda r: r["task"])}, indent=2) + "\n"
        )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
