#!/usr/bin/env python3
"""Build task environment images before launching a Harbor job.

    python scripts/pipeline/prebuild_task_images.py \
        --tasks /tmp/lego-review-defect-example --workers 24
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_IMAGE = "lego-review-base:1"
BASE_CONTEXT = Path("templates/openhands_codereview/base")


def base_ready(build_if_missing: bool) -> bool:
    have = subprocess.run(["docker", "image", "inspect", BASE_IMAGE],
                          capture_output=True).returncode == 0
    if have or not build_if_missing:
        return have
    print(f"基础镜像 {BASE_IMAGE} 缺失，先构建", file=sys.stderr)
    r = subprocess.run(["docker", "build", "-t", BASE_IMAGE, str(BASE_CONTEXT)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
    return r.returncode == 0


def build_one(task: Path, timeout: int) -> dict:
    env_dir = task / "environment"
    tag = f"lego-review-prebuild/{task.name.lower()}:1"
    t0 = time.time()
    cmd = ["docker", "build", "-t", tag]
    cmd += [str(env_dir)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"task": task.name, "ok": False, "seconds": timeout,
                "error": "timeout"}
    out = {"task": task.name, "ok": r.returncode == 0,
           "seconds": round(time.time() - t0, 1)}
    if r.returncode != 0:
        tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
        out["error"] = " | ".join(x.strip() for x in tail)[:400]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks", type=Path, required=True,
                    help="directory of task dirs (staging or tasks_rollout/shardN)")
    ap.add_argument("--workers", type=int, default=24,
                    help="concurrent docker builds; this is the knob Harbor "
                         "does not give you")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--drop-tags", action="store_true",
                    help="remove prebuilt image tags after building")
    args = ap.parse_args()

    if not base_ready(True):
        raise SystemExit(f"{BASE_IMAGE} 构建失败")

    tasks = sorted(p for p in args.tasks.iterdir()
                   if (p / "environment" / "Dockerfile").is_file())
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(tasks)} 个 task，{args.workers} 路并发", file=sys.stderr)

    t0 = time.time()
    done = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(build_one, t, args.timeout): t for t in tasks}
        for k, f in enumerate(as_completed(futs), 1):
            done.append(f.result())
            if k % 25 == 0 or k == len(tasks):
                ok = sum(1 for d in done if d["ok"])
                print(f"  {k}/{len(tasks)} ok={ok} {time.time() - t0:.0f}s",
                      file=sys.stderr)
    if args.drop_tags:
        tags = [f"lego-review-prebuild/{d['task'].lower()}:1" for d in done if d["ok"]]
        for i in range(0, len(tags), 40):
            subprocess.run(["docker", "rmi", *tags[i:i + 40]], capture_output=True)

    secs = sorted(d["seconds"] for d in done if d["ok"])
    summary = {
        "tasks": len(tasks), "ok": len(secs), "failed": len(done) - len(secs),
        "workers": args.workers,
        "wall_seconds": round(time.time() - t0, 1),
        "per_build_seconds": {
            "median": statistics.median(secs) if secs else 0,
            "p90": secs[int(len(secs) * 0.9)] if secs else 0,
            "max": secs[-1] if secs else 0},
        "failures": [d for d in done if not d["ok"]][:10],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.report:
        args.report.write_text(json.dumps({"summary": summary, "builds": done},
                                          indent=2, ensure_ascii=False) + "\n")

    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
