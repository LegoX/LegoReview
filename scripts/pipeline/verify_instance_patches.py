#!/usr/bin/env python3
"""Does the stored diff apply to `base_commit`, and does it land on the right tree?

Two questions, not one.  Applying cleanly only says the patch is well formed
against that base; it does not say the result is the snapshot we meant to put in
front of a reviewer.  So each sample is fetched at *both* commits, the patch is
applied for real, and the resulting tree hash is compared with
`review_commit^{tree}`.  Equal trees is the only evidence that an instance hands
a reviewer the code the human reviewer actually saw.

What can go wrong that construction does not cover: git's own apply rules (mode
changes, symlinks, submodules, binary files, CRLF), a commit that is no longer
reachable, and a repository that has since gone away.  Failure text is kept
verbatim.  One repository at a time per worker, removed afterwards.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def git(args: list[str], cwd: Path, timeout: int) -> tuple[int, str]:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                       text=True, timeout=timeout)
    return p.returncode, (p.stderr or p.stdout).strip()[:400]


def check_one(repo: str, base: str, review: str, patch: str, workdir: Path,
              timeout: int) -> dict:
    d = Path(tempfile.mkdtemp(dir=workdir))
    out = {"repo": repo, "base": base, "review": review, "fetch": None,
           "apply": None, "tree_match": None, "detail": "",
           "patch_bytes": len(patch.encode())}
    try:
        git(["init", "-q"], d, 60)
        git(["config", "core.autocrlf", "false"], d, 60)
        git(["remote", "add", "origin", f"https://github.com/{repo}.git"], d, 60)
        code, err = git(["fetch", "-q", "--depth", "1", "origin", base, review],
                        d, timeout)
        if code != 0:
            out.update(fetch=False, detail=err)
            return out
        out["fetch"] = True
        code, err = git(["checkout", "-q", base], d, timeout)
        if code != 0:
            out.update(apply=False, detail=f"checkout: {err}")
            return out
        (d / "instance.patch").write_text(patch, encoding="utf-8")
        code, err = git(["apply", "--whitespace=nowarn", "instance.patch"],
                        d, timeout)
        out["apply"] = code == 0
        if code != 0:
            out["detail"] = err
            code, err = git(["apply", "--3way", "--whitespace=nowarn",
                             "instance.patch"], d, timeout)
            out["apply_3way"] = code == 0
            if code != 0:
                out["detail_3way"] = err
                return out
        # The patch file must not become part of the tree being compared.
        (d / "instance.patch").unlink()
        git(["add", "-A"], d, timeout)
        code, produced = git(["write-tree"], d, timeout)
        if code != 0:
            out.update(tree_match=False, detail=f"write-tree: {produced}")
            return out
        code, expected = git(["rev-parse", f"{review}^{{tree}}"], d, timeout)
        if code != 0:
            out.update(tree_match=False, detail=f"rev-parse: {expected}")
            return out
        out["tree_match"] = produced.strip() == expected.strip()
        out["produced_tree"] = produced.strip()
        out["expected_tree"] = expected.strip()
        if not out["tree_match"]:
            _, diff = git(["diff", "--stat", "HEAD", review], d, timeout)
            out["detail"] = f"tree differs; base..review stat: {diff[:200]}"
        return out
    except subprocess.TimeoutExpired:
        out["detail"] = "timeout"
        return out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(f"file:{args.store}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT repo, COALESCE(merge_base_sha, base_sha), review_sha, patch, "
        "bytes FROM patches WHERE status='ok'").fetchall()
    random.seed(args.seed)
    # Stratify by size: a big diff is where mode changes and binaries live.
    rows.sort(key=lambda r: r[4])
    band = max(1, len(rows) // 4)
    picked = []
    for i in range(4):
        chunk = rows[i * band:(i + 1) * band] if i < 3 else rows[3 * band:]
        picked += random.sample(chunk, min(len(chunk), args.sample // 4))
    print(f"{len(rows)} stored, checking {len(picked)}", file=sys.stderr)

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(check_one, r[0], r[1], r[2], r[3], args.workdir,
                          args.timeout) for r in picked]
        for k, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if k % 20 == 0:
                print(f"  {k}/{len(picked)} {time.time() - t0:.0f}s", file=sys.stderr)
    with args.output.open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(1 for r in results if r["apply"])
    ok3 = sum(1 for r in results if r["apply"] or r.get("apply_3way"))
    tree = sum(1 for r in results if r["tree_match"])
    nofetch = sum(1 for r in results if r["fetch"] is not True)
    bad = [r for r in results if not r["tree_match"]]
    print(json.dumps({
        "checked": len(results),
        "applies_clean": ok,
        "applies_with_3way": ok3,
        "tree_matches_review_commit": tree,
        "fetch_failed": nofetch,
        "failures": bad[:10],
        "elapsed_seconds": round(time.time() - t0, 1),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
