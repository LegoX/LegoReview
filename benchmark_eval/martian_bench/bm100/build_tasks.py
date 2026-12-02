#!/usr/bin/env python3
"""Build Harbor task directories for `Lego-X/LegoReview-Bench`.

The output uses the shared review-task layout, so the
existing runner, collector and scorer take it unchanged:

    <out>/<instance_id>/
        task.toml
        instruction.md
        metadata.json              golden_url joins trials back to goldens
        tests/test.sh              the review-json execution contract
        environment/Dockerfile
        environment/docker-compose.yaml
        environment/bundle/        inputs/, sources/, protocol/, tools/

WHAT IS DIFFERENT FROM THE MARTIAN BUILDER, and why.

Martian's Dockerfile clones from GitHub at build time and gates the result on
`git patch-id`. benchmark100 ships no upstream: each instance is a
sha256-addressed tarball of exactly the blobs its two snapshots need, plus
per-file inventories carrying both the sha256 and the Git blob oid. So the image
restores from the bundle instead of cloning, and the gate is stronger than
Martian's -- `tools/restore_instance.py` verifies every blob's length, sha256
AND Git oid before writing it, and the build then checks that `git ls-files
--stage` over the assembled tree reproduces the frozen inventory entry for
entry. A patch-id gate proves the diff matches; this proves every byte of both
snapshots matches.

Each task bundles its bound inputs, source archive, review protocol and restore
tool. The evaluator reads the reference findings on the host for scoring.

The restore and the git assembly happen in ONE `RUN`, and the bundle and the
restored staging tree are deleted inside that same layer. Otherwise the deleted
bytes survive in the layer below and every image carries two extra copies of
the repository.

The agent receives the rollout task template, P0--P3 priorities and the
review.json verifier. Annotation protocols and reference labels stay host-side.

Usage:
    python -m benchmark_eval.martian_bench.bm100.build_tasks \
        --dataset <snapshot> --out-dir <dir> [--instances ids.txt] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

from ..config import PROJECT_ROOT
from ..tasks.build_tasks import prebuilt_image_tag

REVIEW_PROMPT = PROJECT_ROOT / "templates/openhands_codereview/instruction.md"
REVIEW_JSON_TEST = (
    PROJECT_ROOT / "benchmark_eval/martian_bench/templates/review_json_test.sh"
)
CONTRACT_FILES = {
    "review": (REVIEW_PROMPT, REVIEW_JSON_TEST, "review-json"),
}
NO_TITLE = "(not available)"
NO_DESCRIPTION = (
    "No pull request description is available for this change. Review the diff "
    "on its own\nterms: judge the code against what the surrounding repository "
    "shows it must do, not\nagainst a stated intent."
)

def _bound_paths(node: Any) -> set[str]:
    """Every `path` bound anywhere in input.json, however deeply nested."""
    found: set[str] = set()
    if isinstance(node, dict):
        if isinstance(node.get("path"), str):
            found.add(node["path"])
        for value in node.values():
            found |= _bound_paths(value)
    elif isinstance(node, list):
        for value in node:
            found |= _bound_paths(value)
    return found


def pr_context(row: Mapping[str, Any]) -> tuple[str, str]:
    """(title, description) for the prompt, falling back to the old wording."""
    def text(value: Any) -> str:
        if value is None or isinstance(value, float) and math.isnan(value):
            return ""
        if not isinstance(value, str):
            raise ValueError("PR context must be text or null")
        return value.strip()

    title = text(row.get("pr_title")) or text(row.get("title"))
    body = text(row.get("pr_description")) or text(row.get("body"))
    return (title or NO_TITLE, body or NO_DESCRIPTION)


TASK_TOML = """[metadata]
author_name = "LegoReview"
author_email = "lego-review@example.invalid"
difficulty = "medium"
category = "code-review"
tags = ["code-review", "benchmark100", "review-json"]

[verifier]
timeout_sec = 600

[agent]
timeout_sec = 2400
user = 0

[environment]
build_timeout_sec = 3600.0
cpus = 2
memory = '8G'
storage = '20G'
"""

COMPOSE = """services:
  main:
    user: "0:0"
    extra_hosts:
      - "host.docker.internal:host-gateway"
"""

# Compares the assembled working tree against the frozen inventory through Git's
# own index, so mode and blob identity are both covered in one pass. `files` is
# the whole expected set: `unavailable` entries (submodules, LFS pointers whose
# object was not collectable) are by construction absent from the bundle, and
# restore_instance.py never writes them.
GATE = r"""
import json, subprocess, sys
inventory = json.load(open(sys.argv[1]))
raw = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd="/workspace")
actual = {}
for item in raw.split(b"\0"):
    if not item:
        continue
    head, name = item.split(b"\t", 1)
    mode, oid, _stage = head.decode().split()
    actual[name.decode()] = (mode, oid)
expected = {e["path"]: (e["mode"], e["oid"]) for e in inventory["files"]}
if actual != expected:
    missing = sorted(set(expected) - set(actual))[:5]
    extra = sorted(set(actual) - set(expected))[:5]
    changed = sorted(
        p for p in set(actual) & set(expected) if actual[p] != expected[p]
    )[:5]
    sys.exit(
        f"ERROR: {sys.argv[2]} tree differs from frozen inventory: "
        f"{len(actual)} vs {len(expected)} entries; "
        f"missing={missing} extra={extra} changed={changed}"
    )
print(f"{sys.argv[2]} tree verified against inventory: {len(actual)} files")
"""

DOCKERFILE = """FROM python:3.12-slim

RUN apt-get update && \\
    apt-get install -y --no-install-recommends \\
        git ca-certificates curl bash && \\
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# The bundle carries only model-visible inputs. The reference annotations are
# never copied into any image -- they are the answer key.
COPY bundle /bundle
COPY gate.py /bundle/gate.py

# One layer: restore, assemble, verify, and delete the sources. Split across
# layers the deleted trees would still ship inside the image.
#
# `git add -A --force` is load-bearing, not defensive. Git applies .gitignore
# only to *untracked* paths, so an upstream repo can and does track files its
# own .gitignore names -- preact's .gitignore line 5 is `*/package-lock.json`
# while benches/ and demo/ package-lock.json are both tracked; rubocop ignores
# bin/ but tracks bin/console and bin/setup. We `git init` an empty repo, so
# every path is untracked and a plain `add -A` silently drops exactly those
# files. The frozen inventory, not .gitignore, is the authority on what the
# repository contains. Without --force the gate below correctly fails the
# build (313 vs 315 entries for BCR-0930).
#
# `.git/info/attributes` with `* !text !eol` is load-bearing for the same
# reason, one level deeper. A repo's own .gitattributes can declare eol
# normalization that its *already-committed* blobs do not satisfy, because git
# never retroactively renormalizes history: jq says `* text=auto eol=lf` while
# its vendored src/decNumber/*.c are stored with CRLF. `git add` would apply
# that filter and write LF blobs, so the index oid would differ from the oid
# the inventory froze -- 216 paths, none missing, 24 with the wrong content.
# $GIT_DIR/info/attributes outranks any in-tree .gitattributes, so this
# neutralizes the filter. It must be `!text` (unspecified), NOT `-text`:
# `-text` marks every path binary and `git diff` would then print "Binary files
# differ", hiding the change from the model. `!text` restores git's ordinary
# content-based binary detection, so the diff stays textual and `git status`
# stays clean.
RUN set -eu; \\
    python3 /bundle/tools/restore_instance.py \\
      --dataset /bundle --instance-id {instance_id} --output /restored; \\
    cp -a /restored/baseline/. /workspace/; \\
    git init --quiet /workspace; \\
    git config --global --add safe.directory /workspace; \\
    git -C /workspace config user.email "reviewer@lego-review"; \\
    git -C /workspace config user.name "reviewer"; \\
    git -C /workspace config core.autocrlf false; \\
    printf '* !text !eol\\n' > /workspace/.git/info/attributes; \\
    git -C /workspace add -A --force; \\
    python3 /bundle/gate.py /restored/baseline.inventory.json baseline; \\
    git -C /workspace commit --quiet -m "base state" --allow-empty; \\
    find /workspace -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {{}} +; \\
    cp -a /restored/target/. /workspace/; \\
    git -C /workspace add -A --force; \\
    python3 /bundle/gate.py /restored/target.inventory.json target; \\
    git -C /workspace reset --quiet --mixed HEAD; \\
    git -C /workspace ls-files --others -z | \\
      xargs -0 -r git -C /workspace -c advice.addEmbeddedRepo=false add \\
        --intent-to-add --force --; \\
    git -C /workspace diff --cached --quiet || \\
      (echo "ERROR: review changes leaked into the staged diff"; exit 1); \\
    DIFF_RC=0; git -C /workspace diff --quiet || DIFF_RC=$?; \\
    test "$DIFF_RC" = 1 || \\
      (echo "ERROR: target diff is not visible through plain git diff"; exit 1); \\
    VISIBLE=$(git -C /workspace diff --name-only -z | tr -cd '\\000' | wc -c); \\
    test "$VISIBLE" = "{n_changed}" || \\
      (echo "ERROR: visible file count $VISIBLE != {n_changed}"; exit 1); \\
    echo "model-visible benchmark100 diff verified: files=$VISIBLE"; \\
    rm -rf /bundle /restored

CMD ["sh", "-c", "sleep infinity"]
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _instruction(
    repo: str, contract: str = "review", title: str = NO_TITLE,
    description: str = NO_DESCRIPTION,
) -> str:
    """Fill the rollout template with the upstream PR context."""
    if contract == "review":
        template = REVIEW_PROMPT.read_text()
        for placeholder in ("{repo}", "{pr_title}", "{pr_description}"):
            if placeholder not in template:
                raise ValueError(f"{REVIEW_PROMPT} has no {placeholder} placeholder")
        return (
            template.replace("{repo}", repo)
            .replace("{pr_title}", title)
            .replace("{pr_description}", description)
        )
    raise ValueError(f"unknown contract: {contract!r}")


def build_one(
    dataset: Path,
    row: dict[str, Any],
    out_dir: Path,
    contract: str,
) -> dict[str, Any]:
    if contract not in CONTRACT_FILES:
        raise ValueError(f"unknown contract: {contract!r}")
    prompt_path, verifier_path, output_schema = CONTRACT_FILES[contract]
    instance_id = str(row["instance_id"])
    task_dir = out_dir / instance_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    environment = task_dir / "environment"
    bundle = environment / "bundle"
    (bundle / "inputs" / instance_id).mkdir(parents=True)
    (bundle / "sources").mkdir(parents=True)
    (bundle / "tools").mkdir(parents=True)
    (bundle / "protocol").mkdir(parents=True)

    # Copy input.json and the dataset files it binds for task restoration.
    input_json = dataset / "inputs" / instance_id / "input.json"
    shutil.copyfile(input_json, bundle / "inputs" / instance_id / "input.json")
    shared = {
        f"sources/{instance_id}.tar.gz",
        "tools/restore_instance.py",
        "protocol/instruction.md",
    }
    bound_input = json.loads(input_json.read_text())
    for rel in sorted(_bound_paths(bound_input)):
        if rel in shared:
            continue  # copied below, verified against its own binding
        if not rel.startswith(f"inputs/{instance_id}/"):
            # Fail closed: a binding the bundle does not know how to carry is
            # the same silent 0/75 waiting to happen.
            raise ValueError(
                f"{instance_id}: input.json binds {rel!r}, outside the bundle"
            )
        (bundle / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dataset / rel, bundle / rel)
    archive = dataset / "sources" / f"{instance_id}.tar.gz"
    shutil.copyfile(archive, bundle / "sources" / f"{instance_id}.tar.gz")
    shutil.copyfile(dataset / "tools" / "restore_instance.py",
                    bundle / "tools" / "restore_instance.py")
    shutil.copyfile(dataset / "protocol" / "instruction.md",
                    bundle / "protocol" / "instruction.md")

    # restore_instance.py re-verifies these bindings against the copies, so a
    # truncated copy fails the image build rather than producing a wrong tree.
    declared = row["source_archive"]
    if _sha256(bundle / "sources" / f"{instance_id}.tar.gz") != declared["sha256"]:
        raise ValueError(
            f"{instance_id}: source archive copy does not match its binding"
        )

    (environment / "gate.py").write_text(GATE.lstrip("\n"))
    changed_files = (
        row["changed_files"] if "changed_files" in row else bound_input["changed_files"]
    )
    n_changed = len(list(changed_files))
    (environment / "Dockerfile").write_text(
        DOCKERFILE.format(instance_id=instance_id, n_changed=n_changed)
    )
    (environment / "docker-compose.yaml").write_text(COMPOSE)

    title, description = pr_context(row)
    instruction = _instruction(str(row["repo"]), contract, title, description)
    (task_dir / "instruction.md").write_text(instruction)
    # This is a prebuilt-image task (see tasks.build_tasks.prebuilt_image_tag);
    # the tag hashes environment/ (bundle included), so it changes whenever
    # the frozen inputs or the assembly recipe change.
    docker_image = prebuilt_image_tag(
        "lego-review-bm100", instance_id, environment, contract
    )
    task_toml = TASK_TOML
    if docker_image:
        task_toml = task_toml.replace(
            "[environment]\n", f'[environment]\ndocker_image = "{docker_image}"\n'
        )
    (task_dir / "task.toml").write_text(task_toml)
    (task_dir / "tests").mkdir()
    shutil.copyfile(verifier_path, task_dir / "tests" / "test.sh")
    (task_dir / "tests" / "test.sh").chmod(0o755)

    metadata = {
        "instance_id": instance_id,
        "task_id": instance_id,
        "repo": str(row["repo"]),
        "kind": "pr",
        "ref": int(row["pr_number"]),
        "base": str(row["base_commit"]),
        "head": str(row["review_commit"]),
        # The join key. score_job.py keys its goldens on this exact string, and
        # collect.py reads it back off each trial; golden.py writes the same
        # `pr_url` as its top-level key.
        "golden_url": str(row["pr_url"]),
        "n_gold": None,  # depends on the selection (all vs substantive)
        "golden_changed_files": n_changed,
        "builder_profile": "review-json",
        "workspace_mode": "bundle-restore-uncommitted-diff",
        "output_schema": output_schema,
        "prompt_path": str(prompt_path),
        "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
        "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "az_comment": None,
        "benchmark": "LegoReview-Bench",
        "contract": contract,
        # provenance of the prompt's PR text: the body is the exact upstream
        # Markdown, but its version was not reconstructed as of the review
        # cutoff, so a later edit could in principle describe the fix.
        "pr_description_status": row.get("pr_description_status"),
        "pr_metadata_version_status": row.get("pr_metadata_version_status"),
        "pr_metadata_collected_at": str(row.get("pr_metadata_collected_at") or ""),
        **({"docker_image": docker_image} if docker_image else {}),
        "description_status": str(
            row.get("description_status") or bound_input["description_status"]
        ),
        "baseline_status": str(
            row.get("baseline_status") or bound_input["baseline_status"]
        ),
        "target_status": str(row.get("target_status") or bound_input["target_status"]),
        "source_archive_sha256": declared["sha256"],
    }
    (task_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--contract", default="review", choices=("review",))
    parser.add_argument("--instances", type=Path,
                        help="file of instance ids, one per line")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)

    import pyarrow.parquet as pq  # noqa: PLC0415

    prompt_path, verifier_path, _schema = CONTRACT_FILES[args.contract]
    if not verifier_path.is_file():
        raise SystemExit(f"missing verifier template: {verifier_path}")
    if not prompt_path.is_file():
        raise SystemExit(f"missing {args.contract} prompt: {prompt_path}")

    with pq.ParquetFile(args.dataset / "data/test.parquet") as split:
        rows = split.read(columns=[
            "instance_id", "repo", "pr_number", "pr_url", "base_commit",
            "review_commit", "source_archive", "pr_title", "pr_description",
            "title", "body", "changed_files", "description_status", "baseline_status",
            "target_status", "pr_description_status", "pr_metadata_version_status",
            "pr_metadata_collected_at",
        ]).to_pylist()
    if args.instances:
        wanted = [
            line.strip()
            for line in args.instances.read_text().splitlines()
            if line.strip()
        ]
        index = {str(row["instance_id"]): row for row in rows}
        missing = [i for i in wanted if i not in index]
        if missing:
            raise SystemExit(f"unknown instance ids: {missing}")
        rows = [index[i] for i in wanted]
    if args.limit:
        rows = rows[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    built = []
    for row in rows:
        metadata = build_one(args.dataset, row, args.out_dir, args.contract)
        built.append(metadata)
        print(
            f"built {metadata['instance_id']:<10} {metadata['repo']:<32} "
            f"{metadata['golden_changed_files']:3d} changed files",
            file=sys.stderr,
        )
    (args.out_dir / "build_manifest.json").write_text(
        json.dumps(built, indent=2) + "\n"
    )
    print(f"{len(built)} tasks -> {args.out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
