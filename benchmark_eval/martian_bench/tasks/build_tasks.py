#!/usr/bin/env python3
"""Build Martian ``instances.jsonl`` records into Harbor tasks.

The review prompt presents an uncommitted PR diff and writes
``/workspace/review.json``.
OpenHands consumes the generated task directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

from ..config import PROJECT_ROOT

BENCH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INSTANCES = BENCH_ROOT / "instances.jsonl"
REVIEW_PROMPT = PROJECT_ROOT / "templates/openhands_codereview/instruction.md"
DEFAULT_OUT = BENCH_ROOT / "results/tasks_review_trainaligned"
VERIFY_REVIEW_JSON_PATH = BENCH_ROOT / "templates/review_json_test.sh"
CONTRACTS = ("review",)
CONTRACT_SCHEMA = {"review": "review-json"}
DOCKER_UNCOMMITTED = r"""FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git ca-certificates curl bash && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Every Martian target is public.  Keep credentials out of build arguments,
# logs, cache metadata, and image layers by cloning anonymously.
RUN git clone --quiet --filter=blob:none https://github.com/{repo}.git /workspace

{fetch_pr}RUN git fetch origin {base} || git cat-file -e {base}^{{commit}}
RUN git fetch origin {head} || git cat-file -e {head}^{{commit}}

# GitHub's Files changed view is merge-base..head.  A two-point base..head
# diff creates phantom reverse changes when metadata base is ahead of the
# actual merge base.
RUN set -eu; \
    MB=$(git merge-base {base} {head}); \
    printf '%s' "$MB" > /tmp/mb.txt; \
    echo "merge_base=$MB metadata_base={base}"; \
    git diff "$MB" {head} --binary > /tmp/pr.diff

{patch_id_gate}

RUN set -eu; \
    git -c advice.detachedHead=false checkout --quiet "$(cat /tmp/mb.txt)"; \
    git config user.email "reviewer@lego-review"; \
    git config user.name "reviewer"; \
    git checkout --quiet --orphan clean; \
    git add -A; \
    git commit --quiet -m "base state" --allow-empty
RUN git remote remove origin 2>/dev/null || true

# Apply through the index so added files are part of the exact target tree.
# Never use --reject: a partial tree would evaluate a different patch.
RUN git apply --index --allow-empty /tmp/pr.diff || \
    git apply --3way --index --allow-empty /tmp/pr.diff || \
    (echo "ERROR: PR diff did not apply cleanly"; \
     git apply --verbose --allow-empty /tmp/pr.diff 2>&1 || true; \
     exit 1)

# Hard gate: the applied filesystem must be byte-for-byte the reviewed head
# tree.  Afterwards expose every change as an unstaged diff.  Intent-to-add is
# applied only to untracked paths: `git add -N --all` would accidentally stage
# tracked deletions and hide them from plain `git diff`.
RUN set -eu; \
    EXPECTED_TREE=$(git rev-parse {head}^{{tree}}); \
    ACTUAL_TREE=$(git write-tree); \
    test "$ACTUAL_TREE" = "$EXPECTED_TREE" || \
      (echo "ERROR: applied tree $ACTUAL_TREE != target tree $EXPECTED_TREE"; exit 1); \
    git ls-files --stage | \
      awk '$1 == "160000" {{tab=index($0, "\t"); print $2 substr($0, tab)}}' \
      > /tmp/target-gitlinks; \
    git reset --mixed HEAD; \
    while IFS="$(printf '\t')" read -r oid path; do \
      test -n "$path" || continue; \
      if test -d "$path"; then rmdir "$path"; fi; \
      mkdir -p "$path"; \
      git -C "$path" init --quiet; \
      printf '%s\n' "$oid" > "$path/.git/HEAD"; \
    done < /tmp/target-gitlinks; \
    git ls-files --others -z | \
      xargs -0 -r git -c advice.addEmbeddedRepo=false add \
        --intent-to-add --force --; \
    git diff --cached --quiet || \
      (echo "ERROR: review changes leaked into the staged diff"; exit 1); \
    DIFF_RC=0; git diff --quiet || DIFF_RC=$?; \
    test "$DIFF_RC" = 1 || \
      (echo "ERROR: target diff is not visible through plain git diff"; exit 1)

{visible_diff_gate}

RUN rm -f /tmp/pr.diff /tmp/mb.txt /tmp/target-gitlinks

CMD ["sh", "-c", "sleep infinity"]
"""

COMPOSE_YAML = """services:
  main:
    user: "0:0"
    extra_hosts:
      - "host.docker.internal:host-gateway"
"""


ENTRYPOINT_SH = """#!/usr/bin/env bash
for d in /logs/agent /logs/verifier /logs; do
  [ -d "$d" ] && chmod 777 "$d" 2>/dev/null || true
done
exec "$@"
"""


def prebuilt_image_tag(prefix: str, name: str, env_dir: Path, contract: str) -> str:
    """Content-addressed image tag for a task's environment directory.

    Review tasks are prebuilt-image tasks (`docker_image` in task.toml), the way
    the classifier line has always run: the image is built once by
    scripts/prebuild_images.py and Harbor only starts containers from it.
    Building inside Harbor means every trial builds; at concurrency 16 that
    is 16 multi-GB clones and unpacks racing on one daemon before the first
    LLM call, which is the contention the rollout line hit and worked around
    the same way. The tag carries a hash of the environment directory, so a
    stale image can never masquerade as the current task.
    """
    digest = hashlib.sha256()
    for child in sorted(p for p in env_dir.rglob("*") if p.is_file()):
        relative = child.relative_to(env_dir).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(child.read_bytes())
    repo = re.sub(r"[^a-z0-9._-]", "-", name.lower()).strip("._-")
    return f"{prefix}/{repo}:{contract}-{digest.hexdigest()[:12]}"


def _task_toml(profile: str, docker_image: str | None = None) -> str:
    timeout = 2400
    tags = '["code-review", "martian-bench", "review-json"]'
    image_line = f'docker_image = "{docker_image}"\n' if docker_image else ""
    return f"""[metadata]
author_name = "LegoReview"
author_email = "lego-review@example.invalid"
difficulty = "medium"
category = "code-review"
tags = {tags}

[verifier]
timeout_sec = 600

[agent]
timeout_sec = {timeout}
user = 0

[environment]
{image_line}build_timeout_sec = 1800.0
cpus = 2
memory = '8G'
storage = '20G'
"""


def slugify(record: dict[str, Any]) -> str:
    return record["repo"].replace("/", "__") + f"__{record['ref']}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch_pr(record: dict[str, Any]) -> str:
    if record.get("kind") == "pr":
        ref = record["ref"]
        return f"RUN git fetch origin pull/{ref}/head:pr_{ref} || true\n"
    return ""


def _patch_id_gate(record: dict[str, Any]) -> str:
    expected = record.get("golden_patch_id")
    if not expected:
        return ""
    if not isinstance(expected, str) or len(expected) != 40:
        raise ValueError(f"invalid golden_patch_id for {slugify(record)}: {expected!r}")
    return (
        "RUN set -eu; \\\n"
        "    ACTUAL_PATCH_ID=$(git patch-id --stable < /tmp/pr.diff | "
        "awk 'NR == 1 {print $1}'); \\\n"
        f'    test "$ACTUAL_PATCH_ID" = "{expected}" || \\\n'
        '      (echo "ERROR: exposed patch $ACTUAL_PATCH_ID != Martian '
        f'golden patch {expected}"; exit 1)\n'
    )


def _visible_diff_gate(record: dict[str, Any]) -> str:
    expected = record.get("golden_patch_id")
    if not expected:
        return ""
    if not isinstance(expected, str) or len(expected) != 40:
        raise ValueError(f"invalid golden_patch_id for {slugify(record)}: {expected!r}")
    file_check = ""
    expected_files = record.get("golden_changed_files")
    if expected_files is not None:
        if not isinstance(expected_files, int) or expected_files < 0:
            raise ValueError(
                f"invalid golden_changed_files for {slugify(record)}: "
                f"{expected_files!r}"
            )
        file_check = (
            "    ACTUAL_FILES=$(git diff --name-only -z | "
            "tr -cd '\\000' | wc -c); \\\n"
            f'    test "$ACTUAL_FILES" = "{expected_files}" || \\\n'
            '      (echo "ERROR: model-visible file count $ACTUAL_FILES != '
            f'Martian golden count {expected_files}"; exit 1); \\\n'
        )
    return (
        "RUN set -eu; \\\n"
        "    VISIBLE_PATCH_ID=$(git diff --binary | git patch-id --stable | "
        "awk 'NR == 1 {print $1}'); \\\n"
        f'    test "$VISIBLE_PATCH_ID" = "{expected}" || \\\n'
        '      (echo "ERROR: model-visible patch $VISIBLE_PATCH_ID != Martian '
        f'golden patch {expected}"; exit 1); \\\n'
        f"{file_check}"
        '    echo "model-visible Martian diff verified: '
        'patch=$VISIBLE_PATCH_ID files=${ACTUAL_FILES:-unknown}"\n'
    )


def clean_pr_text(text: str | None, max_chars: int) -> str:
    """Title/description cleaner, byte-for-byte the rollout's.

    Copied from scripts/pipeline/harbor_task_template.py (the rollout renderer);
    tests/unit/test_martian_contract.py asserts the two agree. The task text
    is only train-aligned if the same cleaning and the same caps (300 for the
    title, 4000 for the description) are applied here.
    """
    value = text or ""
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", value)
    value = re.sub(r"<img[^>]*>", "", value)
    value = re.sub(r"<a\s[^>]*>|</a>", "", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    value = value.strip()
    if len(value) > max_chars:
        value = value[:max_chars].rstrip() + "\n...(truncated)"
    return value


def _review_instruction(record: dict[str, Any], template: str) -> str:
    """Render the training template exactly as the rollout did.

    Same placeholder order and the same sequential str.replace as
    scripts/pipeline/harbor_task_template.render; nothing is appended.
    """
    return (
        template.replace("{repo}", str(record["repo"]))
        .replace("{pr_title}", clean_pr_text(record.get("title"), 300))
        .replace("{pr_description}", clean_pr_text(record.get("body"), 4000))
    )


def _write_task(
    record: dict[str, Any],
    *,
    out_dir: Path,
    profile: str,
    prompt_text: str | None,
    prompt_path: Path | None,
    contract: str = "review",
) -> str:
    slug = slugify(record)
    task_dir = out_dir / slug
    environment_dir = task_dir / "environment"
    tests_dir = task_dir / "tests"
    environment_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    assert prompt_text is not None
    instruction = _review_instruction(record, prompt_text)
    dockerfile = DOCKER_UNCOMMITTED
    verifier = VERIFY_REVIEW_JSON_PATH.read_text()
    workspace_mode = "merge-base-uncommitted-diff"
    output_schema = CONTRACT_SCHEMA[contract]

    (task_dir / "instruction.md").write_text(instruction)
    (environment_dir / "Dockerfile").write_text(
        dockerfile.format(
            repo=record["repo"],
            base=record["base"],
            head=record["head"],
            fetch_pr=_fetch_pr(record),
            patch_id_gate=_patch_id_gate(record),
            visible_diff_gate=_visible_diff_gate(record),
        )
    )
    (environment_dir / "docker-compose.yaml").write_text(COMPOSE_YAML)
    (environment_dir / "entrypoint.sh").write_text(ENTRYPOINT_SH)
    (tests_dir / "test.sh").write_text(verifier)
    docker_image = prebuilt_image_tag(
        "lego-review-martian", slug, environment_dir, contract
    )
    (task_dir / "task.toml").write_text(_task_toml(profile, docker_image))

    metadata = {
        "instance_id": slug,
        "task_id": slug,
        "repo": record["repo"],
        "kind": record["kind"],
        "ref": record["ref"],
        "base": record["base"],
        "head": record["head"],
        "golden_url": record["golden_url"],
        "n_gold": record["n_gold"],
        "golden_patch_id": record.get("golden_patch_id"),
        "golden_changed_files": record.get("golden_changed_files"),
        "builder_profile": profile,
        "workspace_mode": workspace_mode,
        "output_schema": output_schema,
        "prompt_path": str(prompt_path) if prompt_path else None,
        "prompt_sha256": _sha256(prompt_path) if prompt_path else None,
    }
    metadata["contract"] = contract
    metadata["instruction_sha256"] = hashlib.sha256(instruction.encode()).hexdigest()
    metadata["docker_image"] = docker_image
    if "az_comment" in record:
        metadata["az_comment"] = record.get("az_comment")
    (task_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    return slug


def _load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
        required = {"repo", "kind", "ref", "base", "head", "golden_url", "n_gold"}
        missing = sorted(required.difference(record))
        if missing:
            raise ValueError(f"missing {missing} at {path}:{line_number}")
        records.append(record)
    return records


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def build_tasks(
    records: Iterable[dict[str, Any]],
    *,
    out_dir: Path,
    profile: str,
    prompt_path: Path | None = None,
    contract: str = "review",
) -> list[str]:
    prompt_text: str | None = None
    if contract not in CONTRACTS:
        raise ValueError(f"unknown contract: {contract!r}; choose from {CONTRACTS}")
    if profile != "review-json":
        raise ValueError(f"unknown builder profile: {profile}")
    prompt_path = prompt_path or REVIEW_PROMPT
    if not prompt_path.is_file():
        raise ValueError(f"prompt does not exist: {prompt_path}")
    prompt_text = prompt_path.read_text()

    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _write_task(
            record,
            out_dir=out_dir,
            profile=profile,
            prompt_text=prompt_text,
            prompt_path=prompt_path,
            contract=contract,
        )
        for record in records
    ]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", default=str(DEFAULT_INSTANCES))
    parser.add_argument(
        "--profile",
        choices=("review-json",),
        default="review-json",
    )
    parser.add_argument(
        "--contract",
        choices=CONTRACTS,
        default="review",
        help="Review task contract (priority P0-P3).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help=f"default: {REVIEW_PROMPT}",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=f"default: {DEFAULT_OUT}",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--only", nargs="*", help="slug substrings")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild into a temp dir and compare its content hash with --out "
        "instead of writing (how the review task set is verified against its "
        "config_contract pin)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        instances = _resolve_project_path(args.instances)
        default_out = DEFAULT_OUT
        default_prompt = REVIEW_PROMPT
        out_dir = _resolve_project_path(args.out or default_out)
        prompt_path = (
            _resolve_project_path(args.prompt or default_prompt)
            if args.profile == "review-json"
            else None
        )
        records = _load_records(instances)
        if args.only:
            records = [
                record
                for record in records
                if any(fragment in slugify(record) for fragment in args.only)
            ]
        if args.limit is not None:
            if args.limit < 0:
                raise ValueError("--limit must be non-negative")
            records = records[: args.limit]
        if args.check:
            import tempfile  # noqa: PLC0415

            from ..config_contract import hash_path  # noqa: PLC0415

            if not out_dir.is_dir():
                print(f"{out_dir} does not exist", file=sys.stderr)
                return 2
            with tempfile.TemporaryDirectory() as tmp:
                probe = Path(tmp) / "rebuilt"
                _build_with_manifest(
                    records, probe, args, instances, prompt_path
                )
                want, got = hash_path(probe), hash_path(out_dir)
            print(f"rebuilt  {want}")
            print(f"on disk  {got}")
            if want != got:
                print(
                    "MISMATCH: the task set on disk is not what this script builds",
                    file=sys.stderr,
                )
                return 1
            print("match")
            return 0
        if args.clean and out_dir.exists():
            if out_dir in {PROJECT_ROOT, BENCH_ROOT, Path("/")}:
                raise ValueError(f"refusing to clean broad path: {out_dir}")
            shutil.rmtree(out_dir)
        built = _build_with_manifest(records, out_dir, args, instances, prompt_path)
        print(
            f"built {len(built)} {args.profile} tasks -> {out_dir}",
            file=sys.stderr,
        )
        return 0
    except (OSError, ValueError) as exc:
        print(f"build_tasks: {exc}", file=sys.stderr)
        return 2


def _build_with_manifest(
    records: list[dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    instances: Path,
    prompt_path: Path | None,
) -> list[str]:
    built = build_tasks(
        records,
        out_dir=out_dir,
        profile=args.profile,
        prompt_path=prompt_path,
        contract=args.contract,
    )
    manifest: dict[str, Any] = {
        "builder_version": 2,
        "profile": args.profile,
        "instances": str(instances),
        "instances_sha256": _sha256(instances),
        "prompt": str(prompt_path) if prompt_path else None,
        "prompt_sha256": _sha256(prompt_path) if prompt_path else None,
        "n_tasks": len(built),
        "tasks": built,
    }
    manifest["contract"] = args.contract
    manifest["output_schema"] = CONTRACT_SCHEMA[args.contract]
    (out_dir / ".martian_tasks_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return built


if __name__ == "__main__":
    raise SystemExit(main())
