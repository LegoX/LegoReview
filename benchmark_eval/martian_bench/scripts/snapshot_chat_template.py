"""Snapshot the checkpoint chat template for local evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

POLICY = "qwen35-checkpoint-default"
GENERATION_MARKER = "{%- if add_generation_prompt %}"
THINKING_PREFIX = "{{- '<think>\\n' }}"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_template(source: str) -> None:
    if source.count(GENERATION_MARKER) != 1:
        raise ValueError("Expected exactly one generation-prompt block")
    _, generation = source.split(GENERATION_MARKER)
    if generation.count(THINKING_PREFIX) != 1:
        raise ValueError("Checkpoint does not have the expected stock thinking prefix")
    if "'<think>\\n\\n</think>\\n\\n'" not in generation:
        raise ValueError("Expected the stock non-thinking branch")


def write_identical_or_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace a different artifact: {path}")
        return
    with path.open("xb") as handle:
        handle.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    source = args.source.read_bytes()
    validate_template(source.decode())
    record = {
        "schema_version": 1,
        "policy": POLICY,
        "model": args.model,
        "checkpoint": str(args.source.parent),
        "source_path": str(args.source),
        "source_sha256": sha256(source),
        "output_path": str(args.output),
        "output_sha256": sha256(source),
        "tokenizer_sha256": sha256(
            (args.source.parent / "tokenizer.json").read_bytes()
        ),
        "generator_sha256": sha256(Path(__file__).read_bytes()),
        "generation_suffix": "<|im_start|>assistant\n<think>\n",
        "change": "None; byte-identical checkpoint template",
    }
    # Validate all existing artifacts before creating either new file.
    manifest = args.output.with_suffix(".manifest.json")
    manifest_bytes = (json.dumps(record, indent=2) + "\n").encode()
    for path, content in [(args.output, source), (manifest, manifest_bytes)]:
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Existing deployment artifact differs: {path}")
    write_identical_or_new(args.output, source)
    write_identical_or_new(manifest, manifest_bytes)
    print(args.output)


if __name__ == "__main__":
    main()
