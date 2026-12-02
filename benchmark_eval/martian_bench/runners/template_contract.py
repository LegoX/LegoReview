"""Bind local checkpoint evaluations to their actual generation template."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from ..scripts.snapshot_chat_template import POLICY, sha256

GENERATION_SUFFIX = "<|im_start|>assistant\n<think>\n"


def load_template_manifest(
    path: Path, checkpoint: str, model: str,
) -> dict:
    record = json.loads(path.read_text())
    if (
        record.get("schema_version") != 1
        or record.get("policy") != POLICY
        or record.get("checkpoint") != checkpoint
        or record.get("model") != model
        or record.get("generation_suffix") != GENERATION_SUFFIX
        or record.get("source_path") != str(Path(checkpoint) / "chat_template.jinja")
    ):
        raise ValueError("Chat template manifest does not match this deployment")
    template = path.with_name(path.name.removesuffix(".manifest.json") + ".jinja")
    if sha256(template.read_bytes()) != record["output_sha256"]:
        raise ValueError("Chat template snapshot hash mismatch")
    if record["output_sha256"] != record["source_sha256"]:
        raise ValueError("Original checkpoint template must be byte-identical")
    generator = Path(__file__).parents[1] / "scripts/snapshot_chat_template.py"
    if sha256(generator.read_bytes()) != record["generator_sha256"]:
        raise ValueError("Chat template generator hash mismatch")
    return {
        **record, "manifest_path": str(path),
        "manifest_sha256": sha256(path.read_bytes()),
    }


def _post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def probe_template(
    base_url: str, model: str,
) -> dict:
    """Use vLLM's own message processing, tokenizer, and template rendering."""
    root = base_url.removesuffix("/v1").rstrip("/")
    sentinel = "LEGO_REVIEW_TEMPLATE_HISTORY_SENTINEL"
    body = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Inspect the repository."},
            {
                "role": "assistant", "content": "", "reasoning": sentinel,
                "tool_calls": [{
                    "id": "call_probe", "type": "function",
                    "function": {"name": "inspect", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call_probe", "content": "ok"},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "inspect", "description": "Inspect repository state.",
                "parameters": {"type": "object", "properties": {}},
            },
        }],
        "add_generation_prompt": True,
    }
    tokens = _post(root + "/tokenize", body)["tokens"]
    rendered = _post(root + "/detokenize", {"model": model, "tokens": tokens})["prompt"]
    if not rendered.endswith(GENERATION_SUFFIX):
        raise ValueError(f"Live generation prefix does not match {POLICY}")
    if "<think>\n" + sentinel + "\n</think>" not in rendered:
        raise ValueError("Live template did not preserve reasoning in historical think")
    return {
        "policy": POLICY,
        "generation_suffix": GENERATION_SUFFIX,
        "history_reasoning_preserved": True,
        "rendered_sha256": sha256(rendered.encode()),
        "token_count": len(tokens),
        "token_tail": tokens[-12:],
    }
