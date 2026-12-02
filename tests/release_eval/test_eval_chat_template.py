import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.runners import template_contract
from benchmark_eval.martian_bench.scripts.snapshot_chat_template import (
    POLICY,
    sha256,
    validate_template,
    write_identical_or_new,
)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = """{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}
"""


def test_checkpoint_snapshot_preserves_template_and_binds_manifest(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    source = checkpoint / "chat_template.jinja"
    original = ("{# Keep checkpoint history unchanged. #}\n" + TEMPLATE).encode()
    source.write_bytes(original)
    (checkpoint / "tokenizer.json").write_text('{}')
    output = tmp_path / "snapshots/model.jinja"
    command = [
        sys.executable,
        str(ROOT / "benchmark_eval/martian_bench/scripts/snapshot_chat_template.py"),
        "--source", str(source), "--output", str(output), "--model", "model",
    ]
    subprocess.run(command, check=True, capture_output=True)
    assert output.read_bytes() == original
    record = template_contract.load_template_manifest(
        output.with_suffix(".manifest.json"), str(checkpoint), "model",
    )
    assert record['policy'] == POLICY
    assert record['source_sha256'] == record['output_sha256'] == sha256(original)
    assert record['tokenizer_sha256'] == sha256(b'{}')
    subprocess.run(command, check=True, capture_output=True)
    repeated = json.loads(output.with_suffix('.manifest.json').read_text())
    assert repeated['policy'] == POLICY


def test_generator_requires_checkpoint_generation_branches():
    validate_template(TEMPLATE)
    with pytest.raises(ValueError):
        validate_template("unrecognized")
    with pytest.raises(ValueError):
        validate_template(TEMPLATE + TEMPLATE)


def test_existing_artifact_is_never_replaced(tmp_path):
    path = tmp_path / "template.jinja"
    write_identical_or_new(path, b"original")
    write_identical_or_new(path, b"original")
    with pytest.raises(ValueError, match="Refusing"):
        write_identical_or_new(path, b"different")
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("suffix,history,accepted", [
    (template_contract.GENERATION_SUFFIX, True, True),
    (template_contract.GENERATION_SUFFIX.rstrip("\n"), True, False),
    (template_contract.GENERATION_SUFFIX, False, False),
])
def test_live_probe_requires_original_prefix_and_reasoning_history(
    monkeypatch, suffix, history, accepted,
):
    reasoning = "<think>\nLEGO_REVIEW_TEMPLATE_HISTORY_SENTINEL\n</think>"
    rendered = (reasoning if history else '') + suffix

    def post(url, body):
        return {"tokens": [1, 2]} if url.endswith("/tokenize") else {"prompt": rendered}

    monkeypatch.setattr(template_contract, "_post", post)
    if accepted:
        assert template_contract.probe_template(
            "http://localhost:8000/v1", "model",
        )["policy"] == POLICY
    else:
        with pytest.raises(ValueError):
            template_contract.probe_template("http://localhost:8000/v1", "model")
