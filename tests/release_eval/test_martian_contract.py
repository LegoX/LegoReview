"""The review evaluation contract: prompt, verifier, guard schema and pins.

Kept apart from test_martian_runner.py, which imports the OpenHands runtime
script from a harbor/ checkout that only the evaluation machine has.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from benchmark_eval.martian_bench.bm100 import build_tasks as bm100_build
from benchmark_eval.martian_bench.collect.review_normalize import (
    load_review,
    review_schema_errors,
    review_to_candidates,
)
from benchmark_eval.martian_bench.config import (
    CANONICAL_REVIEW_PROMPT_PATH,
    CANONICAL_REVIEW_PROMPT_SHA256,
    CANONICAL_ROLLOUT_RUNTIME_IMAGE,
    CANONICAL_ROLLOUT_RUNTIME_ROOT,
    CONFIG_DIR,
    PROJECT_ROOT,
    hash_path,
    load_config,
    validate_config,
)
from benchmark_eval.martian_bench.runners.openhands import build_openhands_args
from benchmark_eval.martian_bench.runners.preflight import served_name
from benchmark_eval.martian_bench.scripts.prebuild_images import (
    compose_yaml,
    declared_images,
)
from benchmark_eval.martian_bench.scripts.verify_openhands_job import (
    verify_openhands_job,
)
from benchmark_eval.martian_bench.tasks.build_tasks import (
    REVIEW_PROMPT,
    build_tasks,
    clean_pr_text,
    prebuilt_image_tag,
)

_RECORD = {
    "repo": "owner/repo",
    "kind": "pr",
    "ref": 42,
    "base": "a" * 40,
    "head": "b" * 40,
    "golden_url": "https://github.com/owner/repo/pull/42",
    "n_gold": 2,
    "title": "Fix a thing",
    "body": "Description with an image ![shot](x.png)\n\n\n\nand a gap.",
    "golden_patch_id": "c" * 40,
    "golden_changed_files": 3,
}

_TRAINING_RENDERER = PROJECT_ROOT / "scripts/pipeline/harbor_task_template.py"


def _training_module():
    """Load the rollout renderer from its file (scripts/ is not a package)."""
    name = "rollout_task_template_for_test"
    spec = importlib.util.spec_from_file_location(name, _TRAINING_RENDERER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves cls.__module__ through sys.modules at class
    # creation; an unregistered module makes that lookup return None.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_review_prompt_is_the_rollout_template_and_pinned() -> None:
    assert REVIEW_PROMPT == PROJECT_ROOT / CANONICAL_REVIEW_PROMPT_PATH
    assert hash_path(REVIEW_PROMPT) == CANONICAL_REVIEW_PROMPT_SHA256
    text = REVIEW_PROMPT.read_text()
    for placeholder in ("{repo}", "{pr_title}", "{pr_description}"):
        assert placeholder in text
    assert '"priority": "P0" | "P1" | "P2" | "P3"' in text
    assert "classification" not in text


def test_clean_pr_text_matches_the_rollout_renderer() -> None:
    rollout = _training_module()
    samples = [
        None,
        "",
        "plain",
        "![img](a.png) text <img src=x> <a href='u'>link</a>\n\n\n\nmore",
        "x" * 500,
        "  padded  ",
    ]
    for sample in samples:
        for cap in (300, 4000):
            assert clean_pr_text(sample, cap) == rollout.clean_pr_text(sample, cap)


def test_review_martian_task_is_train_aligned_as_built(tmp_path: Path) -> None:
    built = build_tasks(
        [_RECORD], out_dir=tmp_path, profile="review-json",
        prompt_path=REVIEW_PROMPT, contract="review",
    )
    task = tmp_path / built[0]
    instruction = (task / "instruction.md").read_text()

    rollout = _training_module()
    expected = rollout.render(
        REVIEW_PROMPT.read_text(),
        repo=_RECORD["repo"],
        pr_title=rollout.clean_pr_text(_RECORD["title"], 300),
        pr_description=rollout.clean_pr_text(_RECORD["body"], 4000),
    )
    assert instruction == expected

    headers = [line for line in instruction.splitlines() if line.startswith("# ")]
    assert headers == [
        "# Pull request context",
        "# What to report",
        "# How to investigate",
        "# Output",
    ]
    for gone in ("## PR Info", "## Execution budget", "Save the final JSON",
                 "{repo}", "{pr_title}", "{pr_description}", "![shot]"):
        assert gone not in instruction
    assert "Do NOT treat them as ground truth" in instruction

    verifier = (task / "tests/test.sh").read_text()
    assert 'finding.get("priority") in {"P0", "P1", "P2", "P3"}' in verifier
    assert "classification" not in verifier
    assert verifier == (
        PROJECT_ROOT / "benchmark_eval/martian_bench/templates/review_json_test.sh"
    ).read_text()

    metadata = json.loads((task / "metadata.json").read_text())
    assert metadata["output_schema"] == "review-json"
    assert metadata["contract"] == "review"
    assert metadata["prompt_sha256"] == CANONICAL_REVIEW_PROMPT_SHA256
    assert metadata["workspace_mode"] == "merge-base-uncommitted-diff"
    dockerfile = (task / "environment/Dockerfile").read_text()
    assert "ACTUAL_TREE=$(git write-tree)" in dockerfile

    # A review task is a prebuilt-image task: Harbor starts containers from a
    # content-addressed tag and never builds inside a trial.
    tag = metadata["docker_image"]
    assert tag == prebuilt_image_tag(
        "lego-review-martian", built[0], task / "environment", "review"
    )
    assert tag.startswith("lego-review-martian/owner__repo__42:review-")
    assert f'docker_image = "{tag}"' in (task / "task.toml").read_text()
    assert declared_images(tmp_path) == {built[0]: tag}
    # The tag follows the environment's content.
    (task / "environment/Dockerfile").write_text(dockerfile + "\n# changed\n")
    assert prebuilt_image_tag(
        "lego-review-martian", built[0], task / "environment", "review"
    ) != tag


def test_prebuild_compose_file_mirrors_harbor_build(tmp_path: Path) -> None:
    text = compose_yaml("lego-review-martian/x:review-abc", tmp_path / "environment")
    assert "image: lego-review-martian/x:review-abc" in text
    assert f"context: {tmp_path / 'environment'}" in text
    assert "soft: 1048576" in text




def test_contract_flag_rejects_nonsense(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown contract"):
        build_tasks([_RECORD], out_dir=tmp_path, profile="review-json",
                    prompt_path=REVIEW_PROMPT, contract="unknown")
    with pytest.raises(ValueError, match="unknown builder profile"):
        build_tasks([_RECORD], out_dir=tmp_path, profile="unsupported",
                    contract="review")


def test_bm100_review_instruction_fills_the_template_with_no_context() -> None:
    text = bm100_build._instruction("owner/repo", "review")
    assert "`owner/repo`" in text
    assert "**Title:** (not available)" in text
    assert "No pull request description is available" in text
    assert "Do NOT treat them as ground truth" in text
    for placeholder in ("{repo}", "{pr_title}", "{pr_description}"):
        assert placeholder not in text
    headers = [line for line in text.splitlines() if line.startswith("# ")]
    assert headers == [
        "# Pull request context",
        "# What to report",
        "# How to investigate",
        "# Output",
    ]


def test_review_profile_is_the_rollout_harness_without_a_guard() -> None:
    config = load_config(CONFIG_DIR / "openhands_review.yaml")
    assert config["run"]["reasoning_effort"] == "max"
    assert config["deployment"]["vllm"]["version"] == "0.27.1"
    assert config["run"]["max_output_tokens"] == 32768
    assert config["run"]["concurrency"] == 16
    assert config["runtime"]["image"] == CANONICAL_ROLLOUT_RUNTIME_IMAGE
    assert config["runtime"]["root"] == CANONICAL_ROLLOUT_RUNTIME_ROOT == "/opt/oh-sdk"
    assert config["agent"]["required_output"] is None
    assert config["paths"]["task_dir"].endswith("tasks_review_trainaligned")
    assert validate_config(config) == []

    # A longer mount target overflows the image-mount directory name on a
    # Docker 29 / containerd-snapshotter daemon (266 > NAME_MAX 255).
    long_root = load_config(CONFIG_DIR / "openhands_review.yaml")
    long_root["runtime"]["root"] = "/opt/custom-agent-runtime/oh-sdk"
    assert any("/opt/oh-sdk" in error for error in validate_config(long_root))


def test_contract_refuses_the_wrong_image_or_guard_for_a_task_set() -> None:
    # The rollout image ignores an output guard; configuration must reflect it.
    guarded = load_config(CONFIG_DIR / "openhands_review.yaml")
    guarded["agent"]["required_output"] = {
        "path": "/workspace/review.json", "schema": "review-json", "retries": 2,
    }
    assert any("no output guard" in error for error in validate_config(guarded))

    wrong_image = load_config(CONFIG_DIR / "openhands_review.yaml")
    wrong_image["runtime"]["image"] = "jierun/c-oh-sdk-1.33.0:v0.3"
    errors = validate_config(wrong_image)
    assert any("runtime.image must be jierun/c-oh-sdk-1.33.0:v0.1" in e for e in errors)
    wrong_image["runtime"]["allow_noncanonical_image"] = True
    assert not any("runtime.image" in e for e in validate_config(wrong_image))



def test_review_runner_args_carry_effort_in_the_request_body(tmp_path: Path) -> None:
    """The rollout runtime reads only LITELLM_EXTRA_BODY, so effort=max must
    travel in the request body; no guard variables; runtime at /opt/oh-sdk."""
    config = load_config(CONFIG_DIR / "openhands_review.yaml")
    args = [str(a) for a in build_openhands_args(config, jobs_dir=tmp_path)]
    env = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--ae"]
    extra = next(e for e in env if e.startswith("LITELLM_EXTRA_BODY="))
    body = json.loads(extra.split("=", 1)[1])
    assert body["reasoning_effort"] == "max"
    assert body["max_tokens"] == 32768
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert not any(e.startswith("REQUIRED_OUTPUT_") for e in env)
    # v0.1 reads temperature only from this variable.
    assert "LLM_TEMPERATURE=1.0" in env
    assert "CUSTOM_AGENT_RUNTIME_ROOT=/opt/oh-sdk" in env
    assert "CUSTOM_AGENT_PYTHON=/opt/oh-sdk/bin/python" in env
    mounts = next(args[i + 1] for i, a in enumerate(args[:-1]) if a == "--mounts-json")
    assert CANONICAL_ROLLOUT_RUNTIME_IMAGE in mounts
    assert '"target":"/opt/oh-sdk"' in mounts


def test_served_name_strips_only_the_provider_prefix() -> None:
    assert served_name("openai/Qwen3.5-35B-A3B") == "Qwen3.5-35B-A3B"
    assert served_name("openai/Lego-X/qwen3.5-ohmax-ep3") == "Lego-X/qwen3.5-ohmax-ep3"
    assert served_name("Lego-X/qwen3.5-ohmax-ep3") == "Lego-X/qwen3.5-ohmax-ep3"
    assert served_name("hosted_vllm/a/b") == "a/b"
    assert served_name("") is None and served_name(None) is None


def test_reasoning_in_history_arm_needs_parser_and_replay_together(
    tmp_path: Path,
) -> None:
    config = load_config(CONFIG_DIR / "openhands_review_reasoning.yaml")
    assert config["deployment"]["vllm"]["reasoning_parser"] == "qwen3"
    # substring match on the SERVED name; crv2 covers the eval node's crv2-* servers
    assert config["agent"]["send_reasoning_content_models"] == [
        "deepseek",
        "qwen3",
        "crv2",
    ]
    assert config["runtime"]["image"] == CANONICAL_ROLLOUT_RUNTIME_IMAGE
    assert validate_config(config) == []
    # The rollout runtime reads the replay list from the environment.
    args = [str(a) for a in build_openhands_args(config, jobs_dir=tmp_path)]
    env = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--ae"]
    assert 'SEND_REASONING_CONTENT_MODELS=["deepseek","qwen3","crv2"]' in env

    # Parser without replay drops the reasoning from the history: refused.
    half = load_config(CONFIG_DIR / "openhands_review_reasoning.yaml")
    half["agent"]["send_reasoning_content_models"] = []
    assert any("send_reasoning_content_models" in e for e in validate_config(half))



def test_proxy_aliases_reasoning_content_to_reasoning_for_vllm() -> None:
    pytest.importorskip(
        "litellm", reason="Run proxy tests in the locked proxy environment"
    )
    """vLLM 0.27.1 keeps only `reasoning` on history messages; the SDK sends
    `reasoning_content`. The proxy adds the alias so the chat template can
    render the earlier turns' <think> blocks."""
    path = PROJECT_ROOT / "harbor/scripts/serve_llm/codereview_sanitizer.py"
    spec = importlib.util.spec_from_file_location("release_sanitizer_for_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["release_sanitizer_for_test"] = module
    spec.loader.exec_module(module)
    alias = module.CodeReviewSanitizer._alias_reasoning_for_vllm
    data = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "plan", "tool_calls": []},
        {"role": "assistant", "reasoning_content": "x", "reasoning": "keep"},
        {"role": "assistant", "content": "no reasoning"},
    ]}
    out = alias(data)["messages"]
    assert out[1]["reasoning"] == "plan" and out[1]["reasoning_content"] == "plan"
    assert out[2]["reasoning"] == "keep"
    assert "reasoning" not in out[3]
    assert alias({"messages": None}) == {"messages": None}


def test_job_verifier_accepts_a_rollout_image_job_and_catches_a_fake_one(
    tmp_path: Path,
) -> None:
    job = tmp_path / "review-job"
    agent = job / "trial_a" / "agent"
    agent.mkdir(parents=True)
    (job / "run_manifest.json").write_text(json.dumps({
        "runtime_image": CANONICAL_ROLLOUT_RUNTIME_IMAGE,
        "required_output": None,
        "include_default_tools": ["FinishTool", "ThinkTool"],
    }))
    # The release runtime prints neither the tool line nor any guard marker.
    (agent / "openhands_sdk.txt").write_text("Starting agent\nConversation done\n")
    report = verify_openhands_job(job)
    assert report["ok"] is True
    assert report["mode"] == "rollout-image"
    assert report["n_guard_alive"] == 0

    # Tool/guard runtime logs do not match the release runtime manifest.
    (agent / "openhands_sdk.txt").write_text(
        "Included SDK default tools: FinishTool, ThinkTool\n"
        "Required output validated: /workspace/review.json\n"
    )
    fake = verify_openhands_job(job)
    assert fake["ok"] is False
    assert any("unsupported tool/guard lines" in error for error in fake["errors"])


def _finding(**overrides):
    finding = {
        "title": "[P1] Missing null check",
        "body": "Dereferences a null value.",
        "confidence_score": 0.8,
        "code_location": {
            "absolute_file_path": "/workspace/a.py",
            "line_range": {"start": 3, "end": 5},
        },
    }
    finding.update(overrides)
    return finding


def _review(*findings):
    return {
        "findings": list(findings),
        "overall_correctness": "patch is incorrect",
        "overall_explanation": "A defect is introduced.",
        "overall_confidence_score": 0.8,
    }


def test_normalizer_reads_priority_and_derives_class(tmp_path: Path) -> None:
    path = tmp_path / "review.json"
    path.write_text(json.dumps(_review(
        _finding(priority="P1"),
        _finding(title="[P3] Rename helper", priority="p3"),
        _finding(title="[P0] Crash on empty input"),  # prefix only
    )))
    review, diagnostics = load_review(path)
    assert diagnostics["valid_schema"] is True
    findings = review["findings"]
    assert [f["priority"] for f in findings] == ["P1", "P3", "P0"]
    assert [f["classification"] for f in findings] == [
        "must_fix", "nice_to_fix", "must_fix",
    ]
    stats = diagnostics["normalization"]
    assert stats["classification_from_priority"] == 3
    assert stats["priority_from_title"] == 1
    assert stats["priority_normalized_case"] == 1
    candidates = review_to_candidates(review)
    assert [c["priority"] for c in candidates] == ["P1", "P3", "P0"]


def test_normalizer_still_flags_a_finding_with_neither_label() -> None:
    errors = review_schema_errors(_review(_finding(title="No label at all")))
    assert errors == ["findings[0].classification/priority is invalid"]
    assert review_schema_errors(_review(_finding(priority="P2"))) == []
    assert review_schema_errors(_review(_finding(classification="must_fix"))) == []


def test_review_profiles_carry_the_raised_agent_limits():
    """2026-09-17: 500 iterations / 180 min for every review arm (inherited)."""
    for name in (
        "openhands_review.yaml",
        "openhands_review_context.yaml",
        "release_local.yaml",
        "release_api.yaml",
    ):
        config = load_config(CONFIG_DIR / name)
        assert config["run"]["max_iterations"] == 500, name
        assert config["run"]["agent_timeout_multiplier"] == 4.5, name


def test_standard_cell_pins_reasoning_history_and_512k():
    """2026-09-17: the paper cell = reasoning kept in history + 512k YaRN + 500/180."""
    config = load_config(CONFIG_DIR / "openhands_review_context.yaml")
    vllm = config["deployment"]["vllm"]
    assert vllm["reasoning_parser"] == "qwen3"
    assert vllm["max_model_len"] == 524288
    assert vllm["rope_scaling"]["factor"] == 2.0
    assert "crv2" in config["agent"]["send_reasoning_content_models"]
    assert config["run"]["max_iterations"] == 500
    assert config["run"]["agent_timeout_multiplier"] == 4.5
    assert config["run"].get("nonstandard_reason") is None
    assert validate_config(config) == []
