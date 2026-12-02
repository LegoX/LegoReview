"""Harbor task helpers tracked in this repo (harbor/ itself is gitignored).

Copied from harbor/adapters/codereview/adapter.py — keep the short-id and
docker-tag rules in sync if Harbor trial naming changes.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


def render(template: str, **kwargs: str) -> str:
    result = template
    for k, v in kwargs.items():
        result = result.replace(f"{{{k}}}", v)
    return result


def clean_pr_text(s: str, max_chars: int) -> str:
    s = s or ""
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"<img[^>]*>", "", s)
    s = re.sub(r"<a\s[^>]*>|</a>", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = s.strip()
    if len(s) > max_chars:
        s = s[:max_chars].rstrip() + "\n...(truncated)"
    return s


# Harbor truncates task_name to 32 chars (trial + "__" + 7-char UUID).
_MAX_TASK_ID_LEN = 28


def make_short_task_id(repo: str, number: int) -> str:
    """Directory name that fits Harbor's 32-char trial limit.

    Truncated segments are right-stripped of `-` / `.` / `_` so the docker
    image tag never contains mixed separators (`-_`), which docker rejects.
    """
    full_id = f"{repo.replace('/', '__')}__{number}"
    if len(full_id) <= _MAX_TASK_ID_LEN:
        return full_id

    owner, name = repo.split("/", 1) if "/" in repo else ("", repo)
    num_str = str(number)
    h = hashlib.sha256(full_id.encode()).hexdigest()[:6]
    budget = max(4, _MAX_TASK_ID_LEN - len(num_str) - len(h) - 3)
    owner_budget = min(8, budget // 2)
    repo_budget = budget - owner_budget
    o = owner[:owner_budget].rstrip("-._")
    n = name[:repo_budget].rstrip("-._")
    return f"{o}_{n}_{h}_{num_str}"


@dataclass
class HarborTaskPaths:
    task_dir: Path
    environment_dir: Path = field(init=False)
    tests_dir: Path = field(init=False)
    instruction_path: Path = field(init=False)
    config_path: Path = field(init=False)
    dockerfile_path: Path = field(init=False)
    test_sh_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.task_dir = Path(self.task_dir)
        self.environment_dir = self.task_dir / "environment"
        self.tests_dir = self.task_dir / "tests"
        self.instruction_path = self.task_dir / "instruction.md"
        self.config_path = self.task_dir / "task.toml"
        self.dockerfile_path = self.environment_dir / "Dockerfile"
        self.test_sh_path = self.tests_dir / "test.sh"
        self.environment_dir.mkdir(parents=True, exist_ok=True)
        self.tests_dir.mkdir(parents=True, exist_ok=True)
