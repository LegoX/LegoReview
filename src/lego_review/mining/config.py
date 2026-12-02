"""Mining configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MiningConfig:
    """Configuration for PR mining pipeline."""

    # Bot targets: list of (bot_login, target_count)
    bot_targets: list[tuple[str, int]] = field(default_factory=lambda: [
        ("coderabbitai[bot]", 500),
        ("gemini-code-assist[bot]", 300),
        ("amazon-q-developer[bot]", 200),
    ])

    # Search filters
    language: str = "Python"
    require_merged: bool = True

    # Date range for search
    since: str = "2024-06-01"
    until: str = "2025-12-31"

    # PR quality filters
    min_total_lines: int = 10
    max_total_lines: int = 10000
    min_inline_comments: int = 1
    min_commits: int = 1
    max_prs_per_repo: int = 5  # Diversity cap
    allow_approve_only: bool = True  # Allow approve-only PRs

    # Concurrency
    max_concurrent_fetches: int = 5
    search_results_per_query: int = 200

    # Output
    output_path: str = "data/mined/mined_prs.jsonl"
    checkpoint_dir: str = "data/mined/checkpoints"

    # Verification (optional — fetch diffs during mining)
    verify_during_mining: bool = False
