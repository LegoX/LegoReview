"""Registry of known AI review bots on GitHub."""

from __future__ import annotations

from lego_review.models.github import BotSource

# Mapping of GitHub bot login names to our internal bot source enum
# Includes both REST format ("name[bot]") and GraphQL format ("name")
BOT_LOGINS: dict[str, BotSource] = {
    # CodeRabbit
    "coderabbitai[bot]": BotSource.CODERABBIT,
    "coderabbitai": BotSource.CODERABBIT,
    # Copilot
    "copilot[bot]": BotSource.COPILOT,
    "copilot-pull-request-reviewer[bot]": BotSource.COPILOT,
    "copilot-pull-request-reviewer": BotSource.COPILOT,
    "github-copilot[bot]": BotSource.COPILOT,
    "github-copilot": BotSource.COPILOT,
    # Gemini
    "gemini-code-assist[bot]": BotSource.GEMINI,
    "gemini-code-assist": BotSource.GEMINI,
    # Qodo / Codium
    "qodo-merge-pro[bot]": BotSource.QODO,
    "qodo-merge-pro": BotSource.QODO,
    "codiumai-pr-agent-pro[bot]": BotSource.QODO,
    "codiumai-pr-agent-pro": BotSource.QODO,
    # Sourcery
    "sourcery-ai[bot]": BotSource.SOURCERY,
    "sourcery-ai": BotSource.SOURCERY,
    # Cursor
    "cursor[bot]": BotSource.CURSOR,
    "cursor": BotSource.CURSOR,
    "cursor-bot[bot]": BotSource.CURSOR,
    "cursor-bot": BotSource.CURSOR,
    # Greptile
    "greptile-apps[bot]": BotSource.GREPTILE,
    "greptile-apps": BotSource.GREPTILE,
    # Devin
    "devin-ai[bot]": BotSource.DEVIN,
    "devin-ai": BotSource.DEVIN,
    # Amazon Q
    "amazon-q-developer[bot]": BotSource.AMAZON_Q,
    "amazon-q-developer": BotSource.AMAZON_Q,
    # ChatGPT / Codex
    "chatgpt-codex-connector[bot]": BotSource.OTHER,
    "chatgpt-codex-connector": BotSource.OTHER,
    # CodeScene
    "codescene-delta-analysis[bot]": BotSource.OTHER,
    "codescene-delta-analysis": BotSource.OTHER,
    # Korbit
    "korbit-ai[bot]": BotSource.OTHER,
    "korbit-ai": BotSource.OTHER,
    # Qodo additional logins
    "qodo-code-review[bot]": BotSource.QODO,
    "qodo-code-review": BotSource.QODO,
    "qodo-free-for-open-source-projects[bot]": BotSource.QODO,
    "qodo-free-for-open-source-projects": BotSource.QODO,
}

# HTML comment markers in review bodies that identify specific bots
BOT_MARKERS: dict[str, BotSource] = {
    "<!-- coderabbitai -->": BotSource.CODERABBIT,
    "<!-- This is an auto-generated comment by CodeRabbit": BotSource.CODERABBIT,
    "<!-- This is an auto-generated comment: summarize by coderabbit.ai -->": (
        BotSource.CODERABBIT
    ),
}


def identify_bot(login: str, comment_body: str = "") -> BotSource | None:
    """Identify the AI review bot from username or comment content.

    Args:
        login: GitHub user login (e.g., "coderabbitai[bot]" or "coderabbitai")
        comment_body: Optional comment body to check for markers

    Returns:
        BotSource if identified, None otherwise
    """
    # Check exact login match (both REST and GraphQL formats)
    if login in BOT_LOGINS:
        return BOT_LOGINS[login]

    # Try with [bot] suffix appended (in case GraphQL format was used)
    with_suffix = f"{login}[bot]"
    if with_suffix in BOT_LOGINS:
        return BOT_LOGINS[with_suffix]

    # Check comment body for known markers
    if comment_body:
        for marker, source in BOT_MARKERS.items():
            if marker in comment_body:
                return source

    # Generic bot detection
    if login.endswith("[bot]"):
        return BotSource.OTHER

    return None


def is_known_bot(login: str) -> bool:
    """Check if a login belongs to a known AI review bot."""
    return login in BOT_LOGINS


def get_bot_search_usernames() -> list[str]:
    """Get list of bot usernames suitable for GitHub search queries."""
    # Deduplicate and return unique login names
    return list(BOT_LOGINS.keys())
