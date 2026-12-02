"""Tests for bot registry."""

from lego_review.github.bot_registry import (
    get_bot_search_usernames,
    identify_bot,
    is_known_bot,
)
from lego_review.models.github import BotSource


def test_identify_known_bots() -> None:
    assert identify_bot("coderabbitai[bot]") == BotSource.CODERABBIT
    assert identify_bot("copilot[bot]") == BotSource.COPILOT
    assert identify_bot("gemini-code-assist[bot]") == BotSource.GEMINI
    assert identify_bot("qodo-merge-pro[bot]") == BotSource.QODO


def test_identify_unknown_bot() -> None:
    assert identify_bot("some-unknown-bot[bot]") == BotSource.OTHER


def test_identify_human() -> None:
    assert identify_bot("regularuser") is None


def test_identify_by_comment_marker() -> None:
    body = "Some text\n<!-- coderabbitai -->\nMore text"
    assert identify_bot("github-actions[bot]", body) == BotSource.CODERABBIT


def test_is_known_bot() -> None:
    assert is_known_bot("coderabbitai[bot]") is True
    assert is_known_bot("regularuser") is False


def test_get_search_usernames() -> None:
    usernames = get_bot_search_usernames()
    assert "coderabbitai[bot]" in usernames
    assert "copilot[bot]" in usernames
    assert len(usernames) > 5
