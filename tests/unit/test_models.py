"""Tests for Pydantic data models."""

from datetime import datetime, timezone

from lego_review.models.github import (
    PRData,
)


class TestPRData:
    def test_serialize_deserialize(self, sample_pr_data: PRData) -> None:
        data = sample_pr_data.model_dump(mode="json")
        restored = PRData.model_validate(data)
        assert restored.repo == sample_pr_data.repo
        assert restored.number == sample_pr_data.number
        assert restored.merged is True
        assert len(restored.reviews) == 1
        assert len(restored.commits) == 2

    def test_bot_reviews(self, sample_pr_data: PRData) -> None:
        bots = sample_pr_data.bot_reviews()
        assert len(bots) == 1
        assert bots[0].author == "coderabbitai[bot]"

    def test_human_reviews(self, sample_pr_data: PRData) -> None:
        humans = sample_pr_data.human_reviews()
        assert len(humans) == 0

    def test_commits_after(self, sample_pr_data: PRData) -> None:
        after_review = sample_pr_data.commits_after(
            datetime(2025, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
        )
        assert len(after_review) == 1
        assert after_review[0].oid == "def456"
