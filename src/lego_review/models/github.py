"""GitHub data models for PR lifecycle data."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ReviewState(str, Enum):
    """GitHub PR review states."""

    APPROVED = "APPROVED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"
    COMMENTED = "COMMENTED"
    DISMISSED = "DISMISSED"
    PENDING = "PENDING"


class BotSource(str, Enum):
    """Known AI review bot sources."""

    CODERABBIT = "coderabbit"
    COPILOT = "copilot"
    GEMINI = "gemini"
    QODO = "qodo"
    SOURCERY = "sourcery"
    CURSOR = "cursor"
    GREPTILE = "greptile"
    DEVIN = "devin"
    AMAZON_Q = "amazon_q"
    OTHER = "other"


class ReviewComment(BaseModel):
    """An inline review comment on a specific file/line."""

    id: int
    body: str
    path: str
    line: int | None = None
    original_line: int | None = None
    start_line: int | None = None
    diff_hunk: str = ""
    original_commit_id: str | None = None
    commit_id: str | None = None
    created_at: datetime
    author: str
    is_outdated: bool = False
    in_reply_to_id: int | None = None


class ReviewThread(BaseModel):
    """A review thread (conversation) on a PR."""

    id: str
    is_resolved: bool = False
    is_outdated: bool = False
    comments: list[ReviewComment] = Field(default_factory=list)


class Review(BaseModel):
    """A PR review submitted by a user/bot."""

    id: int
    author: str
    author_type: str = "User"  # "User" or "Bot"
    state: ReviewState
    body: str = ""
    submitted_at: datetime
    commit_id: str | None = None
    comments: list[ReviewComment] = Field(default_factory=list)


class Commit(BaseModel):
    """A commit on a PR."""

    oid: str
    message: str
    committed_date: datetime
    author: str
    additions: int = 0
    deletions: int = 0
    changed_files_count: int | None = Field(
        default=None,
        description=(
            "GitHub's changedFilesIfAvailable summary; it does not identify paths."
        ),
    )
    changed_files: list[str] = Field(default_factory=list)
    patches: dict[str, str] = Field(
        default_factory=dict,
        description="filename → patch text, for line-level matching",
    )


class IssueComment(BaseModel):
    """A top-level comment on a PR/issue (not inline review comment)."""

    id: int
    author: str
    author_type: str = "User"
    body: str
    created_at: datetime


class TimelineEvent(BaseModel):
    """A timeline event on a PR."""

    event_type: str  # "merged", "reviewed", etc.
    actor: str | None = None
    created_at: datetime
    details: dict = Field(default_factory=dict)


class PRData(BaseModel):
    """Complete PR lifecycle data."""

    # PR identity
    repo: str  # "owner/repo"
    number: int
    url: str
    title: str
    body: str = ""
    author: str

    # PR state
    state: str  # "MERGED", "CLOSED", "OPEN"
    merged: bool = False
    merged_at: datetime | None = None
    merged_by: str | None = None
    created_at: datetime
    closed_at: datetime | None = None

    # Code changes
    additions: int = 0
    deletions: int = 0
    changed_files: int = 0
    base_commit: str | None = None
    head_commit: str | None = None

    # Lifecycle data
    commits: list[Commit] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)
    review_threads: list[ReviewThread] = Field(default_factory=list)
    issue_comments: list[IssueComment] = Field(default_factory=list)
    timeline_events: list[TimelineEvent] = Field(default_factory=list)

    # Metadata
    languages: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)

    def bot_reviews(self) -> list[Review]:
        """Get reviews submitted by bots."""
        return [r for r in self.reviews if r.author_type == "Bot"]

    def human_reviews(self) -> list[Review]:
        """Get reviews submitted by humans."""
        return [r for r in self.reviews if r.author_type == "User"]

    def commits_after(self, timestamp: datetime) -> list[Commit]:
        """Get commits pushed after a given timestamp."""
        return [c for c in self.commits if c.committed_date > timestamp]
