"""Mining limits bind persisted rows, checkpoint entries, and reported counts."""

import json
from datetime import datetime, timezone

import pytest
from click.testing import CliRunner

from lego_review.cli import main
from lego_review.mining.config import MiningConfig
from lego_review.mining.scaled_miner import ScalableMiner
from lego_review.models.github import Commit, PRData, Review, ReviewState


class Client:
    def __init__(self, candidates, rejected=()):
        self.candidates = candidates
        self.rejected = rejected
        self.fetched = []

    async def search_prs(self, query, max_results):
        return [
            {"html_url": f"https://github.com/{repo}/pull/{number}",
             "repository_url": f"https://api.github.com/repos/{repo}", "number": number}
            for repo, number in self.candidates
        ]

    async def fetch_pr_lifecycle(self, owner, repo, number):
        self.fetched.append((f"{owner}/{repo}", number))
        now = datetime(2025, 1, 1, tzinfo=timezone.utc)
        return PRData(
            repo=f"{owner}/{repo}", number=number,
            url=f"https://github.com/{owner}/{repo}/pull/{number}",
            title="Example", author="author", state="MERGED", created_at=now,
            additions=10, commits=[Commit(oid="a" * 40, message="Change",
                                         committed_date=now, author="author")],
            reviews=[] if number in self.rejected else [Review(
                id=number, author="review-bot", author_type="Bot",
                state=ReviewState.APPROVED, submitted_at=now,
            )],
        )


@pytest.mark.parametrize("limit,rejected", [(1, ()), (3, (1, 3)), (12, ())])
async def test_mining_limit_bounds_fetches_and_physical_output(
    tmp_path, limit, rejected,
):
    output = tmp_path / "mined.jsonl"
    client = Client([(f"org/repo-{n}", n) for n in range(1, 31)], rejected)
    config = MiningConfig(output_path=str(output), checkpoint_dir=tmp_path / "ckpt",
                          since="2025-01-01", until="2025-01-31")
    miner = ScalableMiner(client, config)
    result = await miner.mine_bot("review-bot", limit)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == len(result) == miner._stats["accepted"] == limit
    assert len(client.fetched) == limit + len(rejected)
    checkpoint = json.loads(miner.checkpoint.state_path.read_text())["processed"]
    assert sum(v["result"]["status"] == "ok" for v in checkpoint.values()) == limit
    # Resume must not duplicate persisted identities.
    await miner.mine_bot("review-bot", 1)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == limit + 1
    assert len({(r["repo"], r["number"]) for r in rows}) == len(rows)


async def test_concurrent_batch_preserves_repository_cap(tmp_path):
    output = tmp_path / "mined.jsonl"
    client = Client([("org/same", n) for n in range(1, 5)] + [("org/other", 5)])
    miner = ScalableMiner(client, MiningConfig(
        output_path=str(output), checkpoint_dir=tmp_path / "ckpt",
        since="2025-01-01", until="2025-01-31", max_prs_per_repo=1,
    ))
    result = await miner.mine_bot("review-bot", 3)
    assert len(result) == miner._stats["accepted"] == 2
    assert {pr.repo for pr in result} == {"org/same", "org/other"}
    assert len(output.read_text().splitlines()) == 2


def test_cli_rejects_nonpositive_limit_before_network_access():
    result = CliRunner().invoke(main, ["mine", "--bot", "review-bot", "--limit", "0"])
    assert result.exit_code == 2
    assert "x>=1" in result.output
