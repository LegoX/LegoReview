"""CLI entry points for lego_review."""

import asyncio
import logging
import os

import click


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


@click.group()
@click.version_option(package_name="lego-review")
def main() -> None:
    """LegoReview — verifiable code review distillation."""


# ── Stage 0: PR instance quality filter ────────────────────


@main.command(
    "pr-filter",
    context_settings={
        "ignore_unknown_options": True,
        "allow_extra_args": True,
        "help_option_names": [],
    },
)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def pr_filter(arguments: tuple[str, ...]) -> None:
    """Run the no-LLM gate before PR Episode construction."""
    from lego_review.pr_filter.cli import main as filter_main

    exit_code = int(filter_main(list(arguments)))
    if exit_code:
        raise click.exceptions.Exit(exit_code)


# ── Stage 1: Mine ──────────────────────────────────────────


@main.command()
@click.option(
    "--config", type=click.Path(exists=True),
    help="YAML mining configuration file",
)
@click.option("--bot", type=str, help="Single bot username")
@click.option("--since", default="2024-06-01")
@click.option("--until", default="2025-12-31")
@click.option("--output", "-o", default="data/mined/mined_prs.jsonl")
@click.option("--limit", type=click.IntRange(min=1), default=500)
@click.option("-v", "--verbose", is_flag=True)
def mine(config, bot, since, until, output, limit, verbose):
    """Mine GitHub PRs with AI bot reviews."""
    _setup_logging(verbose)

    if not os.environ.get("GITHUB_TOKEN"):
        click.echo("Error: Set GITHUB_TOKEN env var", err=True)
        raise SystemExit(1)

    from lego_review.github.client import GitHubClient
    from lego_review.mining.config import MiningConfig
    from lego_review.mining.scaled_miner import ScalableMiner

    if config:
        import yaml
        with open(config) as f:
            cfg = yaml.safe_load(f)
        mining = cfg.get("mining", {})
        bot_targets = [
            (b["login"], b["target"])
            for b in mining.get("bot_targets", [])
        ]
        mc = MiningConfig(
            bot_targets=bot_targets,
            since=mining.get("since", since),
            until=mining.get("until", until),
            output_path=mining.get("output_path", output),
            checkpoint_dir=mining.get(
                "checkpoint_dir", "data/mined/checkpoints"
            ),
        )
    elif bot:
        mc = MiningConfig(
            bot_targets=[(bot, limit)],
            since=since, until=until,
            output_path=output,
        )
    else:
        click.echo("Specify --config or --bot", err=True)
        raise SystemExit(1)

    async def _run():
        async with GitHubClient() as client:
            miner = ScalableMiner(client, mc)
            await miner.mine_all()

    asyncio.run(_run())


# ── Utility: Stats ─────────────────────────────────────────


@main.command()
@click.argument(
    "path", type=click.Path(exists=True),
)
def stats(path):
    """Print statistics for a mined PR file."""
    from collections import Counter

    from lego_review.models.github import PRData
    from lego_review.utils.io import read_jsonl

    data = read_jsonl(path, model=PRData)
    repos = {pr.repo for pr in data}
    bots = Counter()
    for pr in data:
        for r in pr.bot_reviews():
            bots[r.author] += 1
    click.echo(f"PRs: {len(data)}")
    click.echo(f"Unique repos: {len(repos)}")
    click.echo(f"Bot comments: {dict(bots)}")
