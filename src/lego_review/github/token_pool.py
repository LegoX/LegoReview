"""Token pool for multi-token GitHub API access with auto-rotation.

Manages multiple GitHub tokens with round-robin selection, automatic
skip of invalid/expired tokens, and coordinated rate limit waiting.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)


@dataclass
class TokenState:
    """State tracking for a single token."""

    token: str
    remaining: int = 5000
    reset_at: float = field(default_factory=lambda: time.time() + 3600)
    is_valid: bool = True
    total_used: int = 0


class TokenPool:
    """Round-robin token pool with auto-skip for invalid tokens.

    Usage:
        pool = TokenPool(["ghp_xxx", "ghp_yyy", ...])
        await pool.validate()  # optional: pre-check all tokens

        token = await pool.acquire()  # get next available token
        pool.update_remaining(token, remaining=4998, reset_at=...)
        pool.mark_exhausted(token, reset_at=...)
        pool.mark_invalid(token)
    """

    def __init__(self, tokens: list[str]) -> None:
        self._states: list[TokenState] = [
            TokenState(token=t.strip()) for t in tokens if t.strip()
        ]
        self._index = 0
        self._lock = asyncio.Lock()
        self._min_delay = 0.05  # 50ms between acquires
        # `validate()` fans out one request per token; on a slow route to
        # api.github.com (5 s round trips measured here) 10 s timed every
        # token out and reported them all invalid.
        self.validate_timeout = 30.0

    @property
    def active_count(self) -> int:
        """Number of currently valid (not permanently invalid) tokens."""
        return sum(1 for s in self._states if s.is_valid)

    @property
    def total_remaining(self) -> int:
        """Total remaining quota across all valid tokens."""
        return sum(s.remaining for s in self._states if s.is_valid)

    async def validate(self) -> int:
        """Pre-validate all tokens in parallel. Returns count of valid tokens."""
        async def check_one(state: TokenState) -> None:
            try:
                async with httpx.AsyncClient(timeout=self.validate_timeout) as client:
                    r = await client.get(
                        "https://api.github.com/rate_limit",
                        headers={"Authorization": f"Bearer {state.token}"},
                    )
                    if r.status_code == 200:
                        data = r.json()
                        gql = data["resources"]["graphql"]
                        state.remaining = gql["remaining"]
                        state.reset_at = gql["reset"]
                        state.is_valid = True
                    else:
                        state.is_valid = False
                        logger.info(
                            f"Token ...{state.token[-4:]} invalid "
                            f"(status {r.status_code})"
                        )
            except Exception as e:
                state.is_valid = False
                logger.warning(
                    f"Token ...{state.token[-4:]} check failed: "
                    f"{type(e).__name__}: {e}"
                )

        await asyncio.gather(*[check_one(s) for s in self._states])
        valid = self.active_count
        total_quota = self.total_remaining
        logger.info(
            f"TokenPool: {valid}/{len(self._states)} tokens valid, "
            f"total quota: {total_quota}"
        )
        return valid

    async def acquire(self) -> str:
        """Get the next available token with remaining quota.

        If all valid tokens are exhausted, waits until the earliest reset.
        Raises RuntimeError if no valid tokens remain.
        """
        while True:
            async with self._lock:
                now = time.time()

                # Try to find a token with remaining quota
                for _ in range(len(self._states)):
                    state = self._states[self._index]
                    self._index = (self._index + 1) % len(self._states)

                    if not state.is_valid:
                        continue

                    # Check if this token has reset
                    if state.remaining <= 0 and now >= state.reset_at:
                        state.remaining = 5000
                        state.reset_at = now + 3600

                    if state.remaining > 0:
                        state.remaining -= 2  # cost=2 per GraphQL query
                        state.total_used += 1
                        await asyncio.sleep(self._min_delay)
                        return state.token

                # All tokens exhausted — find earliest reset
                valid_states = [s for s in self._states if s.is_valid]
                if not valid_states:
                    raise RuntimeError("No valid tokens remaining in pool")

                earliest = min(s.reset_at for s in valid_states)
                wait = max(earliest - time.time(), 60)
                logger.warning(
                    f"All {len(valid_states)} tokens exhausted, "
                    f"waiting {wait:.0f}s for reset"
                )

            # Sleep OUTSIDE the lock so other tasks aren't blocked
            await asyncio.sleep(wait)

            # After wait, reset tokens and loop back to try again
            async with self._lock:
                now = time.time()
                for s in self._states:
                    if s.is_valid and s.remaining <= 0 and now >= s.reset_at:
                        s.remaining = 5000
                        s.reset_at = now + 3600

    def mark_exhausted(self, token: str, reset_at: float) -> None:
        """Mark a token as rate-limited until reset_at."""
        for s in self._states:
            if s.token == token:
                s.remaining = 0
                s.reset_at = reset_at
                logger.debug(
                    f"Token ...{token[-4:]} exhausted, "
                    f"resets in {reset_at - time.time():.0f}s"
                )
                break

    def mark_invalid(self, token: str) -> None:
        """Permanently mark a token as invalid (won't be used again)."""
        for s in self._states:
            if s.token == token:
                s.is_valid = False
                logger.warning(
                    f"Token ...{token[-4:]} marked invalid, "
                    f"{self.active_count} tokens remain"
                )
                break

    def update_remaining(
        self, token: str, remaining: int, reset_at: float
    ) -> None:
        """Update token state from response headers."""
        for s in self._states:
            if s.token == token:
                s.remaining = remaining
                if reset_at > 0:
                    s.reset_at = reset_at
                break

    def stats(self) -> dict:
        """Return pool statistics."""
        return {
            "total": len(self._states),
            "valid": self.active_count,
            "total_remaining": self.total_remaining,
            "per_token": [
                {
                    "suffix": f"...{s.token[-4:]}",
                    "valid": s.is_valid,
                    "remaining": s.remaining,
                    "used": s.total_used,
                }
                for s in self._states
            ],
        }
