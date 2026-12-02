"""Checkpoint and resume state for processing tasks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Checkpoint:
    """Manages checkpoint state for long-running processing tasks.

    Usage:
        ckpt = Checkpoint("my_task", checkpoint_dir="data/checkpoints")
        processed = ckpt.load()  # Returns set of already-processed IDs

        for item_id, item in items:
            if item_id in processed:
                continue
            # process item...
            ckpt.mark_done(item_id, result={"score": 0.8})

        ckpt.save()  # Final save
    """

    def __init__(self, name: str, checkpoint_dir: str | Path = "data/checkpoints",
                 save_interval: int = 50) -> None:
        self.name = name
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / f"{name}.json"
        self.save_interval = save_interval
        self._processed: dict[str, Any] = {}
        self._count_since_save = 0

    def load(self) -> set[str]:
        """Load checkpoint state, return set of processed IDs."""
        if self.state_path.exists():
            data = json.loads(self.state_path.read_text())
            self._processed = data.get("processed", {})
        return set(self._processed.keys())

    def mark_done(self, item_id: str, result: Any = None) -> None:
        """Mark an item as processed with optional result data."""
        self._processed[item_id] = {
            "result": result,
            "timestamp": time.time(),
        }
        self._count_since_save += 1
        if self._count_since_save >= self.save_interval:
            self.save()

    def save(self) -> None:
        """Persist checkpoint to disk."""
        data = {
            "name": self.name,
            "processed": self._processed,
            "total": len(self._processed),
            "last_saved": time.time(),
        }
        self.state_path.write_text(json.dumps(data, default=str))
        self._count_since_save = 0

    def get_result(self, item_id: str) -> Any | None:
        """Get the stored result for a processed item."""
        entry = self._processed.get(item_id)
        return entry["result"] if entry else None

    @property
    def total_processed(self) -> int:
        return len(self._processed)

    def clear(self) -> None:
        """Clear all checkpoint state."""
        self._processed.clear()
        if self.state_path.exists():
            self.state_path.unlink()
