"""JSON/JSONL I/O helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path) as f:
        return json.load(f)


def write_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Write data to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent, default=str, ensure_ascii=False)


def read_jsonl(
    path: str | Path, model: type[BaseModel] | None = None,
) -> list[dict | Any]:
    """Read all records from a JSONL file.

    If model is provided, parse each record into that Pydantic model.
    """
    records: list[Any] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                records.append(model(**data) if model else data)
    return records


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Iterate over records in a JSONL file (memory-efficient)."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(record: dict | BaseModel, path: str | Path) -> None:
    """Append a single record to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
    with open(path, "a") as f:
        f.write(json.dumps(data, default=str, ensure_ascii=False) + "\n")


def write_jsonl(records: list[dict | BaseModel], path: str | Path) -> None:
    """Write records to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            data = (
                record.model_dump(mode="json")
                if isinstance(record, BaseModel)
                else record
            )
            f.write(json.dumps(data, default=str, ensure_ascii=False) + "\n")
