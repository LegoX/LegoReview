"""Tests for utility modules."""

from pathlib import Path

from lego_review.utils.checkpoint import Checkpoint
from lego_review.utils.io import (
    append_jsonl,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)


class TestJsonIO:
    def test_write_read_json(self, tmp_path: Path) -> None:
        data = {"key": "value", "list": [1, 2, 3]}
        path = tmp_path / "test.json"
        write_json(data, path)
        result = read_json(path)
        assert result == data

    def test_write_read_jsonl(self, tmp_path: Path) -> None:
        records = [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]
        path = tmp_path / "test.jsonl"
        write_jsonl(records, path)
        result = read_jsonl(path)
        assert result == records

    def test_append_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "test.jsonl"
        append_jsonl({"id": 1}, path)
        append_jsonl({"id": 2}, path)
        result = read_jsonl(path)
        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[1]["id"] == 2

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "dir" / "test.json"
        write_json({"x": 1}, path)
        assert path.exists()


class TestCheckpoint:
    def test_basic_workflow(self, tmp_path: Path) -> None:
        ckpt = Checkpoint("test", checkpoint_dir=tmp_path, save_interval=10)
        processed = ckpt.load()
        assert len(processed) == 0

        ckpt.mark_done("item1", result={"score": 0.9})
        ckpt.mark_done("item2", result={"score": 0.5})
        ckpt.save()

        # Reload from disk
        ckpt2 = Checkpoint("test", checkpoint_dir=tmp_path)
        processed = ckpt2.load()
        assert processed == {"item1", "item2"}
        assert ckpt2.get_result("item1") == {"score": 0.9}

    def test_resume_skips_processed(self, tmp_path: Path) -> None:
        ckpt = Checkpoint("test", checkpoint_dir=tmp_path)
        ckpt.load()
        ckpt.mark_done("done_item")
        ckpt.save()

        ckpt2 = Checkpoint("test", checkpoint_dir=tmp_path)
        processed = ckpt2.load()
        assert "done_item" in processed

    def test_clear(self, tmp_path: Path) -> None:
        ckpt = Checkpoint("test", checkpoint_dir=tmp_path)
        ckpt.load()
        ckpt.mark_done("item1")
        ckpt.save()
        ckpt.clear()
        assert ckpt.total_processed == 0
        assert not ckpt.state_path.exists()
