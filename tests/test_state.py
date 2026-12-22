"""已处理记录测试。"""
from pathlib import Path

from app.state import ProcessedStore


def test_store_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "processed.jsonl"
    store = ProcessedStore(path)
    assert not store.contains("a/video/x.mp4")
    store.add("a/video/x.mp4", frames=10, mismatches=2)
    assert store.contains("a/video/x.mp4")
    assert ProcessedStore(path).contains("a/video/x.mp4")
    assert not ProcessedStore(path).contains("a/video/y.mp4")


def test_store_corrupt_line(tmp_path: Path) -> None:
    path = tmp_path / "processed.jsonl"
    ProcessedStore(path).add("a.mp4", 1, 0)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("not json\n")
    ProcessedStore(path).add("b.mp4", 1, 0)
    store = ProcessedStore(path)
    assert store.contains("a.mp4")
    assert store.contains("b.mp4")
