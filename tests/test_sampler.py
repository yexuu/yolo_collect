"""抽帧测试。"""
from pathlib import Path

import pytest

from app.sampler import VideoError, iter_frames
from helpers import gray_frames, write_video


@pytest.fixture
def video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "v.mp4", gray_frames(150))


def test_frame_indices(video: Path) -> None:
    assert [i for i, _ in iter_frames(video, 60)] == [0, 60, 120]


def test_frame_content(video: Path) -> None:
    for index, frame in iter_frames(video, 60):
        assert frame.shape == (48, 64, 3)
        assert abs(float(frame.mean()) - index) < 4


def test_interval_one(video: Path) -> None:
    assert len(list(iter_frames(video, 1))) == 150


def test_open_failure(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video", encoding="utf-8")
    with pytest.raises(VideoError):
        list(iter_frames(bad, 60))
