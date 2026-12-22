"""抽帧测试。"""
from pathlib import Path

import numpy as np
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


class _ShortCapture:
    """声明 300 帧、实际只能读出 100 帧的假视频。"""

    def __init__(self, path: str) -> None:
        self._left = 100

    def isOpened(self) -> bool:
        return True

    def grab(self) -> bool:
        self._left -= 1
        return self._left >= 0

    def retrieve(self):
        return True, np.zeros((4, 4, 3), np.uint8)

    def get(self, prop: int) -> float:
        return 300.0

    def release(self) -> None:
        pass


def test_truncated_video_warns(monkeypatch: pytest.MonkeyPatch,
                               caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr("app.sampler.cv2.VideoCapture", _ShortCapture)
    with caplog.at_level("WARNING", logger="app.sampler"):
        got = [i for i, _ in iter_frames(Path("x.mp4"), 60)]
    assert got == [0, 60]
    assert "只读出 100 帧" in caplog.text


def test_complete_video_does_not_warn(
        video: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="app.sampler"):
        list(iter_frames(video, 60))
    assert caplog.text == ""
