"""VLX-Seek 子进程封装测试（用假子进程，不加载模型）。"""
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from app.vlx_seek import VlxDead, VlxSeek
from helpers import make_settings

FAKE = [sys.executable, str(Path(__file__).with_name("fake_vlx_worker.py"))]
KEYWORDS = {"draft_scale": "draft scale", "8": "digit 8"}
FRAME = np.zeros((4, 5, 3), np.uint8)


@pytest.fixture
def start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator:
    """返回按指定模式启动假子进程的函数，测试结束时全部关闭。"""
    started = []

    def _start(mode: str) -> VlxSeek:
        monkeypatch.setenv("FAKE_VLX_MODE", mode)
        vlx = VlxSeek(make_settings(tmp_path), command=FAKE)
        started.append(vlx)
        return vlx
    yield _start
    for vlx in started:
        vlx.close()


def test_predict_maps_labels(start) -> None:
    result = start("echo").predict(FRAME, KEYWORDS)
    assert result.flag is None
    # 子进程返回的是关键词（第二个还是大写），这里应映射回统一类别名
    assert [b.label for b in result.boxes] == ["draft_scale", "8"]
    assert result.boxes[1].xyxy == (1.0, 1.0, 11.0, 11.0)


def test_truncated_flag(start) -> None:
    result = start("truncated").predict(FRAME, KEYWORDS)
    assert result.flag == "truncated"
    assert len(result.boxes) == 2


def test_error_flag(start) -> None:
    result = start("error").predict(FRAME, KEYWORDS)
    assert result.flag == "error"
    assert result.boxes == []


def test_error_does_not_kill_worker(start) -> None:
    vlx = start("error")
    vlx.predict(FRAME, KEYWORDS)
    assert vlx.predict(FRAME, KEYWORDS).flag == "error"


def test_stranger_label_dropped(start) -> None:
    result = start("stranger").predict(FRAME, KEYWORDS)
    assert [b.label for b in result.boxes] == ["draft_scale", "8"]
    assert result.flag is None


def test_dead_worker_raises(start) -> None:
    vlx = start("die")
    with pytest.raises(VlxDead):
        vlx.predict(FRAME, KEYWORDS)
    with pytest.raises(VlxDead):
        vlx.predict(FRAME, KEYWORDS)


def test_close_idempotent(start) -> None:
    vlx = start("echo")
    vlx.close()
    vlx.close()
    with pytest.raises(VlxDead):
        vlx.predict(FRAME, KEYWORDS)


def test_rgb_bytes_sent(start) -> None:
    frame = FRAME.copy()
    frame[0, 0] = (1, 2, 3)          # BGR
    result = start("echo").predict(frame, KEYWORDS)
    assert result.boxes[0].xyxy == (3.0, 2.0, 1.0, 100.0)


def test_missing_paths_raise(tmp_path: Path) -> None:
    with pytest.raises(VlxDead, match="不存在"):
        VlxSeek(make_settings(tmp_path))
